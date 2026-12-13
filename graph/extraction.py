"""Knowledge-graph extraction with LLMGraphTransformer, cached on disk.

No predefined node or relation types; the model returns entities and relations through
its structured output interface (native tool calling on Bedrock). Each (provider, model)
graph is extracted once and saved to outputs/graphs/<run_id>.json; later runs load that
file without calling the LLM. Delete the file to re-extract.

Providers:
- "bedrock": Claude through Amazon Bedrock (paid; all chunks extracted concurrently)
- "ollama":  a local SLM served by Ollama (free; OLLAMA_CONCURRENCY chunks at a time)
"""

import asyncio
import contextlib
import json
import os
import re
from functools import cached_property
from pathlib import Path

from anthropic import AnthropicBedrock, AsyncAnthropicBedrock
from langchain_anthropic import ChatAnthropic
from langchain_anthropic.chat_models import _get_default_model_profile
from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_ollama import ChatOllama

from graph import chunking
from graph.qa import NUM_CTX

GRAPHS_DIR = Path("outputs/graphs")

PROVIDERS = ("bedrock", "ollama")
# Output token cap per call, for both providers (max_tokens / num_predict).
MAX_OUTPUT_TOKENS = 8192
# Same num_ctx as the QA SLM: Ollama reloads a model whenever num_ctx changes, so this
# keeps one loaded instance for extraction and QA. A call needs ~2.5k input tokens
# (4k-char chunk + prompt/schema) plus up to MAX_OUTPUT_TOKENS of output.
OLLAMA_NUM_CTX = NUM_CTX
# Chunks extracted at the same time on Ollama. A local server queues parallel requests
# (unless OLLAMA_NUM_PARALLEL > 1), so sending all at once only risks timeouts.
OLLAMA_CONCURRENCY = 1

# Pages packed greedily up to CHUNK_SIZE (graph.chunking); larger than the RAG chunks
# because relation extraction benefits from more surrounding context.
CHUNK_SIZE = 4000
CHUNK_OVERLAP = 300
# Stored with each cached graph; a cache built with other chunking is flagged on load.
CHUNKER = "pages-v1"

# Amazon Bedrock on-demand price of Claude Haiku 4.5, USD per 1M tokens (input, output),
# for global cross-region inference ("global." model IDs). From the AWS price list for
# us-east-1 (AmazonBedrockFoundationModels offer), checked 2026-11-24.
PRICES = {"claude-haiku-4-5": (1.00, 5.00)}
# Regional inference profiles ("us.", "eu.", "jp.", "apac." ...) and in-region IDs cost
# 10% more than global ones.
REGIONAL_PREMIUM = 1.10


def load_chunks(pdf_path: str) -> list[Document]:
    """Cleaned pages packed into ~4k-character chunks (one LLM call each)."""
    return chunking.load_chunks(pdf_path, max_chars=CHUNK_SIZE, min_chars=CHUNK_SIZE, overlap=CHUNK_OVERLAP)


def base_model_name(model: str) -> str:
    """Bedrock ID -> first-party name:
    "us.anthropic.claude-haiku-4-5-20251001-v1:0" -> "claude-haiku-4-5"."""
    name = model.rsplit("anthropic.", 1)[-1]
    return re.sub(r"(-\d{8})?-v\d+(:\d+)?$", "", name)


class ChatAnthropicBedrock(ChatAnthropic):
    """ChatAnthropic that calls Claude through the Amazon Bedrock runtime (InvokeModel),
    signing requests with the given AWS profile (e.g. an `aws sso login` profile) instead
    of an Anthropic API key. Everything else (tool calling, usage) is ChatAnthropic's."""

    aws_profile: str | None = None
    aws_region: str | None = None

    @property
    def _llm_type(self) -> str:
        return "anthropic-bedrock-chat"

    def _resolve_model_profile(self):
        # Profiles are keyed by first-party names; without this, Bedrock IDs get none.
        return _get_default_model_profile(base_model_name(self.model)) or None

    def _bedrock_client_params(self) -> dict:
        params = {"aws_profile": self.aws_profile, "aws_region": self.aws_region,
                  "max_retries": self.max_retries}
        if self.default_request_timeout is None or self.default_request_timeout > 0:
            params["timeout"] = self.default_request_timeout
        return params

    @cached_property
    def _client(self) -> AnthropicBedrock:
        return AnthropicBedrock(**self._bedrock_client_params())

    @cached_property
    def _async_client(self) -> AsyncAnthropicBedrock:
        return AsyncAnthropicBedrock(**self._bedrock_client_params())


def _check_provider(provider: str) -> None:
    if provider not in PROVIDERS:
        raise ValueError(f"provider must be one of {PROVIDERS}, got {provider!r}")


def build_extractor_llm(model: str, provider: str = "bedrock") -> ChatAnthropicBedrock | ChatOllama:
    """bedrock: model is a Bedrock model ID (e.g. "anthropic.claude-haiku-4-5"); credentials
    come from the AWS_PROFILE profile, the endpoint from AWS_REGION.
    ollama: model is an Ollama tag (e.g. "gemma3:27b") on the local Ollama server. Its
    structured output uses JSON-schema constrained decoding (Ollama's `format`), not tool
    calling, so the same transformer also works with models that have no tool support (Gemma 3)."""
    _check_provider(provider)
    if provider == "ollama":
        return ChatOllama(model=model, temperature=0, num_ctx=OLLAMA_NUM_CTX,
                          num_predict=MAX_OUTPUT_TOKENS)
    return ChatAnthropicBedrock(
        model=model, temperature=0, max_tokens=MAX_OUTPUT_TOKENS, max_retries=5,
        aws_profile=os.getenv("AWS_PROFILE"), aws_region=os.getenv("AWS_REGION"),
    )


def build_transformer(llm) -> LLMGraphTransformer:
    """No allowed types, properties or extra instructions; native tool calling."""
    return LLMGraphTransformer(llm=llm)


def make_run_id(model: str, provider: str = "bedrock") -> str:
    """bedrock: "claude-haiku-4-5"; ollama: "ollama-gemma3-27b"."""
    _check_provider(provider)
    # First-party name, so cache files don't depend on the Bedrock prefix.
    name = f"ollama-{model}" if provider == "ollama" else base_model_name(model)
    return name.replace(":", "-")


def _price(model: str, provider: str = "bedrock") -> tuple[float, float] | None:
    """(input, output) USD per 1M tokens: Bedrock price for a Bedrock model ID, None if
    unknown; zero for a local Ollama model."""
    if provider == "ollama":
        return (0.0, 0.0)
    price = PRICES.get(base_model_name(model))
    if price is None:
        return None
    premium = 1.0 if model.startswith("global.") else REGIONAL_PREMIUM
    return tuple(round(p * premium, 4) for p in price)


def _to_json(graph_docs: list[GraphDocument]) -> list[dict]:
    return [
        {
            "source": {"page_content": gd.source.page_content, "metadata": gd.source.metadata},
            "nodes": [{"id": n.id, "type": n.type, "properties": n.properties} for n in gd.nodes],
            "relationships": [
                {
                    "source": {"id": r.source.id, "type": r.source.type},
                    "target": {"id": r.target.id, "type": r.target.type},
                    "type": r.type,
                    "properties": r.properties,
                }
                for r in gd.relationships
            ],
        }
        for gd in graph_docs
    ]


def _from_json(items: list[dict]) -> list[GraphDocument]:
    return [
        GraphDocument(
            source=Document(**item["source"]),
            nodes=[Node(**n) for n in item["nodes"]],
            relationships=[
                Relationship(
                    source=Node(**r["source"]),
                    target=Node(**r["target"]),
                    type=r["type"],
                    properties=r["properties"],
                )
                for r in item["relationships"]
            ],
        )
        for item in items
    ]


class _CallRecorder(BaseCallbackHandler):
    """Records the stop_reason and token usage of every LLM call it sees."""

    run_inline = True

    def __init__(self):
        self.calls = []

    def on_llm_end(self, response, **kwargs):
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                if message is None:
                    continue
                usage = message.usage_metadata or {}
                metadata = message.response_metadata
                self.calls.append({
                    # Anthropic: "end_turn" / "max_tokens"; Ollama: "stop" / "length".
                    "stop_reason": metadata.get("stop_reason") or metadata.get("done_reason"),
                    "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                })


def _call_limit(provider: str):
    """Async context manager that each LLM call enters: a semaphore for Ollama,
    no limit for Bedrock."""
    if provider == "ollama":
        return asyncio.Semaphore(OLLAMA_CONCURRENCY)
    return contextlib.nullcontext()


async def _extract_chunk(transformer, chunk: Document, calls: list, limit) -> GraphDocument:
    recorder = _CallRecorder()
    async with limit:
        graph_doc = await transformer.aprocess_response(chunk, config={"callbacks": [recorder]})
    calls.extend(
        {"chunk": chunk.metadata.get("chunk"), "chars": len(chunk.page_content),
         "nodes": len(graph_doc.nodes), **call}
        for call in recorder.calls
    )
    return graph_doc


def _usage(calls: list, model: str, provider: str) -> dict:
    input_tokens = sum(c["input_tokens"] for c in calls)
    output_tokens = sum(c["output_tokens"] for c in calls)
    price = _price(model, provider)
    cost = round((input_tokens * price[0] + output_tokens * price[1]) / 1e6, 4) if price else None
    return {"input_tokens": input_tokens, "output_tokens": output_tokens, "usd": cost}


async def get_graph(run_id: str, chunks: list[Document], model: str, provider: str = "bedrock") -> list[GraphDocument]:
    """Return the cached graph for run_id, extracting it with the LLM only if missing."""
    _check_provider(provider)
    path = GRAPHS_DIR / f"{run_id}.json"
    if path.exists():
        data = json.loads(path.read_text())
        if data["config"].get("chunker") != CHUNKER:
            print(f"WARNING: {path} was built with other chunking than {CHUNKER}; delete it to re-extract")
        print(f"Loading cached graph {path} (no LLM call)")
        return _from_json(data["graph_documents"])

    transformer = build_transformer(build_extractor_llm(model, provider))
    calls = []
    limit = _call_limit(provider)
    print(f"Extracting graph with {provider} {model} ({len(chunks)} chunks)...")
    graph_docs = list(await asyncio.gather(*(_extract_chunk(transformer, chunk, calls, limit) for chunk in chunks)))

    empty = [i for i, gd in enumerate(graph_docs) if not gd.nodes]
    if empty:
        print(f"WARNING: chunks {empty} produced an empty graph (see stop_reason in the saved calls)")
    usage = _usage(calls, model, provider)

    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "run_id": run_id,
        "config": {"provider": provider, "model": model,
                   "chunker": CHUNKER, "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP},
        "usage": usage,
        "empty_chunks": empty,
        "calls": calls,
        "graph_documents": _to_json(graph_docs),
    }, ensure_ascii=False, indent=2))
    print(f"Saved {path}: {usage['input_tokens']} in / {usage['output_tokens']} out tokens, ${usage['usd']}")
    return graph_docs
