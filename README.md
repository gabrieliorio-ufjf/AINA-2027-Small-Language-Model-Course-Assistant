# Small Language Model Course Assistant

An experiment in answering course questions with a **local small language model (SLM)**, and in comparing the context the model is given. The model is Gemma 3 27B, served by Ollama, and the course material is a Portuguese lecture deck on NoSQL databases, the CAP theorem and consistency models ([documents/Aula_NoSQL_CAP_Consistencia.pdf](documents/Aula_NoSQL_CAP_Consistencia.pdf)).

In every run the model, the prompt rules and the questions stay the same. Only the context changes:

| `QA_MODE` | Context given to the SLM |
|-----------|--------------------------|
| `none`    | No context: the model's own knowledge (the baseline) |
| `rag`     | Passages retrieved from a local Chroma vector store |
| `graph`   | Facts retrieved from a knowledge graph in Neo4j |
| `hybrid`  | Graph facts and passages, each with half of the token budget |

The answers are then scored by a separate LLM judge ([validation/judge.py](validation/judge.py)).

## How it works

```
PDF ──► clean pages ──► chunks ──┬─► LLM graph extraction ──► Neo4j ──► graph retrieval ─┐
                                 │                                                        ├─► Gemma 3 27B ──► answers JSON
                                 └─► embeddings ──► Chroma ──► passage retrieval ─────────┘
                                                                                   answers JSON ──► Claude judge ──► CSV
```

1. **Chunking** ([graph/chunking.py](graph/chunking.py)): pypdf extracts the text of each page. Running headers, footers and page numbers are removed, then the pages are packed into chunks. Graph extraction uses chunks of about 4,000 characters; RAG uses chunks of about one page (500 to 1,500 characters).
2. **Graph extraction** ([graph/extraction.py](graph/extraction.py)): LangChain's `LLMGraphTransformer` extracts entities and relations, with no predefined schema. The extractor is either Claude Haiku 4.5 on Amazon Bedrock or the local SLM on Ollama. Each graph is extracted once, together with its token usage and cost, and cached in `outputs/graphs/<run_id>.json`.
3. **Graph retrieval** ([graph/retrieval.py](graph/retrieval.py)): the graph is loaded into Neo4j, and each relationship becomes a one-line fact. For each question the retriever takes the 20 facts most similar to the question, expands one hop around their entities, and keeps facts until the token budget is used up.
4. **RAG** ([graph/rag.py](graph/rag.py)): every PDF in `documents/` is chunked, embedded and synced into a persistent Chroma collection (`outputs/chroma/`). The top 20 passages are then cut to the token budget.
5. **Embeddings** ([graph/embeddings.py](graph/embeddings.py)): graph retrieval and RAG share Qwen3 Embedding 8B on Ollama, so both measure similarity the same way. Embeddings are cached in `outputs/embeddings/`.
6. **Question answering** ([graph/qa.py](graph/qa.py)): Gemma 3 27B (`num_ctx` 32768, temperature 0) answers from the context alone and says when it doesn't know. Token budgets are counted with Gemma's own tokenizer.
7. **Evaluation** ([validation/judge.py](validation/judge.py)): Claude Sonnet 4.6 on Bedrock receives the full deck, the reference answer, the expected behaviour and every system's answer, anonymised and shuffled. It labels each answer `valid` or `not valid` and justifies the label.

## Requirements

- Python 3.14 or later and [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com) running locally, with the two models pulled:
  ```bash
  ollama pull gemma3:27b
  ollama pull qwen3-embedding:8b
  ```
- A Neo4j database for the `graph` and `hybrid` modes. Neo4j Aura works.
- A Hugging Face token with access to [`google/gemma-3-27b-it`](https://huggingface.co/google/gemma-3-27b-it). The repository is gated, so accept the Gemma license first. Only the tokenizer is downloaded, to count tokens.
- An AWS account with Amazon Bedrock access, needed only for graph extraction with Claude and for the judge. Log in with `aws sso login`.

## Setup

```bash
uv sync
cp env.example .env   # then fill it in
```

| Variable | Used for |
|----------|----------|
| `AWS_PROFILE`, `AWS_REGION` | Bedrock credentials (graph extraction with `bedrock`, the judge) |
| `BEDROCK_MODEL_ID` | Graph extraction model, as an inference profile ID, e.g. `us.anthropic.claude-haiku-4-5-20251001-v1:0` |
| `JUDGE_MODEL_ID` | Optional judge model (default `us.anthropic.claude-sonnet-4-6`) |
| `HF_TOKEN` | Downloading the Gemma tokenizer |
| `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` | Neo4j connection |

Never commit `.env`.

## Running an experiment

Set the experiment in the configuration block at the top of [main.py](main.py):

```python
PDF_PATH = "documents/Aula_NoSQL_CAP_Consistencia.pdf"
EXTRACTOR_PROVIDER = "ollama"   # "bedrock" | "ollama": who extracts the graph
QA_MODE = "hybrid"              # "none" | "rag" | "graph" | "hybrid"
CONTEXT_TOKEN_BUDGET = 2000     # context tokens per question
```

Then run:

```bash
uv run python main.py
```

The answers are written to `outputs/answers/`, in a file named after the run, for example `claude-haiku-4-5__hybrid__budget-2000.json`, `rag__budget-2000.json` or `none.json`. Each file records the configuration, and for every question the answer, the retrieved facts and passages with their scores, the context size in tokens, and the time taken.

Notes:
- `main.py` reads its questions from a `questions` module (`questions.py` at the repository root, holding a `QUESTIONS` list of strings). That module is not in the repository yet.
- Each run replaces the contents of the Neo4j database with its own graph, so experiments never mix. Don't point it at a database whose data you need.
- To re-extract a graph, delete its file in `outputs/graphs/`. A graph cached with different chunking settings triggers a warning when it's loaded.

## Evaluating the answers

```bash
uv run python validation/judge.py
```

The judge expects:
- `perguntas_teste_NoSQL.csv` at the repository root, with the columns `id`, `tipo`, `pergunta`, `resposta_referencia`, `slides` and `comportamento_esperado`. Expected behaviour is either `Responder` (answer) or `Recusar ou indicar ausência` (refuse, or say the material doesn't cover it).
- An answers file for every system listed in `SYSTEM_FILES` in [validation/judge.py](validation/judge.py): the `main.py` runs, plus `outputs/answers/answers_LLM_GPT.md` from a GPT baseline. Edit `SYSTEM_FILES` to compare a different set of systems.

The results go to `validation/results/judgments__<model>__<timestamp>.csv`, with one row per question and system. The script also prints the number of valid answers per system and the token usage. The system prompt, which holds the instructions and the full deck, is cached, so every call after the first reads it from the cache.

## Repository layout

```
main.py               experiment entry point (configuration at the top)
graph/
  chunking.py         PDF text cleaning and page-aware chunking
  extraction.py       knowledge-graph extraction (Bedrock or Ollama), cached
  embeddings.py       Qwen3 embeddings on Ollama, cached
  retrieval.py        graph fact retrieval under a token budget
  rag.py              Chroma vector store and passage retrieval
  qa.py               SLM prompts and answering
validation/
  judge.py            LLM-as-a-judge evaluation
documents/            source PDFs (also the RAG corpus)
outputs/              generated: graphs, embeddings, chroma, answers
env.example           template for .env
```
