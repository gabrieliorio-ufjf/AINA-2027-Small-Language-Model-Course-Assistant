"""Question-dependent graph retrieval ("local search") under a token budget.

Each relationship is a one-line fact. Per question: embed it, take the SEED_K most
similar facts, add facts around their entities (one hop, capped per entity so hubs
don't flood the context), rank seeds first and expansions by similarity, and keep
facts in that order until the token budget is used.
"""

import json
import os
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from langchain_neo4j import Neo4jGraph
from tokenizers import Tokenizer

from graph.embeddings import Embedder

ENTITY_LABEL = "__Entity__"
SEED_K = 20
MAX_NEIGHBORS_PER_ENTITY = 10
# Budgets are counted with the SLM's own tokenizer (Gemma 3, graph.qa.SLM_MODEL), from
# Hugging Face. The repository is gated: accept the Gemma license on huggingface.co and
# set HF_TOKEN in .env. Downloaded once, then read from the Hugging Face cache.
TOKENIZER_REPO = "google/gemma-3-27b-it"


@lru_cache(maxsize=1)
def _tokenizer() -> Tokenizer:
    return Tokenizer.from_pretrained(TOKENIZER_REPO, token=os.getenv("HF_TOKEN") or None)


def count_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)


def take_within_budget(items: list, text_of, budget_tokens: int) -> list:
    """Items in rank order, skipping any that no longer fit in the remaining budget."""
    kept, used = [], 0
    for item in items:
        cost = count_tokens(text_of(item)) + 1  # + the line break between items
        if used + cost <= budget_tokens:
            kept.append(item)
            used += cost
    return kept


@dataclass(frozen=True)
class Fact:
    text: str
    entities: tuple[str, ...]


def load_facts(graph: Neo4jGraph) -> list[Fact]:
    """Relationships as '(source:Label) -[TYPE]-> (target:Label)', plus entities that carry
    properties or have no relationships (they would be invisible otherwise)."""
    relationships = graph.query(
        f"""
        MATCH (s:{ENTITY_LABEL})-[r]->(t:{ENTITY_LABEL})
        RETURN s.id AS source, [l IN labels(s) WHERE l <> '{ENTITY_LABEL}'][0] AS source_label,
               type(r) AS type,
               t.id AS target, [l IN labels(t) WHERE l <> '{ENTITY_LABEL}'][0] AS target_label
        ORDER BY source, type, target
        """
    )
    entities = graph.query(
        f"""
        MATCH (n:{ENTITY_LABEL})
        WITH n, [k IN keys(n) WHERE k <> 'id'] AS prop_keys
        WHERE size(prop_keys) > 0 OR NOT (n)--()
        RETURN n.id AS id, [l IN labels(n) WHERE l <> '{ENTITY_LABEL}'][0] AS label,
               properties(n) AS properties
        ORDER BY id
        """
    )
    facts = [
        Fact(f"({r['source']}:{r['source_label']}) -[{r['type']}]-> ({r['target']}:{r['target_label']})",
             (r["source"], r["target"]))
        for r in relationships
    ]
    for e in entities:
        props = {k: v for k, v in e["properties"].items() if k != "id"}
        text = f"{e['id']} ({e['label']})" + (f": {json.dumps(props, ensure_ascii=False)}" if props else "")
        facts.append(Fact(text, (e["id"],)))
    return facts


class GraphRetriever:
    def __init__(self, facts: list[Fact], embedder: Embedder):
        if not facts:
            raise ValueError("The graph has no facts to retrieve from")
        self.facts = facts
        self.embedder = embedder
        self.vectors = embedder.embed([f.text for f in facts])
        self.by_entity: dict[str, list[int]] = defaultdict(list)
        for i, fact in enumerate(facts):
            for entity in fact.entities:
                self.by_entity[entity].append(i)

    def retrieve(self, question: str, budget_tokens: int) -> list[tuple[Fact, float]]:
        sims = self.vectors @ self.embedder.embed([question])[0]
        seeds = [int(i) for i in np.argsort(-sims)[:SEED_K]]

        chosen, expanded, visited = set(seeds), [], set()
        for i in seeds:
            for entity in self.facts[i].entities:
                if entity in visited:
                    continue
                visited.add(entity)
                neighbors = sorted((j for j in self.by_entity[entity] if j not in chosen), key=lambda j: -sims[j])
                for j in neighbors[:MAX_NEIGHBORS_PER_ENTITY]:
                    chosen.add(j)
                    expanded.append(j)
        expanded.sort(key=lambda j: -sims[j])

        ranked = [(self.facts[i], float(sims[i])) for i in seeds + expanded]
        return take_within_budget(ranked, lambda item: item[0].text, budget_tokens)
