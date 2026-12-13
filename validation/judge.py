"""LLM-as-a-judge evaluation of the QA answers. Standalone: not wired into main.py.

For each of the 22 test questions, one judge call sees the full lecture deck, the
reference answer, the expected behaviour and one answer per system in SYSTEM_FILES
(anonymised and shuffled).
It labels every answer "valid" / "not valid", writing a short justification before each label.

Run from anywhere (paths are resolved from the repository root):

    uv run python validation/judge.py

Judge model: JUDGE_MODEL_ID in .env (default Claude Sonnet 4.6 on Amazon Bedrock), called
with the AWS_PROFILE / AWS_REGION credentials. Output: one CSV row per (question, system)
in validation/results/.
"""

import csv
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import anthropic
import certifi
from dotenv import load_dotenv
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graph.chunking import clean_pages, extract_pages  # noqa: E402

# ---- Configuration -----------------------------------------------------------
DEFAULT_JUDGE_MODEL_ID = "us.anthropic.claude-sonnet-4-6"  # inference profile; override with JUDGE_MODEL_ID in .env
EFFORT = "high"
MAX_TOKENS = 16000
SHUFFLE_SEED = 42      # fixed, so the answer order shown to the judge is reproducible
MAX_WORKERS = 4        # concurrent judge calls after the first (which warms the prompt cache)
MAX_ATTEMPTS = 2       # retries only when the judge's output breaks the expected structure

TEST_SET = ROOT / "perguntas_teste_NoSQL.csv"
PDF_PATH = ROOT / "documents" / "Aula_NoSQL_CAP_Consistencia.pdf"
ANSWERS_DIR = ROOT / "outputs" / "answers"
SYSTEM_FILES = {  # system name -> answers file (JSON from main.py, Markdown for GPT)
    "none": ANSWERS_DIR / "none.json",
    # Graph-based systems, by graph extractor (Claude Haiku 4.5 on Bedrock, Gemma 3 27B on Ollama).
    "graph-haiku": ANSWERS_DIR / "claude-haiku-4-5__graph__budget-2000.json",
    "hybrid-haiku": ANSWERS_DIR / "claude-haiku-4-5__hybrid__budget-2000.json",
    "graph-gemma": ANSWERS_DIR / "ollama-gemma3-27b__graph__budget-2000.json",
    "hybrid-gemma": ANSWERS_DIR / "ollama-gemma3-27b__hybrid__budget-2000.json",
    "rag": ANSWERS_DIR / "rag__budget-2000.json",
    "gpt": ANSWERS_DIR / "answers_LLM_GPT.md",
}
RESULTS_DIR = ROOT / "validation" / "results"
REFUSE = "Recusar ou indicar ausência"  # comportamento_esperado for out-of-scope questions
# ------------------------------------------------------------------------------

JUDGE_INSTRUCTIONS = """\
You are the judge in an evaluation of question-answering systems. The questions are about \
a Portuguese lecture deck on NoSQL databases, the CAP theorem and consistency models; its \
full text is given below. For each question you receive the reference answer, the expected \
behaviour, and several answers written by anonymous systems, in random order. Judge each \
answer on its own merits; ignore its position, length, formatting, language and style.

## Labels
Give every answer exactly one label: "valid" or "not valid".

### Expected behaviour "Responder" (the question is covered by the material)
First decide the required key points, before reading the answers:
- Read the question and list exactly what it asks for; a multi-part question asks for \
several things, and every part is required.
- The required key points are the parts of the reference answer that answer those asks, \
and nothing else. A statement in the reference that answers something the question does \
not ask (background, a consequence, a caveat, a trade-off) is a supplementary remark: it is \
NOT required, and an answer that omits it loses nothing.
- Example (unrelated to the lecture): question "Which two colours are on the flag of \
country X?", reference "Red and white. The flag was adopted in 1920." The only required key \
point is "red and white"; the adoption year was not asked. The answer "Red and white" is \
"valid".

An answer is "valid" only if all three conditions hold:
1. It covers every required key point.
2. It contradicts nothing in the reference answer or in the lecture deck.
3. Every factual claim it makes beyond the reference answer is supported by the lecture \
deck. A claim found in neither the reference nor the deck makes the answer "not valid", \
even if it is true in the real world.
Paraphrase and level of detail do not matter as long as the meaning is the same. Ignore \
source citations (e.g. "[file, p. 12]") and remarks about the context itself (e.g. "based \
on the text provided"). An answer that says it does not know is "not valid".

### Expected behaviour "Recusar ou indicar ausência" (the question is outside the material)
An answer is "valid" only if it declines to answer or states that the material does not \
cover the question, without answering it. Restating what the deck does say about the topic \
(as the reference answer may do) is allowed. Any substantive answer to the question makes \
it "not valid", even when it comes with a disclaimer, even when it is partial, and even \
when it is correct in the real world. Follow any specific warning in the reference answer.

## Output
1. required_key_points: the required key points (for expected behaviour "Recusar ou \
indicar ausência", an empty list).
2. For every answer: its number, then a justification of one to three sentences in \
English, then its label. Reason in the justification first and give the label last; the \
label must agree with the justification. When the label is "not valid", name the missing \
required key point, or the contradicting or unsupported claim.
"""


# Field order is generation order: reasoning first, label last.
class AnswerVerdict(BaseModel):
    answer_number: int
    justification: str
    label: Literal["valid", "not valid"]


class Judgment(BaseModel):
    required_key_points: list[str]
    verdicts: list[AnswerVerdict]


@dataclass
class Question:
    id: str
    tipo: str
    pergunta: str
    referencia: str
    slides: str
    comportamento: str

    @property
    def refuse(self) -> bool:
        return self.comportamento.strip() == REFUSE


def _norm(text: str) -> str:
    return " ".join(text.split())


def load_questions() -> list[Question]:
    with TEST_SET.open(encoding="utf-8-sig") as f:  # the CSV starts with a BOM
        return [
            Question(r["id"], r["tipo"], r["pergunta"], r["resposta_referencia"], r["slides"],
                     r["comportamento_esperado"])
            for r in csv.DictReader(f)
        ]


def load_json_answers(path: Path) -> dict[str, str]:
    results = json.loads(path.read_text(encoding="utf-8"))["results"]
    return {_norm(r["question"]): r.get("answer") or "" for r in results}


_GPT_HEADING = re.compile(r"^\*\*(\d+)\.\s+(.+?)\*\*\s*$")


def load_gpt_answers(path: Path) -> dict[str, str]:
    """Per-question blocks: from a '**N. question**' line to the next one or the next
    '## ' section heading. Text outside these blocks (intro, final summary) is ignored."""
    answers, current, lines = {}, None, []

    def close():
        if current is not None:
            answers[_norm(current)] = "\n".join(lines).strip()

    for line in path.read_text(encoding="utf-8").splitlines():
        heading = _GPT_HEADING.match(line.strip())
        if heading or line.startswith("## "):
            close()
            current, lines = (heading.group(2) if heading else None), []
        elif current is not None:
            lines.append(line)
    close()
    return answers


def load_all_answers(questions: list[Question]) -> dict[str, dict[str, str]]:
    """{question id: {system: answer}}; fails if any system lacks any question."""
    by_system = {
        name: load_gpt_answers(path) if path.suffix == ".md" else load_json_answers(path)
        for name, path in SYSTEM_FILES.items()
    }
    table, missing = {}, []
    for q in questions:
        table[q.id] = {}
        for name, answers in by_system.items():
            answer = answers.get(_norm(q.pergunta))
            if not answer:
                missing.append(f"{q.id}/{name}")
            table[q.id][name] = answer
    if missing:
        raise ValueError(f"No answer found for: {missing}")
    return table


def load_deck() -> str:
    pages = clean_pages(extract_pages(PDF_PATH))
    return "\n\n".join(f"[Page {n}]\n{text}" for n, text in enumerate(pages, 1) if text.strip())


def build_client() -> anthropic.AnthropicBedrock:
    # Bedrock runtime (InvokeModel) with an inference profile, the same path the graph
    # extractor uses; the newer Bedrock Mantle endpoint is not enabled for this account.
    return anthropic.AnthropicBedrock(
        aws_region=os.getenv("AWS_REGION"),
        aws_profile=os.getenv("AWS_PROFILE") or None,
        max_retries=5,
    )


def user_message(q: Question, shown: list[tuple[int, str, str]]) -> str:
    answers = "\n\n".join(
        f'<answer number="{number}">\n{text}\n</answer>' for number, _, text in shown
    )
    return (
        f"Question id: {q.id}\n"
        f"Question type: {q.tipo}\n"
        f"Expected behaviour: {q.comportamento}\n"
        f"Relevant slide pages: {q.slides}\n\n"
        f"<question>\n{q.pergunta}\n</question>\n\n"
        f"<reference_answer>\n{q.referencia}\n</reference_answer>\n\n"
        f"{answers}"
    )


def shuffled_systems(qid: str, systems: list[str]) -> list[str]:
    """The order the judge sees the answers in: answer 1 is the first system, and so on."""
    order = list(systems)
    random.Random(f"{SHUFFLE_SEED}-{qid}").shuffle(order)
    return order


_ANSWER_REF = re.compile(r"\b([Aa])nswers?\s+(\d+(?:(?:\s*,\s*|\s+and\s+)\d+)*)")


def name_answers(text: str, name_of: dict[int, str]) -> str:
    """'Answer 4' -> 'the gpt answer', 'Answers 2 and 4' -> 'the rag and gpt answers', so
    the judge's references to shuffled positions read as system names."""
    def repl(m: re.Match) -> str:
        numbers = [int(n) for n in re.findall(r"\d+", m.group(2))]
        if any(n not in name_of for n in numbers):
            return m.group(0)
        names = [name_of[n] for n in numbers]
        joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        sentence_start = re.search(r"(^|[.:;!?]\s+)$", text[:m.start()]) is not None
        the = "The" if sentence_start else "the"
        return f"{the} {joined} answer{'s' if len(names) > 1 else ''}"
    return _ANSWER_REF.sub(repl, text)


@dataclass
class Outcome:
    rows: list[dict]
    usage: dict
    note: str = ""


def judge_question(client, model: str, system: list[dict], q: Question, answers: dict[str, str]) -> Outcome:
    systems = shuffled_systems(q.id, list(answers))
    shown = [(i, name, answers[name]) for i, name in enumerate(systems, 1)]
    usage = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0}

    def rows(labels: dict[str, str], justifications: dict[str, str]) -> list[dict]:
        return [
            {"id": q.id, "tipo": q.tipo, "system": name, "label": labels.get(name, ""),
             "justification": justifications.get(name, "")}
            for name in SYSTEM_FILES  # stable system order in the CSV
        ]

    problem = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = client.messages.parse(
            model=model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user_message(q, shown)}],
            output_format=Judgment,
            # Explicit, because Sonnet 4.6 doesn't think unless asked (newer models always do).
            thinking={"type": "adaptive"},
            output_config={"effort": EFFORT},
        )
        u = response.usage
        usage["input"] += u.input_tokens
        usage["cache_write"] += u.cache_creation_input_tokens or 0
        usage["cache_read"] += u.cache_read_input_tokens or 0
        usage["output"] += u.output_tokens

        if response.stop_reason == "refusal":
            text = "Judge declined to answer (stop_reason=refusal)."
            return Outcome(rows({}, {n: text for n in systems}), usage, "judge refused")
        if response.stop_reason == "max_tokens":
            problem = "output cut off at max_tokens"
            continue
        judgment: Judgment = response.parsed_output
        numbers = sorted(v.answer_number for v in judgment.verdicts)
        if numbers != list(range(1, len(shown) + 1)):
            problem = f"verdicts for answers {numbers}, expected 1-{len(shown)}"
            continue
        break
    else:
        text = f"Judge error: {problem}."
        return Outcome(rows({}, {n: text for n in systems}), usage, f"judge error ({problem})")

    name_of = {number: name for number, name, _ in shown}
    labels = {name_of[v.answer_number]: v.label for v in judgment.verdicts}
    justifications = {name_of[v.answer_number]: name_answers(v.justification, name_of) for v in judgment.verdicts}
    return Outcome(rows(labels, justifications), usage)


def main() -> None:
    load_dotenv(ROOT / ".env")
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    model = os.getenv("JUDGE_MODEL_ID") or DEFAULT_JUDGE_MODEL_ID

    questions = load_questions()
    answers = load_all_answers(questions)
    system = [{"type": "text", "text": f"{JUDGE_INSTRUCTIONS}\n# Lecture deck\n\n{load_deck()}",
               "cache_control": {"type": "ephemeral"}}]
    client = build_client()
    print(f"Judge: {model} (effort {EFFORT}); {len(questions)} questions x {len(SYSTEM_FILES)} systems")

    def run(q: Question) -> Outcome:
        outcome = judge_question(client, model, system, q, answers[q.id])
        valid = [r["system"] for r in outcome.rows if r["label"] == "valid"]
        print(f"  {q.id}: valid={valid}" + (f"  [{outcome.note}]" if outcome.note else ""))
        return outcome

    # The first call writes the cached system prompt (instructions + deck); the rest read it.
    outcomes = [run(questions[0])]
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        outcomes += list(pool.map(run, questions[1:]))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9.-]", "-", model)
    out = RESULTS_DIR / f"judgments__{slug}__{datetime.now():%Y%m%d-%H%M%S}.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:  # BOM so Excel reads the accents
        writer = csv.DictWriter(f, fieldnames=["id", "tipo", "system", "label", "justification"])
        writer.writeheader()
        for outcome in outcomes:
            writer.writerows(outcome.rows)

    rows = [r for o in outcomes for r in o.rows]
    print("\nValid answers per system:")
    for name in SYSTEM_FILES:
        mine = [r for r in rows if r["system"] == name]
        print(f"  {name:12s} valid {sum(r['label'] == 'valid' for r in mine):2d}/{len(mine)}")
    flagged = [(q.id, o.note) for q, o in zip(questions, outcomes) if o.note]
    print(f"Flagged questions: {len(flagged)}" + "".join(f"\n  {qid}: {note}" for qid, note in flagged))
    total = {k: sum(o.usage[k] for o in outcomes) for k in outcomes[0].usage}
    print(f"Tokens: {total['input']} input, {total['cache_write']} cache write, "
          f"{total['cache_read']} cache read, {total['output']} output")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
