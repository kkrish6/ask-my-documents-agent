"""Offline checks for everything that does not need a language model.

Run:  python smoke_test.py

Builds a throwaway Chroma collection in a temp folder and drives the agent
with a scripted fake model, so chunking, retrieval, the refusal gate, the
citation repair and the clarify path are all exercised without Ollama.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import agent
import config
import embed
import llm as llm_module
import retrieval

PASSED: list[str] = []
FAILED: list[str] = []


def check(condition: bool, label: str) -> None:
    (PASSED if condition else FAILED).append(label)
    print(("ok   " if condition else "FAIL ") + label)


CHUNKS = [
    {"id": "handbook-1-0", "source": "handbook.pdf", "page": 1,
     "text": "Employees get 24 days of annual leave and 12 days of sick leave each year."},
    {"id": "handbook-2-0", "source": "handbook.pdf", "page": 2,
     "text": "The notice period for confirmed employees is 60 days and probation lasts six months."},
    {"id": "solar-1-0", "source": "solar.pdf", "page": 1,
     "text": "Rooftop solar panels have an efficiency between 18 and 22 percent."},
]


def build_temp_index() -> None:
    temp = Path(tempfile.mkdtemp(prefix="ama-smoke-"))
    config.DATA_DIR = temp
    config.CHUNKS_JSON = temp / "chunks.json"
    config.TFIDF_JSON = temp / "tfidf.json"
    config.INDEX_META_JSON = temp / "index_meta.json"
    config.CHROMA_DIR = temp / "chroma"
    config.CHUNKS_JSON.write_text(json.dumps(CHUNKS), encoding="utf-8")

    model = embed.TfidfModel().fit([chunk["text"] for chunk in CHUNKS])
    model.save(config.TFIDF_JSON)
    collection = embed.get_collection("tfidf", rebuild=True)
    collection.add(
        ids=[c["id"] for c in CHUNKS],
        documents=[c["text"] for c in CHUNKS],
        metadatas=[{"source": c["source"], "page": c["page"]} for c in CHUNKS],
    )
    config.INDEX_META_JSON.write_text(
        json.dumps({"backend": "tfidf", "model": "tfidf", "count": len(CHUNKS),
                    "chunk_ids": [c["id"] for c in CHUNKS]}),
        encoding="utf-8",
    )


def planner(action: str, query: str = "", clarification: str = "") -> str:
    return json.dumps({"action": action, "query": query, "reason": "test", "clarification": clarification})


def run_agent(replies: list[str], question: str, allow_web: bool = False):
    fake = llm_module.StubLLM(replies)
    return agent.answer_question(question, llm=fake, allow_web=allow_web), fake


def main() -> int:
    # --- chunking -----------------------------------------------------------
    import importlib.util

    spec = importlib.util.spec_from_file_location("ingest_stage", Path(__file__).with_name("01_ingest.py"))
    ingest_stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ingest_stage)
    windows = ingest_stage.split("x" * 2000)
    check(len(windows) == 3 and len(windows[0]) == config.CHUNK_CHARS,
          "ingest splits a long page into overlapping character windows")
    check(ingest_stage.split("") == [], "an empty page produces no chunks")

    # --- tokenizer ----------------------------------------------------------
    check(embed.tokenize("cleaned cleaning clean") == ["clean", "clean", "clean"],
          "tokenizer maps cleaned/cleaning/clean to one token")
    check("what" not in embed.tokenize("what is the notice period"),
          "question words are dropped from the index")

    # --- retrieval ----------------------------------------------------------
    build_temp_index()
    hits = retrieval.search("how many annual leave days", 1)
    check(bool(hits) and hits[0]["page"] == 1, "retrieval finds the leave page first")
    check(bool(hits) and hits[0]["score"] > config.MIN_DOC_SCORE, "a real match clears the refusal gate")

    # --- agent: supported answer -------------------------------------------
    result, _ = run_agent(
        [planner("search_documents", "annual leave days"),
         "Employees get 24 days of annual leave. [handbook.pdf p.1]"],
        "how many annual leave days do employees get?",
    )
    check(result["status"] == "answered", "supported question is answered")
    check(result["citations"] == ["[handbook.pdf p.1]"], "the answer keeps the correct citation")

    # --- agent: citation repair --------------------------------------------
    result, _ = run_agent(
        [planner("search_documents", "annual leave days"),
         "Employees get 30 days. [handbook.pdf p.9]",
         "Employees get 24 days of annual leave. [handbook.pdf p.1]"],
        "how many annual leave days do employees get?",
    )
    check(result["status"] == "answered", "a bad citation is repaired on the second try")
    check("[handbook.pdf p.9]" not in result["citations"], "the invented page is dropped")

    # --- agent: refusal when citations never check out ---------------------
    result, _ = run_agent(
        [planner("search_documents", "annual leave days"),
         "Employees get 30 days. [handbook.pdf p.9]",
         "Employees get 30 days. [handbook.pdf p.9]"],
        "how many annual leave days do employees get?",
    )
    check(result["status"] == "refused", "two unverifiable citations end in a refusal")

    # --- agent: the model says the evidence does not answer ----------------
    result, _ = run_agent(
        [planner("search_documents", "annual leave days"), config.REFUSAL_TOKEN],
        "how many annual leave days do employees get?",
    )
    check(result["status"] == "refused", "NOT_IN_DOCS becomes a refusal, not an answer")

    # --- agent: clarifying question ----------------------------------------
    result, _ = run_agent(
        [planner("clarify", clarification="Which policy are you asking about, leave or notice period?")],
        "what is the policy?",
    )
    check(result["status"] == "clarified" and "policy" in result["answer"],
          "a vague question gets a clarifying question back")

    # --- agent: out-of-scope request ---------------------------------------
    result, _ = run_agent([planner("refuse")], "should I buy bitcoin?")
    check(result["status"] == "refused", "an out-of-scope question is refused by the plan")

    # --- agent: weak evidence gate -----------------------------------------
    result, fake = run_agent([planner("search_documents", "quantum entanglement")],
                             "what is quantum entanglement?")
    check(result["status"] == "refused", "weak document match is refused by the gate")
    check(len(fake.calls) == 1, "the gate refuses before the model can write an answer")

    # --- agent: web tools disabled -----------------------------------------
    _, fake = run_agent([planner("search_web", "capital of australia"),
                         "Canberra. [https://en.wikipedia.org/wiki/Canberra]"],
                        "what is the capital of australia?")
    check("Web tools are disabled" in fake.calls[0][1], "the planner is told when web tools are off")

    # --- citation normalisation --------------------------------------------
    evidence = [{"label": "[handbook.pdf p.1]", "text": "x", "source": "handbook.pdf", "page": 1, "score": 1.0}]
    check(bool(agent._cited(evidence, "Employees get 24 days [handbook.pdf, p.1].")),
          "a citation with a stray comma still counts")

    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    if FAILED:
        print("Failed: " + ", ".join(FAILED))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
