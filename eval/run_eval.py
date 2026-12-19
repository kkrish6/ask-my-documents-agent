"""Score the agent on the fixed question sets.

Run:  python eval/run_eval.py                 # 30 document + 10 web questions
      python eval/run_eval.py --docs-only
      python eval/run_eval.py --limit 5       # quick check while tuning

Needs Ollama running with the model pulled. Writes eval/results.json and
eval/results.csv so you can look at every answer afterwards.

A question counts as "fully right" when both parts pass:
  * the answer contains the expected facts, and
  * the citation points at the right document and page (or, for web questions,
    at a real URL).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agent  # noqa: E402
import config  # noqa: E402
import llm as llm_module  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent


def load_questions(filename: str) -> list[dict]:
    return json.loads((EVAL_DIR / filename).read_text(encoding="utf-8"))["questions"]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower())


def facts_ok(keywords: list[list[str]], answer: str) -> bool:
    """Every group must have at least one alternative present in the answer."""
    text = normalize(answer)
    return bool(keywords) and all(any(alt.lower() in text for alt in group) for group in keywords)


def doc_citation_ok(citations: list[str], document: str, page: int) -> bool:
    wanted = f"p.{page}"
    return any(document in citation and wanted in citation.replace(" ", "") for citation in citations)


def url_citations(citations: list[str]) -> list[str]:
    return [citation for citation in citations if "http" in citation]


def domain_ok(citations: list[str], domains: list[str]) -> bool:
    for citation in url_citations(citations):
        lowered = citation.lower()
        if any(domain.lower() in lowered for domain in domains or []):
            return True
    return False


def score_doc_question(result: dict, spec: dict) -> dict:
    facts = facts_ok(spec["keywords"], result.get("answer", ""))
    cited = doc_citation_ok(result.get("citations", []), spec["expected_doc"], spec["expected_page"])
    return {
        "facts_ok": facts,
        "citation_ok": cited,
        "fully_right": facts and cited,
        "status": result.get("status", ""),
    }


def score_web_question(result: dict, spec: dict) -> dict:
    facts = facts_ok(spec["keywords"], result.get("answer", ""))
    cited = bool(url_citations(result.get("citations", [])))
    return {
        "facts_ok": facts,
        "citation_ok": cited,
        "strong_source": domain_ok(result.get("citations", []), spec.get("expected_domains", [])),
        "fully_right": facts and cited,
        "status": result.get("status", ""),
    }


def run(questions: list[dict], kind: str, model) -> list[dict]:
    rows = []
    for index, spec in enumerate(questions, start=1):
        result = agent.answer_question(
            spec["question"],
            llm=model,
            allow_web=(kind == "web"),
        )
        scored = score_web_question(result, spec) if kind == "web" else score_doc_question(result, spec)
        mark = "PASS" if scored["fully_right"] else "fail"
        print(f"[{index:>2}/{len(questions)}] {mark} {spec['id']} {spec['question']}")
        print(f"         -> {result['status']}: {normalize(result.get('answer',''))[:160]}")
        print(f"         cites: {', '.join(result.get('citations', [])) or 'none'}")
        rows.append(
            {
                "id": spec["id"],
                "kind": kind,
                "question": spec["question"],
                "status": result["status"],
                "answer": result.get("answer", ""),
                "citations": result.get("citations", []),
                **scored,
            }
        )
    return rows


def write_outputs(rows: list[dict]) -> None:
    (EVAL_DIR / "results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with (EVAL_DIR / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "kind", "question", "status", "fully_right", "facts_ok", "citation_ok", "answer", "citations"],
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "citations": " ".join(row.get("citations", []))})
    print(f"\nWrote {EVAL_DIR / 'results.json'} and {EVAL_DIR / 'results.csv'}")


def selftest() -> int:
    """Prove the scorer does what the docstring says, without needing a model."""
    doc_ok = {"status": "answered", "answer": "Employees get 24 days of annual leave.", "citations": ["[handbook.pdf p.2]"]}
    doc_wrong_page = {"status": "answered", "answer": "Employees get 24 days of annual leave.", "citations": ["[handbook.pdf p.1]"]}
    doc_no_fact = {"status": "answered", "answer": "It is in the policy.", "citations": ["[handbook.pdf p.2]"]}
    web_ok = {"status": "answered", "answer": "Canberra.", "citations": ["[https://en.wikipedia.org/wiki/Canberra]"]}
    web_no_url = {"status": "answered", "answer": "Canberra.", "citations": []}

    spec_doc = {"expected_doc": "handbook.pdf", "expected_page": 2, "keywords": [["24 days"]]}
    spec_web = {"keywords": [["canberra"]], "expected_domains": ["wikipedia.org"]}

    checks = [
        (score_doc_question(doc_ok, spec_doc)["fully_right"] is True, "correct doc answer scores"),
        (score_doc_question(doc_wrong_page, spec_doc)["fully_right"] is False, "wrong page fails"),
        (score_doc_question(doc_no_fact, spec_doc)["fully_right"] is False, "missing fact fails"),
        (score_web_question(web_ok, spec_web)["fully_right"] is True, "correct web answer scores"),
        (score_web_question(web_no_url, spec_web)["fully_right"] is False, "web answer without URL fails"),
        (score_web_question(web_ok, spec_web)["strong_source"] is True, "expected domain recognised"),
    ]
    for passed, label in checks:
        print(("ok   " if passed else "FAIL ") + label)
    return 0 if all(passed for passed, _ in checks) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the agent on the eval questions.")
    parser.add_argument("--docs-only", action="store_true", help="only the 30 document questions")
    parser.add_argument("--web-only", action="store_true", help="only the 10 web questions")
    parser.add_argument("--limit", type=int, default=0, help="stop after N questions in each set")
    parser.add_argument("--model", default=config.OLLAMA_MODEL, help="Ollama model name")
    parser.add_argument("--selftest", action="store_true", help="check the scoring logic and exit")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    model = llm_module.OllamaLLM(model=args.model)
    if not model.available():
        print(f"Ollama is not reachable, or the model '{args.model}' is not pulled.")
        print(f"  ollama serve\n  ollama pull {args.model}")
        return 1

    rows: list[dict] = []
    doc_questions = [] if args.web_only else load_questions("questions_docs.json")
    web_questions = [] if args.docs_only else load_questions("questions_web.json")
    if args.limit:
        doc_questions = doc_questions[: args.limit]
        web_questions = web_questions[: args.limit]

    if doc_questions:
        print(f"=== Document questions ({len(doc_questions)}) ===")
        rows.extend(run(doc_questions, "docs", model))
    if web_questions:
        print(f"\n=== Web questions ({len(web_questions)}) ===")
        rows.extend(run(web_questions, "web", model))

    doc_rows = [row for row in rows if row["kind"] == "docs"]
    web_rows = [row for row in rows if row["kind"] == "web"]
    print("\n=== Summary ===")
    if doc_rows:
        doc_right = sum(1 for row in doc_rows if row["fully_right"])
        print(f"Documents: fully right {doc_right} out of {len(doc_rows)}")
    if web_rows:
        web_right = sum(1 for row in web_rows if row["fully_right"])
        strong = sum(1 for row in web_rows if row.get("strong_source"))
        print(f"Web: fully right {web_right} out of {len(web_rows)} ({strong} cited an expected source)")
    refused = sum(1 for row in rows if row["status"] == "refused")
    print(f"Refused or asked for clarification: {refused} of {len(rows)}")

    if doc_rows and not args.limit and not args.web_only:
        right = sum(1 for row in doc_rows if row["fully_right"])
        print(f'\nResume line: "Built a RAG agent over PDFs with local embeddings and page-level '
              f'citations; fully right {right} out of {len(doc_rows)} eval questions."')

    write_outputs(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
