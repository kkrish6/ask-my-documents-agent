"""Stage 7: score the agent on the 40 questions in questions.json.

Run:  python 07_eval.py                # everything
      python 07_eval.py --local        # the 30 document questions
      python 07_eval.py --limit 5      # quick check while tuning
      python 07_eval.py --selftest     # check the scorer, no model needed

Two checks per question: was the answer right, and was the citation right.
The number to quote is LOCAL FULLY RIGHT: right answer, right page, or a
correct refusal for the four questions the PDFs cannot answer.

Writes eval_results.json and eval_results.csv so you can read every answer.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import agent
import config
import llm as llm_module

ROOT = Path(__file__).resolve().parent
QUESTIONS = ROOT / "questions.json"


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower())


def facts_ok(keywords: list[list[str]], answer: str) -> bool:
    text = normalize(answer)
    return bool(keywords) and all(any(alt.lower() in text for alt in group) for group in keywords)


def citation_ok(citations: list[str], doc: str, pages: list[int]) -> bool:
    for page in pages:
        if not any(doc in c and f"p.{page}" in c.replace(" ", "") for c in citations):
            return False
    return True


def url_citations(citations: list[str]) -> list[str]:
    return [c for c in citations if "http" in c]


def domain_ok(citations: list[str], domains: list[str]) -> bool:
    return any(d.lower() in c.lower() for c in url_citations(citations) for d in (domains or []))


def score_local(spec: dict, result: dict) -> dict:
    if spec.get("expect") == "refuse":
        refused = result["status"] == "refused"
        return {"answer_ok": refused, "citation_ok": refused, "fully_right": refused, "status": result["status"]}
    facts = facts_ok(spec["keywords"], result.get("answer", ""))
    cited = citation_ok(result.get("citations", []), spec["doc"], spec["pages"])
    return {
        "answer_ok": facts,
        "citation_ok": cited,
        "fully_right": facts and cited,
        "status": result["status"],
    }


def score_web(spec: dict, result: dict) -> dict:
    facts = facts_ok(spec["keywords"], result.get("answer", ""))
    cited = bool(url_citations(result.get("citations", [])))
    return {
        "answer_ok": facts,
        "citation_ok": cited,
        "fully_right": facts and cited,
        "strong_source": domain_ok(result.get("citations", []), spec.get("domains", [])),
        "status": result["status"],
    }


def run(questions: list[dict], model) -> list[dict]:
    rows = []
    for index, spec in enumerate(questions, start=1):
        result = agent.answer_question(
            spec["question"], llm=model, allow_web=(spec["type"] == "web")
        )
        scored = score_web(spec, result) if spec["type"] == "web" else score_local(spec, result)
        print(f"[{index:>2}/{len(questions)}] {'PASS' if scored['fully_right'] else 'fail'} "
              f"{spec['id']} {spec['question']}")
        print(f"         -> {result['status']}: {normalize(result.get('answer', ''))[:150]}")
        print(f"         cites: {', '.join(result.get('citations', [])) or 'none'}")
        rows.append(
            {
                "id": spec["id"],
                "type": spec["type"],
                "kind": spec.get("kind", ""),
                "question": spec["question"],
                "status": result["status"],
                "answer": result.get("answer", ""),
                "citations": result.get("citations", []),
                **scored,
            }
        )
    return rows


def write_outputs(rows: list[dict]) -> None:
    (ROOT / "eval_results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with (ROOT / "eval_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "type", "kind", "question", "status", "answer_ok", "citation_ok",
                        "fully_right", "answer", "citations"],
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "citations": " ".join(row.get("citations", []))})
    print(f"\nWrote {ROOT / 'eval_results.json'} and {ROOT / 'eval_results.csv'}")


def selftest() -> int:
    checks = [
        (score_local({"keywords": [["24 days"]], "doc": "h.pdf", "pages": [2]},
                     {"status": "answered", "answer": "24 days of annual leave.", "citations": ["[h.pdf p.2]"]})["fully_right"],
         "correct local answer and citation"),
        (not score_local({"keywords": [["24 days"]], "doc": "h.pdf", "pages": [2]},
                         {"status": "answered", "answer": "24 days.", "citations": ["[h.pdf p.1]"]})["fully_right"],
         "wrong page fails"),
        (score_local({"expect": "refuse"}, {"status": "refused", "answer": "", "citations": []})["fully_right"],
         "a correct refusal counts"),
        (not score_local({"expect": "refuse"}, {"status": "answered", "answer": "x", "citations": ["[h.pdf p.1]"]})["fully_right"],
         "answering a no-answer question fails"),
        (score_local({"keywords": [["60 days"], ["10 minutes"]], "doc": "h.pdf", "pages": [2, 3]},
                     {"status": "answered", "answer": "60 days notice, 10 minutes to acknowledge.",
                      "citations": ["[h.pdf p.2]", "[h.pdf p.3]"]})["fully_right"],
         "two-page answer with both citations"),
        (not score_local({"keywords": [["60 days"], ["10 minutes"]], "doc": "h.pdf", "pages": [2, 3]},
                         {"status": "answered", "answer": "60 days notice, 10 minutes.",
                          "citations": ["[h.pdf p.2]"]})["fully_right"],
         "two-page answer missing one citation fails"),
        (score_web({"keywords": [["canberra"]], "domains": ["wikipedia.org"]},
                   {"status": "answered", "answer": "Canberra.", "citations": ["[https://en.wikipedia.org/wiki/Canberra]"]})["fully_right"],
         "web answer with a real source"),
        (not score_web({"keywords": [["canberra"]]}, {"status": "answered", "answer": "Canberra.", "citations": []})["fully_right"],
         "web answer without a URL fails"),
    ]
    for passed, label in checks:
        print(("ok   " if passed else "FAIL ") + label)
    return 0 if all(passed for passed, _ in checks) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the agent on questions.json.")
    parser.add_argument("--local", action="store_true", help="only the document questions")
    parser.add_argument("--web", action="store_true", help="only the web questions")
    parser.add_argument("--limit", type=int, default=0, help="stop after N questions in each set")
    parser.add_argument("--model", default=config.CHAT_MODEL)
    parser.add_argument("--selftest", action="store_true", help="check the scoring logic and exit")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    if not llm_module.available(args.model):
        print(f"Ollama is not reachable, or the model '{args.model}' is not pulled.")
        print("  ollama serve")
        print(f"  ollama pull {args.model}")
        print("Stages 1 to 3 run without it.")
        return 1

    everything = load_questions()
    local = [] if args.web else [q for q in everything if q["type"] == "local"]
    web = [] if args.local else [q for q in everything if q["type"] == "web"]
    if args.limit:
        local, web = local[: args.limit], web[: args.limit]

    model = llm_module.OllamaLLM(model=args.model)
    rows: list[dict] = []
    if local:
        print(f"=== Local questions ({len(local)}) ===")
        rows += run(local, model)
    if web:
        print(f"\n=== Web questions ({len(web)}) ===")
        rows += run(web, model)

    local_rows = [r for r in rows if r["type"] == "local"]
    web_rows = [r for r in rows if r["type"] == "web"]
    answerable = [r for r in local_rows if r["kind"] != "no-answer"]
    refusals = [r for r in local_rows if r["kind"] == "no-answer"]

    print("\n=== Six numbers ===")
    if answerable:
        right_answer = sum(1 for r in answerable if r["answer_ok"])
        right_cite = sum(1 for r in answerable if r["citation_ok"])
        both = sum(1 for r in answerable if r["fully_right"])
        print(f"1. local answer correct:   {right_answer}/{len(answerable)}")
        print(f"2. local citation correct: {right_cite}/{len(answerable)}")
        print(f"3. local fully right:      {both}/{len(answerable)}")
    if refusals:
        refused = sum(1 for r in refusals if r["fully_right"])
        print(f"4. must-refuse handled:    {refused}/{len(refusals)}")
    if web_rows:
        web_answer = sum(1 for r in web_rows if r["answer_ok"])
        web_cited = sum(1 for r in web_rows if r["citation_ok"])
        web_both = sum(1 for r in web_rows if r["fully_right"])
        print(f"5. web answer correct:     {web_answer}/{len(web_rows)}")
        print(f"6. web cited a real source:{web_cited}/{len(web_rows)}")
        print(f"7. web fully right:        {web_both}/{len(web_rows)}")

    if local_rows and not args.limit and not args.web:
        fully = sum(1 for r in local_rows if r["fully_right"])
        print(f"\nLOCAL FULLY RIGHT: {fully} out of {len(local_rows)}")
        print(f'Resume line: "Built a RAG agent over PDFs with local embeddings and page-level '
              f'citations; fully right {fully} out of {len(local_rows)} eval questions."')

    write_outputs(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
