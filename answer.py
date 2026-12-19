"""Step 5: ask a question and get an answer with page citations.

Run:  python answer.py "how many annual leave days do I get?"
      python answer.py "who won the 2011 cricket world cup?" --trace
      python answer.py "on-call escalation" --no-web --json

Needs Ollama running with the model pulled:
    ollama serve
    ollama pull llama3.2
"""

from __future__ import annotations

import argparse
import json
import sys

import agent
import config
import llm as llm_module


def print_result(result: dict, show_trace: bool) -> None:
    status = result["status"]
    if status == "answered":
        print(result["answer"])
        print("\nSources: " + ", ".join(result["citations"]))
    elif status == "clarified":
        print("I need one more detail: " + result["answer"])
    else:
        print(result["answer"])
        if result.get("reason"):
            print(f"({result['reason']})")

    if show_trace:
        print("\n--- how it decided ---")
        for step in result["steps"]:
            print("  " + json.dumps(step, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask a question about your PDFs.")
    parser.add_argument("question", help="your question")
    parser.add_argument("--k", type=int, default=config.TOP_K, help="chunks to retrieve")
    parser.add_argument("--no-web", action="store_true", help="use only your documents")
    parser.add_argument("--trace", action="store_true", help="show the agent's steps")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args(argv)

    model = llm_module.get_llm()
    if not model.available():
        print(f"Ollama is not reachable, or the model '{config.OLLAMA_MODEL}' is not pulled.")
        print("  Install Ollama from https://ollama.com, then:")
        print("    ollama serve")
        print(f"    ollama pull {config.OLLAMA_MODEL}")
        print("The pipeline scripts (ingest, chunk, index, retrieve) run without it.")
        return 1

    try:
        result = agent.answer_question(
            args.question,
            llm=model,
            k=args.k,
            allow_web=not args.no_web,
        )
    except llm_module.LLMUnavailable as exc:
        print(exc)
        return 1

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print_result(result, args.trace)
    return 0 if result["status"] != "refused" else 2


if __name__ == "__main__":
    sys.exit(main())
