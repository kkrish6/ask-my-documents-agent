"""Stage 6: two tools, and the agent picks one.

Run:  python 06_agent.py "how many retries does a failed job get?"
      python 06_agent.py "what is the monthly SLA?" --trace
      python 06_agent.py "how often should panels be cleaned?" --no-web

The model chooses the tool. Everything after that is code: the refusal gate
and the citation check cannot be talked around by a confident-sounding model.
"""

from __future__ import annotations

import argparse
import json
import sys

import agent
import config
import llm as llm_module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the agent a question.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=config.TOP_K, help="chunks to retrieve")
    parser.add_argument("--no-web", action="store_true", help="use only your documents")
    parser.add_argument("--trace", action="store_true", help="show the steps it took")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args(argv)

    if not llm_module.available():
        print(f"Ollama is not reachable, or the model '{config.CHAT_MODEL}' is not pulled.")
        print("  ollama serve")
        print(f"  ollama pull {config.CHAT_MODEL}")
        print("Stages 1 to 3 run without it.")
        return 1

    try:
        result = agent.answer_question(
            args.question, llm=llm_module.get_llm(), k=args.k, allow_web=not args.no_web
        )
    except llm_module.LLMUnavailable as exc:
        print(exc)
        return 1

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["status"] == "answered" else 2

    if result["status"] == "answered":
        print(result["answer"])
        print("\nSources: " + ", ".join(result["citations"]))
    elif result["status"] == "clarified":
        print("I need one more detail: " + result["answer"])
    else:
        print(result["answer"])
        if result.get("reason"):
            print(f"({result['reason']})")

    if args.trace:
        print("\n--- how it decided ---")
        for step in result["steps"]:
            print("  " + json.dumps(step, ensure_ascii=False))
    return 0 if result["status"] == "answered" else 2


if __name__ == "__main__":
    sys.exit(main())
