"""Stage 4: answer from the retrieved text, and cite the page.

Run:  python 04_answer.py "how many annual leave days do I get?"
      python 04_answer.py "what is the notice period?" --k 6 --trace

No tools yet: this stage only reads your PDFs. The rule at the bottom of the
prompt - reply NOT_IN_DOCS when the context does not answer - is the whole
difference between a search box and a grounded answer.

Needs Ollama:  ollama serve  &&  ollama pull qwen3.5:4b
"""

from __future__ import annotations

import argparse
import sys

import config
import llm as llm_module
import retrieval

RULES = (
    "Answer only from the numbered context.\n"
    "Cite every claim as [source p.page], copying the label exactly as given.\n"
    f"If the context does not answer the question, reply with exactly: {config.REFUSAL_TOKEN}"
)


def format_context(hits: list[dict]) -> str:
    return "\n\n".join(f"{hit['label']}\n{hit['text']}" for hit in hits)


def answer(question: str, k: int | None = None, model=None) -> dict:
    hits = retrieval.search(question, k)
    if not hits:
        return {"status": "refused", "answer": "The documents don't contain an answer to that.", "hits": []}
    model = model or llm_module.get_llm()
    prompt = f"Context:\n{format_context(hits)}\n\nQuestion: {question}"
    reply = model.chat(RULES, prompt).strip()
    if reply.rstrip(".").upper() == config.REFUSAL_TOKEN:
        return {
            "status": "refused",
            "answer": "The documents don't contain an answer to that.",
            "hits": hits,
        }
    cited = [hit["label"] for hit in hits if hit["label"].replace(" ", "") in reply.replace(" ", "")]
    return {"status": "answered" if cited else "uncited", "answer": reply, "hits": hits, "citations": cited}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Answer a question from your PDFs.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--trace", action="store_true", help="also show the retrieved chunks")
    args = parser.parse_args(argv)

    if not llm_module.available():
        print(f"Ollama is not reachable, or the model '{config.CHAT_MODEL}' is not pulled.")
        print("  ollama serve")
        print(f"  ollama pull {config.CHAT_MODEL}")
        print("Stages 1 to 3 run without it.")
        return 1

    try:
        result = answer(args.question, args.k)
    except llm_module.LLMUnavailable as exc:
        print(exc)
        return 1

    print(result["answer"])
    if result.get("citations"):
        print("\nSources: " + ", ".join(result["citations"]))
    if args.trace:
        print("\n--- retrieved ---")
        for hit in result["hits"]:
            print(f"  {hit['label']}  distance={hit['distance']:.3f}")
    return 0 if result["status"] == "answered" else 2


if __name__ == "__main__":
    sys.exit(main())
