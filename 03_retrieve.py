"""Stage 3: search the index, with no model in the loop.

Run:  python 03_retrieve.py "how many retries does a failed job get?"
      python 03_retrieve.py "on-call escalation" --k 6 --json

Check this before you blame the prompt. If the right page is not in the top
few hits here, no prompt later will save the answer. Distance is closeness:
lower is closer, and what matters is that the right chunk is in the top k.
"""

from __future__ import annotations

import argparse
import json
import sys

import config
import retrieval


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search your indexed PDFs.")
    parser.add_argument("question", help="what to search for")
    parser.add_argument("--k", type=int, default=config.TOP_K, help="how many chunks to show")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)

    try:
        hits = retrieval.search(args.question, args.k)
    except FileNotFoundError as exc:
        print(exc)
        return 1

    if args.json:
        print(json.dumps(hits, indent=2))
        return 0
    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. {hit['label']}  distance={hit['distance']:.3f}")
        print(f"   {hit['text'][:280]}{'...' if len(hit['text']) > 280 else ''}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
