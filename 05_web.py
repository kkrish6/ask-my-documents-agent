"""Stage 5: the web tool, on its own.

Run:  python 05_web.py "newest stable Python release"

DuckDuckGo needs no key and no account. It reads public result pages, which is
why it is free - and also why it occasionally stops working for a minute.
"""

from __future__ import annotations

import sys

import tools


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        print('Usage: python 05_web.py "your search"')
        return 2
    query = " ".join(argv)
    result = tools.search_web(query)
    if not result["ok"]:
        print(result["error"])
        return 1
    for item in result["evidence"]:
        print(item["text"][:200])
        print(item["url"])
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
