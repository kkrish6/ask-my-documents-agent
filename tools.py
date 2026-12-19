"""The agent's tools: your documents, DuckDuckGo, and Wikipedia.

Each tool returns the same shape so the agent can treat them alike:

    {"tool": name, "ok": bool, "query": str, "evidence": [...], "error": str|None}

An evidence item carries a ``label`` - the exact string the answer must cite,
like ``[handbook.pdf p.3]`` or ``[https://example.com/page]``.
"""

from __future__ import annotations

import time

import requests

import config
import retrieve

TOOL_NAMES = ("search_documents", "search_web", "search_wikipedia")


def _empty(tool: str, query: str, error: str | None = None) -> dict:
    return {"tool": tool, "ok": False, "query": query, "evidence": [], "error": error}


def search_documents(query: str, k: int | None = None) -> dict:
    """Search the PDFs you indexed. Returns chunks with page citations."""
    try:
        hits = retrieve.search(query, k or config.TOP_K)
    except retrieve.IndexMissing as exc:
        return _empty("search_documents", query, str(exc))
    except Exception as exc:  # noqa: BLE001
        return _empty("search_documents", query, f"document search failed: {exc}")

    evidence = [
        {
            "label": hit["label"],
            "text": hit["text"],
            "source": hit["source"],
            "page": hit["page"],
            "score": round(hit["score"], 4),
        }
        for hit in hits
    ]
    best = max((hit["score"] for hit in hits), default=0.0)
    return {
        "tool": "search_documents",
        "ok": bool(evidence),
        "query": query,
        "evidence": evidence,
        "best_score": round(best, 4),
        "error": None,
    }


def _normalize_url(url: str) -> str:
    if not url:
        return ""
    if url.startswith("//"):
        return "https:" + url
    if url.startswith("/"):
        return "https://duckduckgo.com" + url
    return url


def search_web(query: str, max_results: int = 5, attempts: int = 2) -> dict:
    """DuckDuckGo search. No API key, no account.

    DuckDuckGo rate-limits quickly, so an empty or failed call is retried once
    before the tool reports that it found nothing.
    """
    try:
        from ddgs import DDGS  # imported here so the rest works without it
    except ImportError:
        return _empty("search_web", query, "ddgs is not installed. Run: pip install -r requirements.txt")

    raw = None
    last_error = ""
    for attempt in range(max(1, attempts)):
        try:
            with DDGS() as client:
                raw = client.text(query, max_results=max_results)
            if raw:
                break
            last_error = "DuckDuckGo returned no results"
        except Exception as exc:  # noqa: BLE001 - rate limits and network errors happen
            last_error = str(exc)
            raw = None
        if attempt + 1 < attempts:
            time.sleep(2)

    if not raw:
        return _empty(
            "search_web",
            query,
            f"web search returned nothing ({last_error}); DuckDuckGo rate-limits quickly, try again in a minute",
        )

    evidence = []
    for item in raw or []:
        url = _normalize_url(item.get("href") or item.get("url") or "")
        if not url:
            continue
        title = (item.get("title") or "").strip()
        snippet = (item.get("body") or "").strip()
        evidence.append(
            {
                "label": f"[{url}]",
                "text": f"{title}. {snippet}".strip(),
                "url": url,
                "source": url,
                "page": None,
                "score": None,
            }
        )
    return {"tool": "search_web", "ok": bool(evidence), "query": query, "evidence": evidence, "error": None}


def search_wikipedia(query: str, max_results: int = 3) -> dict:
    """Wikipedia lookup: search for the closest article, return its summary."""
    headers = {"User-Agent": "ask-my-documents-agent/1.0 (local learning project)"}
    try:
        found = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": max_results,
            },
            headers=headers,
            timeout=15,
        )
        found.raise_for_status()
        results = found.json().get("query", {}).get("search", [])
    except Exception as exc:  # noqa: BLE001
        return _empty("search_wikipedia", query, f"wikipedia search failed: {exc}")

    evidence = []
    for item in results:
        title = item.get("title", "")
        if not title:
            continue
        try:
            summary = requests.get(
                "https://en.wikipedia.org/api/rest_v1/page/summary/" + title.replace(" ", "_"),
                headers=headers,
                timeout=15,
            )
            summary.raise_for_status()
            payload = summary.json()
        except Exception:  # noqa: BLE001 - skip an article we cannot summarise
            continue
        url = payload.get("content_urls", {}).get("desktop", {}).get("page") or (
            "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")
        )
        extract = (payload.get("extract") or "").strip()
        if not extract:
            continue
        evidence.append(
            {
                "label": f"[{url}]",
                "text": f"{title}. {extract}",
                "url": url,
                "source": url,
                "page": None,
                "score": None,
            }
        )
    return {
        "tool": "search_wikipedia",
        "ok": bool(evidence),
        "query": query,
        "evidence": evidence,
        "error": None,
    }


def run_tool(name: str, query: str, k: int | None = None) -> dict:
    if name == "search_documents":
        return search_documents(query, k)
    if name == "search_web":
        return search_web(query)
    if name == "search_wikipedia":
        return search_wikipedia(query)
    return _empty(name, query, f"unknown tool {name!r}")
