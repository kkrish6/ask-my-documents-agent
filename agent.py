"""The agent loop: decide what to do, gather evidence, then answer or refuse.

One question goes through these steps:

1. Plan      - the model picks a tool, or decides to ask a clarifying question.
2. Retrieve  - the chosen tool runs and returns evidence with citation labels.
3. Gate      - if the evidence is too weak, the agent refuses instead of guessing.
               A weak document hit may trigger one web search as a second step.
4. Answer    - the model writes 1-4 sentences using only that evidence.
5. Verify    - every citation in the answer must match a label we supplied.
               A bad citation gets one repair attempt; then the agent refuses.

Steps 3 and 5 are plain code, not model judgement, so the agent cannot
invent a page number or answer from thin air.
"""

from __future__ import annotations

import re

import config
import llm as llm_module
import tools

PLANNER_SYSTEM = """You plan how to answer a question using tools.
Reply with one JSON object and nothing else.

Tools:
- "search_documents": search the user's own PDF library. Use this first for anything that could be about their documents, projects, policies, notes or data.
- "search_web": live DuckDuckGo search. Use for current events, prices, or general facts unlikely to be in the PDFs.
- "search_wikipedia": encyclopedia lookup for stable general facts about people, places, history or science.
- "clarify": ask the user a short question when the request is too vague to search.
- "refuse": use when no document or search could answer it, for example personal advice or private data you do not have.

Reply exactly like this:
{"action": "search_documents", "query": "search text", "reason": "one short sentence", "clarification": ""}
"""

ANSWER_SYSTEM = """You answer questions using only the evidence given to you.

Rules:
1. Use only the evidence. If it does not contain the answer, reply exactly: NOT_IN_EVIDENCE
2. Cite after the sentence the evidence supports, copying the label exactly as given, including the square brackets. For example: [handbook.pdf p.3] or [https://example.com/page]
3. Use 1 to 4 short sentences. No preamble, no restating the question.
4. Never invent a file name, page number or URL that is not in a label you were given.
"""

NOT_IN_EVIDENCE = "NOT_IN_EVIDENCE"


def _normalize(text: str) -> str:
    return re.sub(r"[\s,]+", "", (text or "")).lower()


def _cited(evidence: list[dict], answer: str) -> list[dict]:
    """Evidence items whose label actually appears in the answer."""
    flat = _normalize(answer)
    return [item for item in evidence if _normalize(item["label"]) in flat]


def _format_evidence(evidence: list[dict]) -> str:
    blocks = []
    for index, item in enumerate(evidence, start=1):
        blocks.append(f"EVIDENCE {index} {item['label']}\n{item['text']}")
    return "\n\n".join(blocks)


def _plan(llm, question: str, allow_web: bool) -> dict:
    user = f"Question: {question}\n"
    if not allow_web:
        user += "\nWeb tools are disabled for this run: choose search_documents, clarify or refuse."
    try:
        reply = llm.chat(PLANNER_SYSTEM, user)
        plan = llm_module.extract_json(reply)
    except Exception:  # noqa: BLE001 - a broken plan falls back to document search
        plan = {"action": "search_documents", "query": question, "reason": "planner reply was not usable"}

    action = str(plan.get("action", "")).strip().lower()
    if action not in {"search_documents", "search_web", "search_wikipedia", "clarify", "refuse"}:
        action = "search_documents"
    if action in {"search_web", "search_wikipedia"} and not allow_web:
        action = "search_documents"
    plan["action"] = action
    plan["query"] = str(plan.get("query") or question).strip()
    return plan


def answer_question(
    question: str,
    llm=None,
    k: int | None = None,
    allow_web: bool | None = None,
) -> dict:
    """Run the whole loop for one question and return a result dict."""
    question = (question or "").strip()
    if not question:
        raise ValueError("Ask a question first.")

    llm = llm or llm_module.get_llm()
    allow_web = config.ALLOW_WEB if allow_web is None else allow_web
    k = k or config.TOP_K

    result = {
        "question": question,
        "status": "refused",
        "answer": "",
        "citations": [],
        "evidence": [],
        "steps": [],
        "reason": "",
    }

    plan = _plan(llm, question, allow_web)
    result["steps"].append({"step": "plan", **plan})

    if plan["action"] == "clarify":
        clarification = (plan.get("clarification") or "").strip()
        if not clarification:
            clarification = "Which document or topic should I look at?"
        result.update(status="clarified", answer=clarification, reason=plan.get("reason", ""))
        return result

    if plan["action"] == "refuse":
        result["reason"] = plan.get("reason") or "This question is outside what the documents can answer."
        result["answer"] = (
            "I can't answer that from the documents I have. "
            "Try asking about something in the PDFs in sample_docs."
        )
        return result

    evidence: list[dict] = []
    tool_result = tools.run_tool(plan["action"], plan["query"], k)
    result["steps"].append(
        {
            "step": "tool",
            "tool": tool_result["tool"],
            "query": tool_result["query"],
            "found": len(tool_result["evidence"]),
            "error": tool_result.get("error"),
        }
    )
    evidence.extend(tool_result["evidence"])

    # A weak document hit is worth one external search, if web tools are on.
    if plan["action"] == "search_documents" and allow_web:
        best = tool_result.get("best_score", 0.0)
        if best < config.MIN_DOC_SCORE:
            web_result = tools.search_web(question)
            result["steps"].append(
                {
                    "step": "tool",
                    "tool": web_result["tool"],
                    "query": web_result["query"],
                    "found": len(web_result["evidence"]),
                    "error": web_result.get("error"),
                    "why": f"document match was weak (best {best:.3f} < {config.MIN_DOC_SCORE})",
                }
            )
            evidence.extend(web_result["evidence"])

    # Gate: no usable evidence means refuse, before the model can invent anything.
    doc_scores = [item.get("score") or 0.0 for item in evidence if item.get("score") is not None]
    strong_docs = [score for score in doc_scores if score >= config.MIN_DOC_SCORE]
    external = [item for item in evidence if item.get("score") is None]
    if not strong_docs and not external:
        result["reason"] = (
            "Nothing in the indexed documents (or the web search) supported an answer."
        )
        result["answer"] = (
            "I couldn't find anything in the documents that answers that. "
            "If it should be there, check the PDF is in sample_docs and re-run the pipeline."
        )
        result["evidence"] = evidence
        return result

    usable = [item for item in evidence if item.get("score") is None or item["score"] >= config.MIN_DOC_SCORE]

    user_prompt = f"Question: {question}\n\n{_format_evidence(usable)}"
    reply = llm.chat(ANSWER_SYSTEM, user_prompt).strip()

    if reply.strip().rstrip(".").upper() == NOT_IN_EVIDENCE:
        result["reason"] = "The model said the evidence does not contain the answer."
        result["answer"] = "The documents don't contain an answer to that."
        result["evidence"] = usable
        return result

    cited = _cited(usable, reply)
    if not cited:
        # One repair attempt: show the allowed labels and ask again.
        repair_prompt = (
            f"Question: {question}\n\n{_format_evidence(usable)}\n\n"
            "Your previous answer cited something that is not in the evidence:\n"
            f"{reply}\n\n"
            "Rewrite it using only these labels, copied exactly: "
            + ", ".join(item["label"] for item in usable)
            + ". If the evidence does not answer the question, reply exactly NOT_IN_EVIDENCE."
        )
        reply = llm.chat(ANSWER_SYSTEM, repair_prompt).strip()
        result["steps"].append({"step": "repair", "why": "answer had no valid citation"})
        if reply.strip().rstrip(".").upper() == NOT_IN_EVIDENCE:
            result["reason"] = "No supported answer after the citation repair."
            result["answer"] = "The documents don't contain an answer to that."
            result["evidence"] = usable
            return result
        cited = _cited(usable, reply)

    if not cited:
        result["reason"] = "The model answer had no citation that matched the evidence."
        result["answer"] = (
            "I found related text but could not produce an answer with a verifiable citation, "
            "so I'm not going to guess."
        )
        result["evidence"] = usable
        return result

    result.update(
        status="answered",
        answer=reply,
        citations=[item["label"] for item in cited],
        evidence=usable,
        reason="",
    )
    return result
