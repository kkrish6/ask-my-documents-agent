"""The local chat model, through Ollama. No API key, no cloud, no cost.

Install Ollama from https://ollama.com, then:
    ollama pull qwen3.5:4b          # or llama3.2:3b on an 8 GB laptop
"""

from __future__ import annotations

import config


class LLMUnavailable(RuntimeError):
    """Raised when Ollama is not running or the model is not pulled."""


def _import_ollama():
    try:
        import ollama  # noqa: PLC0415 - imported late so the rest works without it
    except ImportError as exc:  # pragma: no cover - dependency check
        raise LLMUnavailable("The ollama package is missing. Run: pip install -r requirements.txt") from exc
    return ollama


def available(model: str | None = None) -> bool:
    """True when Ollama is running and the chat model is pulled."""
    try:
        import ollama  # noqa: PLC0415

        names = set()
        for item in ollama.list().models:
            name = getattr(item, "model", None) or getattr(item, "name", "") or ""
            names.add(name)
            names.add(name.split(":")[0])
        wanted = model or config.CHAT_MODEL
        return wanted in names or f"{wanted}:latest" in names or wanted.split(":")[0] in names
    except Exception:  # noqa: BLE001 - any failure means "not available"
        return False


class OllamaLLM:
    def __init__(self, model: str = config.CHAT_MODEL) -> None:
        self.model = model

    def available(self) -> bool:
        return available(self.model)

    def chat(self, system: str, user: str, temperature: float = 0.0) -> str:
        ollama = _import_ollama()
        try:
            reply = ollama.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                options={"temperature": temperature},
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMUnavailable(
                f"Could not reach Ollama with model '{self.model}' ({exc}). "
                f"Start it with `ollama serve` and run `ollama pull {self.model}`."
            ) from exc
        message = reply.get("message") if isinstance(reply, dict) else getattr(reply, "message", None)
        if isinstance(message, dict):
            return message.get("content", "")
        return getattr(message, "content", "") or ""


class StubLLM:
    """Test double: canned replies, so the agent loop can be tested offline."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def available(self) -> bool:
        return True

    def chat(self, system: str, user: str, temperature: float = 0.0) -> str:
        self.calls.append((system, user))
        return self.replies.pop(0) if self.replies else ""


def get_llm() -> OllamaLLM:
    return OllamaLLM()


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply."""
    import json
    import re

    if not text:
        raise ValueError("empty reply")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end < start:
            raise ValueError(f"no JSON object in reply: {text[:200]!r}")
        candidate = text[start : end + 1]
    return json.loads(candidate)
