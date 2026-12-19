"""The local model, through Ollama. No API key, no cloud, no cost.

Ollama runs on your laptop and answers on http://localhost:11434.
Install it from https://ollama.com, then `ollama pull llama3.2`.
"""

from __future__ import annotations

import json
import re

import requests

import config


class LLMUnavailable(RuntimeError):
    """Raised when Ollama is not running or the model is not pulled."""


class OllamaLLM:
    def __init__(self, model: str = config.OLLAMA_MODEL, url: str = config.OLLAMA_URL) -> None:
        self.model = model
        self.url = url.rstrip("/")

    def available(self) -> bool:
        try:
            response = requests.get(f"{self.url}/api/tags", timeout=3)
            response.raise_for_status()
            names = {item.get("name", "") for item in response.json().get("models", [])}
        except Exception:
            return False
        return self.model in names or f"{self.model}:latest" in names

    def chat(self, system: str, user: str, temperature: float = 0.0) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        try:
            response = requests.post(f"{self.url}/api/chat", json=payload, timeout=300)
            response.raise_for_status()
            return response.json()["message"]["content"]
        except Exception as exc:  # noqa: BLE001
            raise LLMUnavailable(
                f"Could not reach Ollama at {self.url} with model '{self.model}' ({exc}). "
                f"Start it with `ollama serve` and run `ollama pull {self.model}`."
            ) from exc


class StubLLM:
    """Test double: returns canned replies so the agent loop can be tested offline."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def available(self) -> bool:
        return True

    def chat(self, system: str, user: str, temperature: float = 0.0) -> str:
        self.calls.append((system, user))
        if not self.replies:
            return ""
        return self.replies.pop(0)


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply."""
    if not text:
        raise ValueError("empty reply")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end < start:
            raise ValueError(f"no JSON object in reply: {text[:200]!r}")
        candidate = text[start : end + 1]
    return json.loads(candidate)


def get_llm():
    return OllamaLLM()
