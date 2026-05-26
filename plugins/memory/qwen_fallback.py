from __future__ import annotations

import json
import logging
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """You are a memory classifier.

Return ONLY valid JSON.

Classify:
1 memory type
2 importance
3 entities
4 should_store

Message:
"{message}"

Output:
{{
"memory_type":"",
"importance":0.0,
"entities":[],
"should_store":true
}}"""


class QwenFallback:
    """Local Ollama qwen fallback. This is only called after confidence gating."""

    def __init__(
        self,
        *,
        model: str = "qwen2.5:0.5b",
        endpoint: str = "http://localhost:11434",
        timeout_seconds: float = 8.0,
    ) -> None:
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def classify(self, message: str) -> dict[str, Any]:
        prompt = PROMPT_TEMPLATE.format(message=message.replace('"', '\\"'))
        for attempt in range(2):
            try:
                raw = self._generate(prompt)
                parsed = json.loads(raw)
                return self._validate(parsed)
            except Exception as exc:
                logger.warning("qwen fallback attempt %s failed: %s", attempt + 1, exc)
        return {
            "memory_type": "temporary",
            "importance": 0.2,
            "entities": [],
            "should_store": True,
        }

    def _generate(self, prompt: str) -> str:
        try:
            import ollama

            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                stream=False,
                options={"temperature": 0.1},
            )
            return str(response.get("response", "")).strip()
        except Exception:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1},
            }
            body = json.dumps(payload).encode("utf-8")
            request = urllib.request.Request(
                f"{self.endpoint}/api/generate",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
            return str(data.get("response", "")).strip()

    @staticmethod
    def _validate(payload: dict[str, Any]) -> dict[str, Any]:
        allowed = {"identity", "preference", "episodic", "procedural", "working", "goal", "temporary", "ignore"}
        memory_type = str(payload.get("memory_type", "temporary")).strip().lower()
        if memory_type not in allowed:
            raise ValueError(f"invalid memory_type: {memory_type}")
        importance = float(payload.get("importance", 0.2))
        entities = payload.get("entities", [])
        if not isinstance(entities, list):
            raise ValueError("entities must be a list")
        should_store = bool(payload.get("should_store", memory_type != "ignore"))
        return {
            "memory_type": memory_type,
            "importance": max(0.0, min(1.0, importance)),
            "entities": entities,
            "should_store": should_store,
        }
