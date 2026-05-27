from __future__ import annotations

import json
import logging
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """You are a highly precise local memory classifier. Your task is to classify user messages into memory candidates and return ONLY a valid raw JSON object.
Do NOT enclose your output in markdown code blocks (such as ```json ... ```), do NOT write any preambles or explanations, and do NOT include any backticks. Output only the raw JSON.

Memory Type Categories:
- "identity": Core details about the user's permanent self (e.g., name, age, location, occupation, school, family, career).
- "preference": The user's likes, dislikes, favorite items, and stylistic or behavioral preferences.
- "episodic": Specific past events, experiences, actions, or milestones tied to a particular time or occurrence.
- "procedural": Explicit workflows, processes, steps, or procedures for accomplishing tasks.
- "goal": User's goals, plans, tasks, deadlines, or upcoming checklist items.
- "temporary": Highly ephemeral session details or immediate context of the current conversation turn.
- "ignore": Trivial chitchat, greetings, low-value comments, or invalid fragments.

Few-Shot Examples:

Example 1:
Input Message: "My name is John and I live in Seattle where I work as a software engineer."
Output JSON:
{{
  "memory_type": "identity",
  "importance": 0.8,
  "entities": ["John", "Seattle"],
  "should_store": true
}}

Example 2:
Input Message: "I always prefer short, concise bullet-point answers and absolutely hate long-winded explanations."
Output JSON:
{{
  "memory_type": "preference",
  "importance": 0.75,
  "entities": [],
  "should_store": true
}}

Example 3:
Input Message: "Yesterday I completed the first draft of my project Atlas after working on it for three hours."
Output JSON:
{{
  "memory_type": "episodic",
  "importance": 0.6,
  "entities": ["project Atlas"],
  "should_store": true
}}

Current Task:
Input Message: "{message}"
Output JSON:"""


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

        # Load prompt template from config/gliner_config.json if available
        from pathlib import Path
        config_path = Path(__file__).resolve().parents[2] / "config" / "gliner_config.json"
        if not config_path.exists():
            config_path = Path("config/gliner_config.json")
            
        self.prompt_template = PROMPT_TEMPLATE
        if config_path.exists():
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    config_data = json.load(f)
                self.prompt_template = config_data.get("qwen_prompt_template", self.prompt_template)
                logger.info("Loaded Qwen fallback prompt template from %s", config_path)
            except Exception as e:
                logger.warning("Failed to load prompt template from gliner_config.json: %s", e)

    def classify(self, message: str) -> dict[str, Any]:
        prompt = self.prompt_template.format(message=message.replace('"', '\\"'))
        for attempt in range(2):
            try:
                raw = self._generate(prompt)
                # Clean up potential markdown wrappers
                cleaned = raw.strip()
                if cleaned.startswith("```json"):
                    cleaned = cleaned[7:]
                elif cleaned.startswith("```"):
                    cleaned = cleaned[3:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]
                cleaned = cleaned.strip()
                
                parsed = json.loads(cleaned)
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
