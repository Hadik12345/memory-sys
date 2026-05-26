from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import LLMProviderConfig


class LLMProvider(Protocol):
    name: str
    async def generate(self, prompt: str, **kwargs: Any) -> str: ...
    async def summarize(self, text: str, **kwargs: Any) -> str: ...
    async def extract(self, text: str, schema: dict | None = None, **kwargs: Any) -> dict: ...
    async def classify(self, text: str, labels: list[str], **kwargs: Any) -> str: ...
    async def analyze(self, text: str, **kwargs: Any) -> dict: ...
    async def health_check(self) -> bool: ...


@dataclass
class ProviderStats:
    successes: int = 0
    failures: int = 0
    rate_limited_until: float = 0.0
    latency_samples: list[float] = field(default_factory=list)


class CloudLLMProvider:
    def __init__(self, config: LLMProviderConfig):
        self.config = config
        self.name = config.name
        self.stats = ProviderStats()
        self._cache: dict[str, str] = {}

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        key = self._cache_key(prompt, kwargs)
        if key in self._cache:
            return self._cache[key]
        if not self.config.enabled or not os.getenv(self.config.api_key_env):
            raise RuntimeError(f"{self.name} disabled or missing API key")
        if self.stats.rate_limited_until > time.time():
            raise RuntimeError(f"{self.name} temporarily rate limited")
        response = await asyncio.to_thread(self._generate_sync, prompt, kwargs)
        self._cache[key] = response
        return response

    async def summarize(self, text: str, **kwargs: Any) -> str:
        return await self.generate(f"Summarize this memory content compactly:\n{text}", **kwargs)

    async def extract(self, text: str, schema: dict | None = None, **kwargs: Any) -> dict:
        schema_text = json.dumps(schema or {"entities": [], "facts": [], "preferences": []})
        raw = await self.generate(f"Extract JSON matching this schema: {schema_text}\nText:\n{text}", **kwargs)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw}

    async def classify(self, text: str, labels: list[str], **kwargs: Any) -> str:
        raw = await self.generate(f"Classify into one label from {labels}. Return label only.\n{text}", **kwargs)
        cleaned = raw.strip().splitlines()[0].strip(" .")
        return cleaned if cleaned in labels else labels[0]

    async def analyze(self, text: str, **kwargs: Any) -> dict:
        return await self.extract(text, {"summary": "", "confidence": 0.0, "contradictions": []}, **kwargs)

    async def health_check(self) -> bool:
        return bool(os.getenv(self.config.api_key_env)) and self.stats.rate_limited_until <= time.time()

    def _generate_sync(self, prompt: str, kwargs: dict[str, Any]) -> str:
        start = time.time()
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                text = self._post(prompt, kwargs)
                self.stats.successes += 1
                self.stats.latency_samples.append(time.time() - start)
                self.stats.latency_samples = self.stats.latency_samples[-100:]
                return text
            except urllib.error.HTTPError as exc:
                last_error = exc
                self.stats.failures += 1
                if exc.code in {429, 503}:
                    self.stats.rate_limited_until = time.time() + min(60, 2 ** attempt * 5)
                time.sleep(min(2 ** attempt, 8))
            except Exception as exc:
                last_error = exc
                self.stats.failures += 1
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"{self.name} failed: {last_error}") from last_error

    def _post(self, prompt: str, kwargs: dict[str, Any]) -> str:
        api_key = os.environ[self.config.api_key_env]
        model = kwargs.get("model", self.config.default_model)
        if self.name == "gemini":
            url = self.config.endpoint.format(model=model) + f"?key={api_key}"
            payload = {"contents": [{"parts": [{"text": prompt}]}]}
            headers = {"Content-Type": "application/json"}
        else:
            url = self.config.endpoint
            payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": kwargs.get("temperature", 0.1)}
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
        request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
            data = json.loads(response.read().decode("utf-8"))
        if self.name == "gemini":
            return data["candidates"][0]["content"]["parts"][0]["text"]
        return data["choices"][0]["message"]["content"]

    def _cache_key(self, prompt: str, kwargs: dict[str, Any]) -> str:
        payload = json.dumps({"prompt": prompt, "kwargs": kwargs}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class OfflineLLMProvider:
    name = "offline"

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        return prompt[:800]

    async def summarize(self, text: str, **kwargs: Any) -> str:
        sentences = [part.strip() for part in text.replace("\n", " ").split(".") if part.strip()]
        return ". ".join(sentences[:3])[:700]

    async def extract(self, text: str, schema: dict | None = None, **kwargs: Any) -> dict:
        entities = [token.strip(".,:;()[]") for token in text.split() if token[:1].isupper()]
        return {"entities": sorted(set(entities))[:20], "facts": [], "preferences": []}

    async def classify(self, text: str, labels: list[str], **kwargs: Any) -> str:
        lowered = text.lower()
        for label in labels:
            if label.lower() in lowered:
                return label
        return labels[0]

    async def analyze(self, text: str, **kwargs: Any) -> dict:
        return {"summary": await self.summarize(text), "confidence": 0.4, "contradictions": []}

    async def health_check(self) -> bool:
        return True


class TaskRouter:
    def __init__(self, providers: list[LLMProvider]):
        self.providers = providers or [OfflineLLMProvider()]
        self.task_preferences = {
            "entity_extraction": ["gemini", "offline"],
            "summarization": ["deepseek", "gemini", "offline"],
            "conflict_analysis": ["groq", "gemini", "offline"],
            "fact_synthesis": ["gemini", "groq", "openrouter", "offline"],
            "reranking": ["groq", "openrouter", "offline"],
        }

    async def route(self, task: str, prompt: str, **kwargs: Any) -> str:
        providers = self._ordered_providers(task)
        last_error: Exception | None = None
        for provider in providers:
            try:
                if await provider.health_check():
                    return await provider.generate(prompt, **kwargs)
            except Exception as exc:
                last_error = exc
                continue
        if last_error:
            return await OfflineLLMProvider().generate(prompt, **kwargs)
        return await OfflineLLMProvider().generate(prompt, **kwargs)

    async def summarize(self, text: str) -> str:
        for provider in self._ordered_providers("summarization"):
            try:
                if await provider.health_check():
                    return await provider.summarize(text)
            except Exception:
                continue
        return await OfflineLLMProvider().summarize(text)

    async def extract(self, text: str, schema: dict | None = None) -> dict:
        for provider in self._ordered_providers("entity_extraction"):
            try:
                if await provider.health_check():
                    return await provider.extract(text, schema)
            except Exception:
                continue
        return await OfflineLLMProvider().extract(text, schema)

    def estimate_complexity(self, task: str, text: str) -> str:
        if len(text) > 8000 or task in {"conflict_analysis", "fact_synthesis"}:
            return "high"
        if len(text) > 2000:
            return "medium"
        return "low"

    def estimate_latency(self, task: str) -> float:
        complexity = {"entity_extraction": 1.5, "summarization": 3.0, "conflict_analysis": 5.0, "fact_synthesis": 6.0}
        return complexity.get(task, 2.0)

    def _ordered_providers(self, task: str) -> list[LLMProvider]:
        names = self.task_preferences.get(task, [])
        by_name = {provider.name: provider for provider in self.providers}
        ordered = [by_name[name] for name in names if name in by_name]
        ordered.extend(provider for provider in self.providers if provider not in ordered)
        return ordered

