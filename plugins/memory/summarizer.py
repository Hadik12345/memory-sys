from __future__ import annotations

from .cache import SemanticCache
from .llm_provider import TaskRouter


class Summarizer:
    def __init__(self, task_router: TaskRouter, semantic_cache: SemanticCache | None = None):
        self.task_router = task_router
        self.semantic_cache = semantic_cache

    async def summarize(self, text: str, max_chars: int = 700) -> str:
        cache_key = f"summarize:{max_chars}:{text}"
        if self.semantic_cache:
            cached = await self.semantic_cache.get(cache_key)
            if cached:
                return cached[:max_chars]
        summary = await self.task_router.summarize(text)
        if self.semantic_cache:
            await self.semantic_cache.put(cache_key, summary, provider="task-router", model="auto")
        return summary[:max_chars]

    async def compact_memories(self, texts: list[str], max_chars: int = 1200) -> str:
        joined = "\n".join(f"- {text}" for text in texts)
        summary = await self.summarize(joined, max_chars=max_chars)
        return summary
