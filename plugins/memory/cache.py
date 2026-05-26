from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from .embedding_engine import EmbeddingEngine
from .vector_store import VectorStore


@dataclass
class CacheEntry:
    prompt: str
    response: str
    vector_id: str
    provider: str = ""
    model: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: datetime | None = None
    access_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class SemanticCache:
    def __init__(self, embedding_engine: EmbeddingEngine, vector_store: VectorStore, threshold: float = 0.92, default_ttl_seconds: int = 86400):
        self.embedding_engine = embedding_engine
        self.vector_store = vector_store
        self.threshold = threshold
        self.default_ttl_seconds = default_ttl_seconds
        self.entries: dict[str, CacheEntry] = {}
        self.lru: list[str] = []
        self.max_entries = 2048

    async def get(self, prompt: str) -> str | None:
        self.cleanup()
        vector = await self.embedding_engine.embed(prompt)
        results = self.vector_store.search(vector, top_k=1, filter_ids=self.entries.keys())
        if not results:
            return None
        vector_id, score = results[0]
        if score < self.threshold:
            return None
        entry = self.entries.get(vector_id)
        if not entry:
            return None
        entry.access_count += 1
        self._touch(vector_id)
        return entry.response

    async def put(self, prompt: str, response: str, provider: str = "", model: str = "", ttl_seconds: int | None = None, metadata: dict | None = None) -> str:
        vector = await self.embedding_engine.embed(prompt)
        vector_id = f"cache:{uuid4()}"
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        expires = datetime.now(timezone.utc) + timedelta(seconds=ttl) if ttl > 0 else None
        self.entries[vector_id] = CacheEntry(prompt, response, vector_id, provider, model, expires_at=expires, metadata=metadata or {})
        self.vector_store.add(vector_id, vector, {"kind": "semantic_cache"})
        self._touch(vector_id)
        self._enforce_lru()
        return vector_id

    def invalidate(self, vector_id: str | None = None) -> int:
        if vector_id:
            existed = vector_id in self.entries
            self.entries.pop(vector_id, None)
            self.vector_store.delete(vector_id)
            return int(existed)
        count = len(self.entries)
        for key in list(self.entries):
            self.vector_store.delete(key)
        self.entries.clear()
        self.lru.clear()
        return count

    def cleanup(self) -> int:
        now = datetime.now(timezone.utc)
        expired = [key for key, entry in self.entries.items() if entry.expires_at and entry.expires_at <= now]
        for key in expired:
            self.entries.pop(key, None)
            self.vector_store.delete(key)
        return len(expired)

    def _touch(self, vector_id: str) -> None:
        if vector_id in self.lru:
            self.lru.remove(vector_id)
        self.lru.append(vector_id)

    def _enforce_lru(self) -> None:
        while len(self.entries) > self.max_entries and self.lru:
            oldest = self.lru.pop(0)
            self.entries.pop(oldest, None)
            self.vector_store.delete(oldest)

