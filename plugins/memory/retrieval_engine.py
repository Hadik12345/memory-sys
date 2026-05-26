from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Iterable

from .config import RetrievalConfig
from .embedding_engine import EmbeddingEngine
from .models import MemoryItem, MemoryType, SearchResult
from .storage import SQLiteMemoryStore
from .vector_store import VectorStore


class RetrievalEngine:
    def __init__(self, store: SQLiteMemoryStore, vector_store: VectorStore, embedding_engine: EmbeddingEngine, config: RetrievalConfig):
        self.store = store
        self.vector_store = vector_store
        self.embedding_engine = embedding_engine
        self.config = config

    async def search(
        self,
        query: str,
        memory_types: Iterable[MemoryType] | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        thread_id: str | None = None,
        tags: Iterable[str] | None = None,
        top_k: int | None = None,
    ) -> list[SearchResult]:
        top_k = top_k or self.config.top_k
        query_vector = await self.embedding_engine.embed(query)
        pool = self.store.query(memory_types, user_id=user_id, session_id=session_id, thread_id=thread_id, tags=tags, limit=2000)
        vector_ids = [item.embedding_vector_id for item in pool if item.embedding_vector_id]
        vector_scores = dict(self.vector_store.search(query_vector, top_k=max(top_k * 8, 50), filter_ids=vector_ids))
        candidates = [item for item in pool if item.embedding_vector_id in vector_scores]
        if not candidates:
            candidates = self._lexical_candidates(query, pool, top_k * 4)
        results = [self._score(item, vector_scores.get(item.embedding_vector_id or "", 0.0), query, session_id, thread_id) for item in candidates]
        results.sort(key=lambda result: result.final_score, reverse=True)
        deduped = self._dedupe(results)[:top_k]
        for result in deduped:
            self.store.touch_memory(result.item.id, {"query": query[:200], "score": result.final_score})
        self.store.increment_metric("reads")
        return deduped

    def compact_context(self, results: list[SearchResult], max_chars: int = 3000) -> str:
        parts: list[str] = []
        total = 0
        for result in results:
            item = result.item
            label = f"[{item.memory_type}:{result.final_score:.2f}]"
            text = f"{label} {item.summary or item.content}"
            if total + len(text) > max_chars:
                break
            parts.append(text)
            total += len(text)
        return "\n".join(parts)

    def _score(self, item: MemoryItem, similarity: float, query: str, session_id: str | None, thread_id: str | None) -> SearchResult:
        now = datetime.now(timezone.utc)
        age_hours = max((now - item.updated_at).total_seconds() / 3600, 0.0)
        recency = math.exp(-age_hours / (24 * 30))
        frequency = min(1.0, math.log1p(item.access_count) / math.log(20))
        contextual = 0.0
        if session_id and item.session_id == session_id:
            contextual += 0.5
        if thread_id and item.thread_id == thread_id:
            contextual += 0.5
        query_terms = set(query.lower().split())
        tag_match = len(query_terms.intersection({tag.lower() for tag in item.tags}))
        entity_match = len(query_terms.intersection({entity.lower() for entity in item.entities}))
        contextual = min(1.0, contextual + 0.1 * tag_match + 0.1 * entity_match)
        final = (
            self.config.similarity_weight * max(similarity, 0.0)
            + self.config.recency_weight * recency
            + self.config.importance_weight * item.importance_score
            + self.config.frequency_weight * frequency
            + self.config.confidence_weight * item.confidence_score
            + self.config.contextual_weight * contextual
        )
        return SearchResult(item, final, similarity, recency, item.importance_score, frequency, item.confidence_score, contextual)

    def _lexical_candidates(self, query: str, pool: list[MemoryItem], limit: int) -> list[MemoryItem]:
        terms = set(query.lower().split())
        scored = []
        for item in pool:
            haystack = set((item.normalized_content + " " + " ".join(item.tags) + " " + " ".join(item.entities)).split())
            overlap = len(terms.intersection(haystack))
            if overlap:
                scored.append((overlap, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:limit]]

    def _dedupe(self, results: list[SearchResult]) -> list[SearchResult]:
        seen: set[str] = set()
        output: list[SearchResult] = []
        for result in results:
            key = result.item.normalized_content[:300]
            if key in seen:
                continue
            seen.add(key)
            output.append(result)
        return output

