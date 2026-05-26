from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone

from .models import MemoryItem, MemoryType, SourceType
from .storage import SQLiteMemoryStore
from .summarizer import Summarizer


class ConsolidationEngine:
    def __init__(self, store: SQLiteMemoryStore, summarizer: Summarizer):
        self.store = store
        self.summarizer = summarizer

    async def consolidate(self, user_id: str = "default", limit: int = 500) -> dict[str, int]:
        merged = self.merge_duplicates(user_id=user_id, limit=limit)
        promoted = await self.promote_repeated_patterns(user_id=user_id, limit=limit)
        compressed = await self.compress_old_episodes(user_id=user_id, limit=limit)
        self.store.increment_metric("consolidation_runs")
        return {"merged": merged, "promoted": promoted, "compressed": compressed}

    def merge_duplicates(self, user_id: str = "default", limit: int = 500) -> int:
        items = self.store.query(user_id=user_id, limit=limit)
        groups: dict[tuple[str, str], list[MemoryItem]] = defaultdict(list)
        for item in items:
            groups[(str(item.memory_type), item.normalized_content)].append(item)
        merged = 0
        for _, duplicates in groups.items():
            if len(duplicates) < 2:
                continue
            duplicates.sort(key=lambda item: (item.confidence_score, item.importance_score, item.created_at), reverse=True)
            canonical = duplicates[0]
            canonical.canonical = True
            canonical.confidence_score = min(1.0, canonical.confidence_score + 0.05 * (len(duplicates) - 1))
            canonical.importance_score = min(1.0, canonical.importance_score + 0.03 * (len(duplicates) - 1))
            canonical.provenance.extend({"merged_from": item.id, "at": datetime.now(timezone.utc).isoformat()} for item in duplicates[1:])
            self.store.upsert_memory(canonical)
            for duplicate in duplicates[1:]:
                duplicate.supersedes_id = canonical.id
                duplicate.archived = True
                self.store.upsert_memory(duplicate)
                merged += 1
        return merged

    async def promote_repeated_patterns(self, user_id: str = "default", limit: int = 500) -> int:
        episodes = self.store.query([MemoryType.EPISODIC, MemoryType.PREFERENCE], user_id=user_id, limit=limit)
        by_tag: dict[str, list[MemoryItem]] = defaultdict(list)
        for item in episodes:
            for tag in item.tags:
                by_tag[tag].append(item)
        promoted = 0
        for tag, items in by_tag.items():
            if len(items) < 3:
                continue
            if self.store.find_duplicates(f"user repeatedly expresses or does: {tag}", MemoryType.SEMANTIC, user_id):
                continue
            summary = await self.summarizer.compact_memories([item.summary for item in items[:8]], max_chars=500)
            semantic = MemoryItem(
                memory_type=MemoryType.SEMANTIC,
                content=f"Repeated pattern: {tag}. {summary}",
                summary=summary,
                user_id=user_id,
                source="consolidation",
                source_type=SourceType.CONSOLIDATION,
                tags=[tag, "consolidated"],
                entities=sorted({entity for item in items for entity in item.entities}),
                importance_score=min(1.0, sum(item.importance_score for item in items) / len(items) + 0.1),
                confidence_score=min(1.0, 0.55 + 0.08 * len(items)),
                canonical=True,
                provenance=[{"source_memory_id": item.id} for item in items],
            )
            self.store.upsert_memory(semantic)
            promoted += 1
        return promoted

    async def compress_old_episodes(self, user_id: str = "default", limit: int = 500) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(days=14)
        episodes = [
            item for item in self.store.query([MemoryType.EPISODIC], user_id=user_id, limit=limit)
            if item.created_at < cutoff and not item.protected and not item.archived
        ]
        by_thread: dict[str, list[MemoryItem]] = defaultdict(list)
        for item in episodes:
            by_thread[item.thread_id or item.session_id or "global"].append(item)
        compressed = 0
        for thread, items in by_thread.items():
            if len(items) < 4:
                continue
            summary = await self.summarizer.compact_memories([item.summary for item in items], max_chars=900)
            archive = MemoryItem(
                memory_type=MemoryType.EPISODIC,
                content=f"Compressed episode summary for {thread}: {summary}",
                summary=summary,
                user_id=user_id,
                thread_id=thread,
                source="consolidation",
                source_type=SourceType.CONSOLIDATION,
                tags=["compressed", "episode-summary"],
                importance_score=max(item.importance_score for item in items),
                confidence_score=sum(item.confidence_score for item in items) / len(items),
                provenance=[{"compressed_memory_id": item.id} for item in items],
            )
            self.store.upsert_memory(archive)
            for item in items:
                item.archived = True
                item.parent_id = archive.id
                self.store.upsert_memory(item)
                compressed += 1
        return compressed

