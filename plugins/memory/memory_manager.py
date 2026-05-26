from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable

from .background import BackgroundJobRunner
from .cache import SemanticCache
from .classification import (
    classify_memory_type,
    detect_entities,
    detect_tags,
    estimate_confidence,
    estimate_importance,
    normalize_content,
)
from .config import MemoryConfig
from .consolidation import ConsolidationEngine
from .decay_engine import DecayEngine
from .diagnostics import DiagnosticsDashboard
from .embedding_engine import EmbeddingEngine, HashEmbeddingProvider, OllamaEmbeddingProvider
from .layers import EpisodicMemory, PreferenceMemory, ProceduralMemory, SemanticMemory
from .llm_provider import CloudLLMProvider, OfflineLLMProvider, TaskRouter
from .models import EntityProfile, MemoryItem, MemoryType, PreferenceProfile, SearchResult, SourceType, utc_now
from .retrieval_engine import RetrievalEngine
from .storage import SQLiteMemoryStore
from .summarizer import Summarizer
from .vector_store import create_vector_store
from .working_memory import SharedMemory, WorkingMemory


class MemoryManager:
    def __init__(
        self,
        config: MemoryConfig | None = None,
        embedding_provider: Any | None = None,
        llm_providers: list[Any] | None = None,
    ):
        self.config = config or MemoryConfig()
        self.config.ensure_dirs()
        self.store = SQLiteMemoryStore(self.config.resolved_sqlite_path(), self.config.migrations_dir)
        self.store.initialize()

        provider = embedding_provider or OllamaEmbeddingProvider(self.config.embedding)
        if self.config.extra.get("offline_embedding_fallback") == "hash":
            provider = HashEmbeddingProvider(self.config.embedding.fallback_dimension)
        self.embedding_engine = EmbeddingEngine(provider, self.store, self.config.embedding)

        prefer_faiss = bool(self.config.extra.get("prefer_faiss", False))
        self.vector_store = create_vector_store(self.config.resolved_vector_path(), self.config.embedding.fallback_dimension, prefer_faiss=prefer_faiss)
        self.semantic_cache = SemanticCache(
            self.embedding_engine,
            self.vector_store,
            threshold=self.config.retrieval.semantic_cache_threshold,
        )

        providers = llm_providers or [CloudLLMProvider(provider_config) for provider_config in self.config.llm_providers]
        providers.append(OfflineLLMProvider())
        self.task_router = TaskRouter(providers)
        self.summarizer = Summarizer(self.task_router, self.semantic_cache)
        self.retrieval_engine = RetrievalEngine(self.store, self.vector_store, self.embedding_engine, self.config.retrieval)
        self.decay_engine = DecayEngine(self.store, self.config.retention)
        self.consolidation_engine = ConsolidationEngine(self.store, self.summarizer)
        self.diagnostics = DiagnosticsDashboard(self)

        self.working_memory = WorkingMemory()
        self.shared_memory = SharedMemory()
        self.episodic_memory = EpisodicMemory(self.store)
        self.semantic_memory = SemanticMemory(self.store)
        self.procedural_memory = ProceduralMemory(self.store)
        self.preference_memory = PreferenceMemory(self.store)

        self.background = BackgroundJobRunner()
        self.tools: dict[str, Callable[..., Any]] = {}
        self.handlers: dict[str, list[Callable[..., Any]]] = {}
        self._started = False
        self._register_builtin_tools()

    async def startup(self) -> None:
        if self._started:
            return
        try:
            await self.embedding_engine.warmup()
        except Exception:
            self.embedding_engine.provider = HashEmbeddingProvider(self.config.embedding.fallback_dimension)
        await self.embedding_engine.start(self.config.background.embedding_workers)
        if self.config.background.enable_workers:
            await self.background.start_periodic(self.config.background.consolidation_interval_seconds, self.consolidate_memory)
            await self.background.start_periodic(self.config.background.decay_interval_seconds, self.decay_memory)
            await self.background.start_periodic(self.config.background.cache_cleanup_interval_seconds, self.semantic_cache.cleanup)
            await self.background.start_periodic(self.config.background.backup_interval_seconds, self.backup)
        self._started = True

    async def shutdown(self) -> None:
        await self.background.stop()
        await self.embedding_engine.stop()
        self.vector_store.save()
        self.store.close()
        self._started = False

    async def write_memory(
        self,
        content: str,
        memory_type: MemoryType | str | None = None,
        *,
        source: str = "",
        source_type: str = SourceType.MESSAGE,
        user_id: str = "default",
        session_id: str | None = None,
        thread_id: str | None = None,
        tags: list[str] | None = None,
        entities: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        tool_context: dict[str, Any] | None = None,
        protected: bool = False,
        pin: bool = False,
    ) -> MemoryItem:
        normalized = normalize_content(content)
        detected_tags = sorted(set([*(tags or []), *detect_tags(content)]))
        detected_entities = sorted(set([*(entities or []), *detect_entities(content)]))
        resolved_type = classify_memory_type(content, memory_type)
        confidence = estimate_confidence(content, str(source_type), explicit_confirmed=bool(metadata and metadata.get("confirmed")))
        importance = estimate_importance(content, resolved_type, detected_tags)

        duplicate = self._deduplicate(normalized, resolved_type, user_id)
        if duplicate:
            duplicate.content = self._merge_content(duplicate.content, content)
            duplicate.summary = duplicate.content[:500]
            duplicate.importance_score = min(1.0, max(duplicate.importance_score, importance) + 0.03)
            duplicate.confidence_score = min(1.0, max(duplicate.confidence_score, confidence) + 0.03)
            duplicate.tags = sorted(set(duplicate.tags + detected_tags))
            duplicate.entities = sorted(set(duplicate.entities + detected_entities))
            duplicate.version += 1
            duplicate.provenance.append({"source": source, "source_type": str(source_type), "merged_at": utc_now().isoformat()})
            item = duplicate
        else:
            item = MemoryItem(
                content=content,
                normalized_content=normalized,
                summary=content[:500],
                memory_type=resolved_type,
                source=source,
                source_type=str(source_type),
                user_id=user_id,
                session_id=session_id,
                thread_id=thread_id,
                importance_score=importance,
                confidence_score=confidence,
                entities=detected_entities,
                tags=detected_tags,
                protected=protected or pin,
                metadata=metadata or {},
                tool_context=tool_context or {},
                provenance=[{"source": source, "source_type": str(source_type), "created_at": utc_now().isoformat()}],
            )

        vector = await self.embedding_engine.enqueue_embed(item.normalized_content) if self._started else await self.embedding_engine.embed(item.normalized_content)
        item.embedding_vector_id = f"memory:{item.id}"
        self.vector_store.add(item.embedding_vector_id, vector, {"memory_id": item.id, "type": str(item.memory_type), "user_id": user_id})
        saved = self.store.upsert_memory(item)
        self.store.increment_metric("writes")
        self._update_working_state(saved)
        return saved

    def read_memory(self, memory_id: str) -> MemoryItem | None:
        item = self.store.get_memory(memory_id)
        if item:
            self.store.touch_memory(memory_id, {"read": True})
        return item

    async def search_memory(
        self,
        query: str,
        memory_types: Iterable[MemoryType] | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        thread_id: str | None = None,
        tags: Iterable[str] | None = None,
        top_k: int | None = None,
    ) -> list[SearchResult]:
        return await self.retrieval_engine.search(query, memory_types, user_id, session_id, thread_id, tags, top_k)

    async def update_memory(self, memory_id: str, **updates: Any) -> MemoryItem | None:
        item = self.store.get_memory(memory_id)
        if not item:
            return None
        for key, value in updates.items():
            if hasattr(item, key):
                setattr(item, key, value)
        item.version += 1
        item.updated_at = utc_now()
        if "content" in updates or "normalized_content" in updates:
            item.normalized_content = normalize_content(item.content)
            vector = await self.embedding_engine.embed(item.normalized_content)
            item.embedding_vector_id = item.embedding_vector_id or f"memory:{item.id}"
            self.vector_store.add(item.embedding_vector_id, vector, {"memory_id": item.id, "type": str(item.memory_type), "user_id": item.user_id})
        return self.store.upsert_memory(item)

    def delete_memory(self, memory_id: str, hard: bool = False) -> bool:
        item = self.store.get_memory(memory_id, include_deleted=True)
        if item and item.embedding_vector_id:
            self.vector_store.delete(item.embedding_vector_id)
        return self.store.hard_delete(memory_id) if hard else self.store.soft_delete(memory_id)

    async def summarize_memory(self, memory_ids: list[str] | None = None, user_id: str = "default", limit: int = 50) -> str:
        items = [self.store.get_memory(memory_id) for memory_id in memory_ids] if memory_ids else self.store.list_recent(limit=limit, user_id=user_id)
        texts = [item.summary or item.content for item in items if item]
        return await self.summarizer.compact_memories(texts)

    async def consolidate_memory(self, user_id: str = "default") -> dict[str, int]:
        return await self.consolidation_engine.consolidate(user_id=user_id)

    def decay_memory(self) -> dict[str, int]:
        return self.decay_engine.run_decay()

    def pin_memory(self, memory_id: str) -> MemoryItem | None:
        item = self.store.get_memory(memory_id)
        if not item:
            return None
        item.protected = True
        item.retention_score = 1.0
        return self.store.upsert_memory(item)

    def unpin_memory(self, memory_id: str) -> MemoryItem | None:
        item = self.store.get_memory(memory_id)
        if not item:
            return None
        item.protected = False
        return self.store.upsert_memory(item)

    def export_memory(self, path: str | Path | None = None, user_id: str | None = None) -> dict[str, Any]:
        items = self.store.query(user_id=user_id, limit=100000)
        payload = {"version": 1, "exported_at": utc_now().isoformat(), "memories": [item.to_record() for item in items]}
        if path:
            Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    async def import_memory(self, payload_or_path: dict[str, Any] | str | Path) -> int:
        payload = json.loads(Path(payload_or_path).read_text(encoding="utf-8")) if isinstance(payload_or_path, (str, Path)) else payload_or_path
        count = 0
        for record in payload.get("memories", []):
            item = MemoryItem.from_record(record)
            await self.write_memory(
                item.content,
                item.memory_type,
                source="import",
                source_type=SourceType.IMPORT,
                user_id=item.user_id,
                session_id=item.session_id,
                thread_id=item.thread_id,
                tags=item.tags,
                entities=item.entities,
                metadata=item.metadata,
                protected=item.protected,
            )
            count += 1
        return count

    def list_recent_memory(self, limit: int = 25, memory_type: MemoryType | None = None, user_id: str | None = None) -> list[MemoryItem]:
        return self.store.list_recent(limit=limit, memory_type=memory_type, user_id=user_id)

    def get_entity_profile(self, entity: str, user_id: str = "default") -> EntityProfile:
        items = [item for item in self.store.query(user_id=user_id, limit=2000) if entity in item.entities]
        facts = [item for item in items if item.memory_type == MemoryType.SEMANTIC]
        episodes = [item for item in items if item.memory_type == MemoryType.EPISODIC]
        preferences = [item for item in items if item.memory_type == MemoryType.PREFERENCE]
        last_seen = max((item.updated_at for item in items), default=None)
        confidence = sum(item.confidence_score for item in items) / len(items) if items else 0.0
        return EntityProfile(entity, facts, episodes, preferences, last_seen, confidence)

    def get_preference_profile(self, user_id: str = "default") -> PreferenceProfile:
        preferences = self.preference_memory.preferences(user_id)
        confirmed = [item for item in preferences if item.metadata.get("confirmed")]
        inferred = [item for item in preferences if not item.metadata.get("confirmed")]
        tags = sorted({tag for item in preferences for tag in item.tags})
        interests = sorted({entity for item in preferences for entity in item.entities})
        return PreferenceProfile(user_id, confirmed, inferred, tags, interests)

    def get_statistics(self) -> dict[str, Any]:
        metrics = self.store.get_metrics()
        recent = self.store.query(limit=100000)
        by_type: dict[str, int] = {}
        for item in recent:
            by_type[str(item.memory_type)] = by_type.get(str(item.memory_type), 0) + 1
        return {
            "metrics": metrics,
            "memory_count": len(recent),
            "vector_count": self.vector_store.count(),
            "storage_bytes": self.config.resolved_sqlite_path().stat().st_size if self.config.resolved_sqlite_path().exists() else 0,
            "by_type": by_type,
            "embedding": self.embedding_engine.provider.metadata(),
            "semantic_cache_entries": len(self.semantic_cache.entries),
        }

    def diagnostics_dashboard(self) -> str:
        return self.diagnostics.render_html()

    async def on_message(self, message: str, **context: Any) -> MemoryItem:
        return await self.write_memory(message, source_type=SourceType.MESSAGE, **context)

    async def on_event(self, event: dict[str, Any]) -> MemoryItem:
        content = event.get("content") or json.dumps(event, sort_keys=True)
        return await self.write_memory(content, source=event.get("source", "event"), source_type=SourceType.EVENT, metadata=event)

    def on_session_start(self, session_id: str, user_id: str = "default") -> None:
        self.working_memory.set("active_session", {"session_id": session_id, "user_id": user_id}, ttl_seconds=0)

    async def on_session_end(self, session_id: str, user_id: str = "default") -> None:
        snapshot = self.working_memory.snapshot()
        if snapshot:
            await self.write_memory(
                f"Session {session_id} working memory snapshot: {json.dumps(snapshot, sort_keys=True)}",
                MemoryType.EPISODIC,
                source="session_end",
                source_type=SourceType.SYSTEM,
                user_id=user_id,
                session_id=session_id,
                tags=["session-summary"],
            )

    def add_tool(self, name: str, fn: Callable[..., Any]) -> None:
        self.tools[name] = fn

    def register_handler(self, event_name: str, fn: Callable[..., Any]) -> None:
        self.handlers.setdefault(event_name, []).append(fn)

    def backup(self) -> Path:
        backup_path = self.store.backup(self.config.data_dir / "backups")
        self.vector_store.save()
        return backup_path

    def restore(self, backup_path: str | Path) -> None:
        if self._started:
            raise RuntimeError("Restore requires the manager to be shut down first")
        self.store.close()
        shutil.copy2(Path(backup_path), self.config.resolved_sqlite_path())
        self.store = SQLiteMemoryStore(self.config.resolved_sqlite_path(), self.config.migrations_dir)
        self.store.initialize()

    def _deduplicate(self, normalized: str, memory_type: MemoryType, user_id: str) -> MemoryItem | None:
        duplicates = self.store.find_duplicates(normalized, memory_type, user_id)
        return duplicates[0] if duplicates else None

    def _merge_content(self, existing: str, new: str) -> str:
        if new in existing:
            return existing
        if existing in new:
            return new
        return f"{existing}\n{new}"

    def _update_working_state(self, item: MemoryItem) -> None:
        self.working_memory.set("recent_memory", item.id, ttl_seconds=1800)
        if item.entities:
            self.working_memory.set("active_entities", item.entities, ttl_seconds=1800)
        if item.tags:
            self.working_memory.set("active_tags", item.tags, ttl_seconds=1800)

    def _register_builtin_tools(self) -> None:
        for name in [
            "write_memory",
            "read_memory",
            "search_memory",
            "update_memory",
            "delete_memory",
            "summarize_memory",
            "consolidate_memory",
            "decay_memory",
            "pin_memory",
            "unpin_memory",
            "export_memory",
            "import_memory",
            "list_recent_memory",
            "get_entity_profile",
            "get_preference_profile",
            "get_statistics",
        ]:
            self.add_tool(name, getattr(self, name))
