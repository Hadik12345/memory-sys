from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable

from .agent_router import AgentRouter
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
from .memory_pipeline import MemoryPipeline
from .memory_router import MemoryRouter
from .models import (
    EntityProfile,
    HotPathResult,
    MemoryItem,
    MemoryType,
    PreferenceProfile,
    SearchResult,
    SessionRecord,
    SourceType,
    TurnRecord,
    utc_now,
)
from .prompt_budget import PromptBudgetController
from .retrieval_engine import RetrievalEngine
from .session_compression import SessionCompressionEngine
from .schemas import MemoryCandidate, PipelineMetricsSnapshot
from .storage import SQLiteMemoryStore
from .summarizer import Summarizer
from .vector_store import create_vector_store
from .working_memory import SharedMemory, WorkingMemory
from .summary_guard import SummaryGuard
from .preference_normalizer import normalize_preference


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

        # ---- Embedding engine (Ollama + hash fallback) -------------------
        provider = embedding_provider or OllamaEmbeddingProvider(self.config.embedding)
        if self.config.extra.get("offline_embedding_fallback") == "hash":
            provider = HashEmbeddingProvider(self.config.embedding.fallback_dimension)
        self.embedding_engine = EmbeddingEngine(provider, self.store, self.config.embedding)

        # ---- Vector store -----------------------------------------------
        prefer_faiss = bool(self.config.extra.get("prefer_faiss", False))
        self.vector_store = create_vector_store(
            self.config.resolved_vector_path(),
            self.config.embedding.fallback_dimension,
            prefer_faiss=prefer_faiss,
        )

        # ---- Semantic cache (for LLM response caching) ------------------
        self.semantic_cache = SemanticCache(
            self.embedding_engine,
            self.vector_store,
            threshold=self.config.retrieval.semantic_cache_threshold,
        )

        # ---- LLM task router --------------------------------------------
        providers = llm_providers or [CloudLLMProvider(pc) for pc in self.config.llm_providers]
        providers.append(OfflineLLMProvider())
        self.task_router = TaskRouter(providers)
        self.summarizer = Summarizer(self.task_router, self.semantic_cache)

        # ---- Core engines -----------------------------------------------
        self.retrieval_engine = RetrievalEngine(
            self.store, self.vector_store, self.embedding_engine, self.config.retrieval
        )
        self.decay_engine = DecayEngine(self.store, self.config.retention)
        self.consolidation_engine = ConsolidationEngine(self.store, self.summarizer)
        self.diagnostics = DiagnosticsDashboard(self)
        self.memory_pipeline = MemoryPipeline(store=self.store)
        self.summary_guard = SummaryGuard(self.store, self.vector_store, self.embedding_engine)

        # ---- Memory layers (read-only views into the store) -------------
        self.working_memory = WorkingMemory(max_turns=6)
        self.shared_memory = SharedMemory(
            default_ttl_seconds=self.config.agents.blackboard_ttl_seconds
        )
        self.episodic_memory = EpisodicMemory(self.store)
        self.semantic_memory = SemanticMemory(self.store)
        self.procedural_memory = ProceduralMemory(self.store)
        self.preference_memory = PreferenceMemory(self.store)

        # ---- Background job system --------------------------------------
        self.background = BackgroundJobRunner(
            conn=self.store._connection,
            max_workers=self.config.agents.max_workers,
        )

        # ---- Prompt budget controller -----------------------------------
        self.budget_controller = PromptBudgetController(self.config.prompt_budget)

        # ---- Session compression engine (background-only) ---------------
        self.session_compression = SessionCompressionEngine(
            store=self.store,
            working_memory=self.working_memory,
            config=self.config.compression,
            task_router=self.task_router,
        )

        # ---- Hot path router (5-step strict) ----------------------------
        self.memory_router = MemoryRouter(
            store=self.store,
            vector_store=self.vector_store,
            embedding_engine=self.embedding_engine,
            working_memory=self.working_memory,
            retrieval_engine=self.retrieval_engine,
            budget_controller=self.budget_controller,
            compression_engine=self.session_compression,
            background=self.background,
            config=self.config,
        )

        # ---- Agent router (multi-agent control) -------------------------
        self.agent_router = AgentRouter(
            store=self.store,
            shared_memory=self.shared_memory,
            background=self.background,
            config=self.config.agents,
            task_router=self.task_router,
        )

        self.tools: dict[str, Callable[..., Any]] = {}
        self.handlers: dict[str, list[Callable[..., Any]]] = {}
        self._started = False
        self._register_builtin_tools()
        self._register_background_handlers()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def startup(self) -> None:
        if self._started:
            return
        try:
            await self.embedding_engine.warmup()
        except Exception:
            self.embedding_engine.provider = HashEmbeddingProvider(self.config.embedding.fallback_dimension)
        await self.embedding_engine.start(self.config.background.embedding_workers)
        if self.config.background.enable_workers:
            await self.background.startup(workers=self.config.agents.max_workers)
            await self.background.start_periodic(
                self.config.background.consolidation_interval_seconds,
                self.consolidate_memory,
            )
            await self.background.start_periodic(
                self.config.background.decay_interval_seconds,
                self.decay_memory,
            )
            await self.background.start_periodic(
                self.config.background.cache_cleanup_interval_seconds,
                self.semantic_cache.cleanup,
            )
            await self.background.start_periodic(
                self.config.background.backup_interval_seconds,
                self.backup,
            )
        self._started = True

    async def shutdown(self) -> None:
        await self.background.stop()
        await self.embedding_engine.stop()
        self.vector_store.save()
        self.store.close()
        self._started = False

    def health_check(self) -> None:
        """Task 4 health check: fails loudly if workers are disabled or not running."""
        if not self.config.background.enable_workers:
            raise RuntimeError("Health Check Failed: Background workers are disabled in configuration!")
        if not self.background.running:
            raise RuntimeError("Health Check Failed: Background job runner is not running!")
        try:
            self.store._connection.execute("SELECT 1").fetchone()
        except Exception as exc:
            raise RuntimeError(f"Health Check Failed: SQLite database is inaccessible: {exc}")

    async def wait_until_idle(self, timeout: float = 10.0) -> None:
        """Expose background wait_until_idle helper for tests and diagnostics."""
        await self.background.wait_until_idle(timeout)

    # ------------------------------------------------------------------
    # Primary hot-path API
    # ------------------------------------------------------------------

    async def process_user_message(
        self,
        text: str,
        session_id: str,
        user_id: str = "default",
    ) -> HotPathResult:
        """The primary entry point for real-time user messages.

        Runs the strict 5-step hot path and returns compact context
        for the main LLM. All memory writes and compression happen
        asynchronously in the background.
        """
        return await self.memory_router.process_message(
            text=text,
            session_id=session_id,
            user_id=user_id,
            speaker="user",
        )

    def cache_llm_response(self, text: str, response: str) -> None:
        """Call this after the main LLM responds to cache the result."""
        text_hash = self.memory_router.hash_text(text)
        self.memory_router.cache_response(text_hash, response)

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    def on_session_start(self, session_id: str, user_id: str = "default") -> SessionRecord:
        session = self.store.get_or_create_session(session_id, user_id)
        self.working_memory.set("active_session", {"session_id": session_id, "user_id": user_id}, ttl_seconds=0)
        # Warm up working memory from persisted session state
        if session.rolling_summary:
            self.working_memory.set_session_summary(
                session_id, session.rolling_summary, session.bullet_context
            )
        return session

    async def on_session_end(self, session_id: str, user_id: str = "default") -> None:
        # Enqueue final compression before ending
        self.background.enqueue("session_compress", {
            "session_id": session_id,
            "user_id": user_id,
            "reason": "session_end",
        }, priority=1)
        # Also write working memory snapshot as episodic memory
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

    def get_session(self, session_id: str) -> SessionRecord | None:
        return self.store.get_session(session_id)

    # ------------------------------------------------------------------
    # Memory CRUD (existing interface, preserved)
    # ------------------------------------------------------------------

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
        metadata = dict(metadata or {})
        
        # Task 5: Explicit low-value ignore layer before storage
        if self._is_low_value(content) and not (protected or pin):
            memory_type = MemoryType.IGNORE
            candidate = MemoryCandidate(
                content=content,
                memory_type="ignore",
                importance=0.01 if content.strip() else 0.0,
                confidence=0.95,
                should_store=False,
                source="local",
            )
            return self._transient_ignored_memory(
                content,
                candidate,
                source=source,
                source_type=str(source_type),
                user_id=user_id,
                session_id=session_id,
                thread_id=thread_id,
                metadata=metadata,
            )
            
        # Task 5: Only user-authored content or explicitly approved tool/system facts should be eligible for long-term memory
        is_assistant = (source == "assistant" or str(source_type).lower() == "assistant" or "assistant-reply" in (tags or []))
        if is_assistant and not (protected or pin or metadata.get("durable_fact")):
            memory_type = MemoryType.IGNORE
            candidate = MemoryCandidate(
                content=content,
                memory_type="ignore",
                importance=0.0,
                confidence=0.95,
                should_store=False,
                source="local",
            )
            return self._transient_ignored_memory(
                content,
                candidate,
                source=source,
                source_type=str(source_type),
                user_id=user_id,
                session_id=session_id,
                thread_id=thread_id,
                metadata=metadata,
            )

        pipeline_candidate = None
        if metadata and "memory_pipeline" in metadata:
            pipeline_data = metadata["memory_pipeline"]
            if isinstance(pipeline_data, dict):
                pipeline_candidate = MemoryCandidate(
                    content=content,
                    memory_type=pipeline_data.get("memory_type", "episodic"),
                    importance=pipeline_data.get("importance", 0.5),
                    confidence=pipeline_data.get("confidence", 0.8),
                    keywords=pipeline_data.get("keywords", []),
                    entities=pipeline_data.get("entities", []),
                    should_store=pipeline_data.get("should_store", True),
                    source=pipeline_data.get("source", "local"),
                    embedding=pipeline_data.get("embedding"),
                    duplicate_of=pipeline_data.get("duplicate_of"),
                    identity_key=pipeline_data.get("identity_key"),
                    structured_data=pipeline_data.get("structured_data", {}),
                )

        if self._should_use_pipeline(memory_type, source_type, metadata) and not (tags or entities or protected or pin):
            candidates = self.memory_pipeline.process(content, user_id=user_id)
            if not isinstance(candidates, list):
                candidates = [candidates]
                
            self.store.increment_metric("memory_pipeline_messages")
            
            last_item = None
            for cand in candidates:
                if cand.source == "qwen":
                    self.store.increment_metric("memory_pipeline_qwen_calls")
                    
                if cand.memory_type == "ignore" or not cand.should_store:
                    self.store.increment_metric("memory_pipeline_ignored")
                    last_item = self._transient_ignored_memory(
                        content,
                        cand,
                        source=source,
                        source_type=str(source_type),
                        user_id=user_id,
                        session_id=session_id,
                        thread_id=thread_id,
                        metadata=metadata,
                    )
                    continue
                
                # Recursively call write_memory with bypass_memory_pipeline=True
                meta = dict(metadata or {})
                meta["bypass_memory_pipeline"] = True
                meta["memory_pipeline"] = self._candidate_metadata(cand)
                
                item = await self.write_memory(
                    content=cand.content,
                    memory_type=cand.memory_type,
                    source=source,
                    source_type=source_type,
                    user_id=user_id,
                    session_id=session_id,
                    thread_id=thread_id,
                    tags=cand.keywords,
                    entities=cand.entities,
                    metadata=meta,
                    protected=protected,
                    pin=pin,
                )
                last_item = item
                
            if last_item is not None:
                return last_item

        # Summary Guard Check
        is_summary = False
        if tags and ("session-summary" in tags or "session_summary" in tags):
            is_summary = True
        if not is_summary and pipeline_candidate and pipeline_candidate.keywords:
            if "session-summary" in pipeline_candidate.keywords or "session_summary" in pipeline_candidate.keywords:
                is_summary = True
        
        if is_summary:
            if not await self.summary_guard.should_store(content, user_id):
                candidate = MemoryCandidate(
                    content=content,
                    memory_type="ignore",
                    importance=0.0,
                    confidence=0.95,
                    should_store=False,
                    source="local",
                )
                return self._transient_ignored_memory(
                    content,
                    candidate,
                    source=source,
                    source_type=str(source_type),
                    user_id=user_id,
                    session_id=session_id,
                    thread_id=thread_id,
                    metadata=metadata,
                )

        normalized = normalize_content(content)
        detected_tags = sorted(set([*(tags or []), *detect_tags(content), *(pipeline_candidate.keywords if pipeline_candidate else [])]))
        detected_entities = sorted(set([*(entities or []), *self._candidate_entity_values(pipeline_candidate), *detect_entities(content)]))
        resolved_type = classify_memory_type(content, memory_type)
        
        # Preference Normalization
        pref_key = None
        if resolved_type == MemoryType.PREFERENCE:
            pref_key_tuple = normalize_preference(content)
            if pref_key_tuple and pref_key_tuple[0] is not None:
                pref_key = pref_key_tuple[0]
                existing_pref = self.store.find_by_identity_key(pref_key, user_id)
                if existing_pref:
                    existing_pref.metadata = dict(existing_pref.metadata or {})
                    existing_pref.metadata["reinforcement"] = existing_pref.metadata.get("reinforcement", 1) + 1
                    existing_pref.metadata["last_seen"] = utc_now().isoformat()
                    existing_pref.access_count += 1
                    existing_pref.last_accessed = utc_now()
                    existing_pref.version += 1
                    existing_pref.provenance.append(
                        {"source": source, "source_type": str(source_type), "merged_at": utc_now().isoformat()}
                    )
                    saved = self.store.upsert_memory(existing_pref)
                    self.store.increment_metric("preference_reinforcements")
                    self._update_working_state(saved)
                    return saved

        confidence = (
            pipeline_candidate.confidence
            if pipeline_candidate
            else estimate_confidence(
                content, str(source_type), explicit_confirmed=bool(metadata and metadata.get("confirmed"))
            )
        )
        importance = (
            pipeline_candidate.importance
            if pipeline_candidate
            else estimate_importance(content, resolved_type, detected_tags)
        )

        final_identity_key = pipeline_candidate.identity_key if pipeline_candidate else None
        if resolved_type == MemoryType.PREFERENCE and pref_key:
            final_identity_key = pref_key

        duplicate = (
            self.store.get_memory(pipeline_candidate.duplicate_of)
            if pipeline_candidate and pipeline_candidate.duplicate_of
            else self._deduplicate(normalized, resolved_type, user_id)
        )
        if duplicate:
            if pipeline_candidate and pipeline_candidate.identity_key:
                duplicate.identity_key = pipeline_candidate.identity_key
                duplicate.structured_data = pipeline_candidate.structured_data
            if final_identity_key:
                duplicate.identity_key = final_identity_key
            
            duplicate.content = self._merge_content(duplicate.content, content)
            duplicate.summary = duplicate.content[:500]
            duplicate.importance_score = min(1.0, max(duplicate.importance_score, importance) + 0.05)
            duplicate.confidence_score = min(1.0, max(duplicate.confidence_score, confidence) + 0.03)
            duplicate.tags = sorted(set(duplicate.tags + detected_tags))
            duplicate.entities = sorted(set(duplicate.entities + detected_entities))
            duplicate.access_count += 1
            duplicate.last_accessed = utc_now()
            duplicate.version += 1
            duplicate.provenance.append(
                {"source": source, "source_type": str(source_type), "merged_at": utc_now().isoformat()}
            )
            duplicate.metadata = {**duplicate.metadata, **metadata}
            item = duplicate
            self.store.increment_metric("duplicates_prevented")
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
                metadata=metadata,
                tool_context=tool_context or {},
                provenance=[{"source": source, "source_type": str(source_type), "created_at": utc_now().isoformat()}],
                identity_key=final_identity_key,
                structured_data=pipeline_candidate.structured_data if pipeline_candidate else {},
            )

        vector = (
            await self.embedding_engine.enqueue_embed(item.normalized_content)
            if self._started
            else await self.embedding_engine.embed(item.normalized_content)
        )
        item.embedding_vector_id = f"memory:{item.id}"
        self.vector_store.add(
            item.embedding_vector_id, vector,
            {"memory_id": item.id, "type": str(item.memory_type), "user_id": user_id}
        )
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
        return await self.retrieval_engine.search(
            query, memory_types, user_id, session_id, thread_id, tags, top_k
        )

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
            self.vector_store.add(
                item.embedding_vector_id, vector,
                {"memory_id": item.id, "type": str(item.memory_type), "user_id": item.user_id}
            )
        return self.store.upsert_memory(item)

    def delete_memory(self, memory_id: str, hard: bool = False) -> bool:
        item = self.store.get_memory(memory_id, include_deleted=True)
        if item and item.embedding_vector_id:
            self.vector_store.delete(item.embedding_vector_id)
        return self.store.hard_delete(memory_id) if hard else self.store.soft_delete(memory_id)

    async def summarize_memory(
        self, memory_ids: list[str] | None = None, user_id: str = "default", limit: int = 50
    ) -> str:
        items = (
            [self.store.get_memory(mid) for mid in memory_ids]
            if memory_ids
            else self.store.list_recent(limit=limit, user_id=user_id)
        )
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
        payload = {
            "version": 1,
            "exported_at": utc_now().isoformat(),
            "memories": [item.to_record() for item in items],
        }
        if path:
            Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    async def import_memory(self, payload_or_path: dict[str, Any] | str | Path) -> int:
        payload = (
            json.loads(Path(payload_or_path).read_text(encoding="utf-8"))
            if isinstance(payload_or_path, (str, Path))
            else payload_or_path
        )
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

    def list_recent_memory(
        self, limit: int = 25, memory_type: MemoryType | None = None, user_id: str | None = None
    ) -> list[MemoryItem]:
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
            "storage_bytes": (
                self.config.resolved_sqlite_path().stat().st_size
                if self.config.resolved_sqlite_path().exists()
                else 0
            ),
            "by_type": by_type,
            "embedding": self.embedding_engine.provider.metadata(),
            "semantic_cache_entries": len(self.semantic_cache.entries),
            "hot_path_latency": self.memory_router.latency_stats(),
            "background_jobs": self.background.stats(),
            "agent_workers": self.agent_router.get_worker_status(),
            "compression": self.session_compression.stats(),
            "memory_pipeline": self.memory_pipeline.stats(),
        }

    def diagnostics_dashboard(self) -> str:
        return self.diagnostics.render_html()

    # ------------------------------------------------------------------
    # Legacy message/event interface (preserved for compatibility)
    # ------------------------------------------------------------------

    async def on_message(self, message: str, **context: Any) -> MemoryItem:
        return await self.write_memory(message, source_type=SourceType.MESSAGE, **context)

    async def on_event(self, event: dict[str, Any]) -> MemoryItem:
        content = event.get("content") or json.dumps(event, sort_keys=True)
        return await self.write_memory(
            content, source=event.get("source", "event"), source_type=SourceType.EVENT, metadata=event
        )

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

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _deduplicate(self, normalized: str, memory_type: MemoryType, user_id: str) -> MemoryItem | None:
        duplicates = self.store.find_duplicates(normalized, memory_type, user_id)
        return duplicates[0] if duplicates else None

    @staticmethod
    def _should_use_pipeline(
        memory_type: MemoryType | str | None,
        source_type: str,
        metadata: dict[str, Any],
    ) -> bool:
        if memory_type is not None:
            return False
        if metadata.get("bypass_memory_pipeline"):
            return False
        return str(source_type) == str(SourceType.MESSAGE)

    @staticmethod
    def _is_low_value(text: str) -> bool:
        normalized = " ".join(text.strip().lower().split())
        low_value_words = {
            "hello", "hi", "hey", "hola", "greetings",
            "thanks", "thank you", "ty", "cheers",
            "okay", "ok", "k", "fine", "cool", "nice", "awesome", "great", "perfect",
            "yes", "no", "sure", "yep", "nope", "uh-huh", "right", "indeed"
        }
        # Check if the text consists of just one or two words from this set
        words = [w.strip(".,!?") for w in normalized.split()]
        if not words:
            return True
        if len(words) <= 2 and all(w in low_value_words for w in words):
            return True
        return False

    @staticmethod
    def _candidate_entity_values(candidate: Any | None) -> list[str]:
        if not candidate:
            return []
        values: list[str] = []
        for entity in candidate.entities:
            if isinstance(entity, dict):
                value = entity.get("normalized") or entity.get("text")
                if value:
                    values.append(str(value))
            elif entity:
                values.append(str(entity))
        return values

    @staticmethod
    def _candidate_metadata(candidate: Any) -> dict[str, Any]:
        return {
            "source": candidate.source,
            "memory_type": candidate.memory_type,
            "confidence": candidate.confidence,
            "importance": candidate.importance,
            "keywords": candidate.keywords,
            "entities": candidate.entities,
            "duplicate_of": candidate.duplicate_of,
            "embedding_model": "all-MiniLM-L6-v2",
            "embedding": candidate.embedding,
            "should_store": getattr(candidate, "should_store", True),
            "identity_key": getattr(candidate, "identity_key", None),
            "structured_data": getattr(candidate, "structured_data", {}),
        }

    def _transient_ignored_memory(
        self,
        content: str,
        candidate: Any,
        *,
        source: str,
        source_type: str,
        user_id: str,
        session_id: str | None,
        thread_id: str | None,
        metadata: dict[str, Any],
    ) -> MemoryItem:
        return MemoryItem(
            content=content,
            normalized_content=normalize_content(content),
            summary=content[:500],
            memory_type=MemoryType.IGNORE,
            source=source,
            source_type=source_type,
            user_id=user_id,
            session_id=session_id,
            thread_id=thread_id,
            importance_score=candidate.importance,
            confidence_score=candidate.confidence,
            metadata={
                **metadata,
                "not_stored": True,
                "memory_pipeline": self._candidate_metadata(candidate),
            },
        )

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

    def _register_background_handlers(self) -> None:
        """Register JobQueue handlers for background job types."""

        async def handle_session_compress(job: "JobRecord") -> None:  # type: ignore[name-defined]
            session_id = job.payload.get("session_id", "")
            if session_id:
                await self.session_compression.compress(session_id)

        async def handle_turn_persist(job: "JobRecord") -> None:  # type: ignore[name-defined]
            from .models import TurnRecord
            payload = job.payload
            session_id = payload.get("session_id", "")
            if not session_id:
                return
            session = self.store.get_or_create_session(session_id, payload.get("user_id", "default"))
            turn_count = self.store.get_turn_count(session_id)
            turn = TurnRecord(
                session_id=session_id,
                speaker=payload.get("speaker", "user"),
                text=payload.get("text", ""),
                normalized_text=payload.get("normalized_text", ""),
                importance_score=payload.get("importance_score", 0.5),
                turn_index=turn_count,
            )
            self.store.append_turn(turn)
            # Update token estimate on session
            session.token_estimate = self.store.count_tokens_since(session_id, 0)
            self.store.upsert_session(session)

        async def handle_embed_update(job: "JobRecord") -> None:  # type: ignore[name-defined]
            text = job.payload.get("text", "")
            if text:
                try:
                    await self.embedding_engine.embed(text)  # Warms the cache
                except Exception:
                    pass

        async def handle_consolidate(job: "JobRecord") -> None:  # type: ignore[name-defined]
            user_id = job.payload.get("user_id", "default")
            await self.consolidation_engine.consolidate(user_id=user_id)

        async def handle_decay(job: "JobRecord") -> None:  # type: ignore[name-defined]
            self.decay_engine.run_decay()

        async def handle_cache_cleanup(job: "JobRecord") -> None:  # type: ignore[name-defined]
            self.semantic_cache.cleanup()

        async def handle_backup(job: "JobRecord") -> None:  # type: ignore[name-defined]
            self.backup()

        self.background.register("session_compress", handle_session_compress)
        self.background.register("turn_persist", handle_turn_persist)
        self.background.register("embed_update", handle_embed_update)
        self.background.register("consolidate", handle_consolidate)
        self.background.register("decay", handle_decay)
        self.background.register("cache_cleanup", handle_cache_cleanup)
        self.background.register("backup", handle_backup)

    def _register_builtin_tools(self) -> None:
        for name in [
            "process_user_message",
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
            "get_session",
        ]:
            self.add_tool(name, getattr(self, name))

    def add_tool(self, name: str, fn: Callable[..., Any]) -> None:
        self.tools[name] = fn

    def register_handler(self, event_name: str, fn: Callable[..., Any]) -> None:
        self.handlers.setdefault(event_name, []).append(fn)
