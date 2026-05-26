"""memory_router.py — Strict 5-step hot path memory router.

The live request path contains EXACTLY 5 steps:
  1. exact_cache_lookup    — dict hash lookup, < 5 ms
  2. working_memory_lookup — in-memory deque + session cache, < 10 ms
  3. embed_locally         — Ollama/hash with embedding cache
  4. vector_search         — top-k only, pre-filtered
  5. pack_context          — PromptBudgetController, pure computation

Nothing else runs on the live path. Specifically:
  ❌ No session compression (enqueued as background job only)
  ❌ No consolidation or decay
  ❌ No contradiction detection
  ❌ No semantic cache writes (background)
  ❌ No deep retrieval across all layers
  ❌ No LLM calls
  ❌ No SQLite writes except WAL-mode turn append

After returning HotPathResult, background jobs are enqueued
asynchronously via JobQueue.enqueue() — which returns immediately.
"""
from __future__ import annotations

import hashlib
import time
from typing import Any

from .background import BackgroundJobRunner
from .classification import detect_entities, estimate_importance, normalize_content
from .config import MemoryConfig
from .embedding_engine import EmbeddingEngine
from .models import (
    HotPathResult,
    SearchResult,
    SessionRecord,
    TurnRecord,
    utc_now,
)
from .prompt_budget import PackedContext, PromptBudgetController
from .retrieval_engine import RetrievalEngine
from .session_compression import CompressionThresholdChecker, SessionCompressionEngine
from .storage import SQLiteMemoryStore
from .vector_store import VectorStore
from .working_memory import WorkingMemory


class MemoryRouter:
    """Single entry point for all memory reads on the hot path.

    The main agent calls process_message(); this is the ONLY method
    it should call for context retrieval. All other operations are
    either async background or explicit manager calls.
    """

    def __init__(
        self,
        store: SQLiteMemoryStore,
        vector_store: VectorStore,
        embedding_engine: EmbeddingEngine,
        working_memory: WorkingMemory,
        retrieval_engine: RetrievalEngine,
        budget_controller: PromptBudgetController,
        compression_engine: SessionCompressionEngine,
        background: BackgroundJobRunner,
        config: MemoryConfig,
    ):
        self.store = store
        self.vector_store = vector_store
        self.embedding_engine = embedding_engine
        self.working_memory = working_memory
        self.retrieval_engine = retrieval_engine
        self.budget_controller = budget_controller
        self.compression_engine = compression_engine
        self.background = background
        self.config = config

        # Exact cache: maps text_hash → response string
        # This is the fastest possible cache — O(1) dict lookup
        self._exact_cache: dict[str, str] = {}
        self._exact_cache_max = 512

        # Latency tracking
        self._step_latencies: dict[str, list[float]] = {
            "exact_cache": [],
            "working_memory": [],
            "embed": [],
            "vector_search": [],
            "pack_context": [],
            "total": [],
        }

    # ------------------------------------------------------------------
    # Primary hot-path entry point — 5 steps, strict
    # ------------------------------------------------------------------

    async def process_message(
        self,
        text: str,
        session_id: str,
        user_id: str = "default",
        speaker: str = "user",
    ) -> HotPathResult:
        """Process an incoming message and return compact context for the LLM.

        This method is the only live-path call. All background work is
        enqueued at the end but never awaited.
        """
        t_total = time.monotonic()
        sources_used: list[str] = []

        # ---- Step 0: Normalize (< 1 ms, synchronous) ----------------------
        normalized = normalize_content(text)
        text_hash = self._hash(normalized)

        # ---- Step 1: Exact cache lookup (< 5 ms) --------------------------
        t0 = time.monotonic()
        exact_hit = self._exact_cache_get(text_hash)
        self._record("exact_cache", t0)
        if exact_hit is not None:
            sources_used.append("exact_cache")
            total_ms = (time.monotonic() - t_total) * 1000
            self._record("total", t_total)
            self._enqueue_background_work(text, session_id, user_id, speaker, normalized, importance=0.3)
            return HotPathResult(
                context_text=exact_hit,
                latency_ms=round(total_ms, 2),
                cache_hit=True,
                sources_used=sources_used,
                tokens_used=self.budget_controller.estimate_tokens(exact_hit),
                tokens_budget=self.config.prompt_budget.max_total_tokens,
            )

        # ---- Step 2: Working memory lookup (< 10 ms) ----------------------
        t0 = time.monotonic()
        session_summary = self.working_memory.get_session_summary()
        session_bullets = self.working_memory.get_session_bullets()
        recent_turns = self.working_memory.get_recent_turns()
        self._record("working_memory", t0)
        if session_summary:
            sources_used.append("working_memory")

        # ---- Step 3: Embed locally (Ollama/hash with embedding cache) ------
        t0 = time.monotonic()
        try:
            query_vector = await self.embedding_engine.embed(normalized)
        except Exception:
            query_vector = []
        self._record("embed", t0)

        # ---- Step 4: Vector search top-k only (< 40 ms) -------------------
        t0 = time.monotonic()
        memories: list[SearchResult] = []
        if query_vector:
            try:
                memories = await self.retrieval_engine.search(
                    normalized,
                    user_id=user_id,
                    session_id=session_id,
                    top_k=self.config.retrieval.top_k,
                )
                if memories:
                    sources_used.append("vector_search")
            except Exception:
                memories = []  # Fallback: keep going without memories
        self._record("vector_search", t0)

        # ---- Step 5: Build compact context via budget controller (< 5 ms) --
        t0 = time.monotonic()
        unresolved = self.working_memory.get(f"unresolved:{session_id}", [])
        packed = self.budget_controller.pack_context(
            summary=session_summary,
            bullets=session_bullets,
            memories=memories,
            unresolved=unresolved if isinstance(unresolved, list) else [],
        )
        sources_used.extend(packed.sections_used)
        self._record("pack_context", t0)

        # ---- Record total latency -----------------------------------------
        total_ms = (time.monotonic() - t_total) * 1000
        self._record("total", t_total)

        # ---- Enqueue background work (non-blocking, returns immediately) ---
        importance = estimate_importance(text, "episodic", detect_entities(text))
        self._enqueue_background_work(text, session_id, user_id, speaker, normalized, importance)

        # ---- Maybe enqueue session compression (threshold check) ----------
        self._maybe_enqueue_compression(session_id, user_id, importance)

        return HotPathResult(
            context_text=packed.text,
            latency_ms=round(total_ms, 2),
            cache_hit=False,
            sources_used=sources_used,
            tokens_used=packed.tokens_used,
            tokens_budget=packed.tokens_budget,
        )

    # ------------------------------------------------------------------
    # Exact cache management (O(1), no I/O)
    # ------------------------------------------------------------------

    def cache_response(self, text_hash: str, response: str) -> None:
        """Cache a response for an exact future lookup. Called after LLM returns."""
        if len(self._exact_cache) >= self._exact_cache_max:
            # Evict oldest 10%
            evict_count = max(1, self._exact_cache_max // 10)
            for key in list(self._exact_cache.keys())[:evict_count]:
                del self._exact_cache[key]
        self._exact_cache[text_hash] = response

    def hash_text(self, text: str) -> str:
        return self._hash(normalize_content(text))

    # ------------------------------------------------------------------
    # Latency diagnostics
    # ------------------------------------------------------------------

    def latency_stats(self) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for step, samples in self._step_latencies.items():
            if not samples:
                result[step] = {"p50": 0.0, "p95": 0.0, "count": 0}
                continue
            s = sorted(samples[-200:])
            result[step] = {
                "p50": round(s[int(len(s) * 0.5)], 2),
                "p95": round(s[int(len(s) * 0.95)], 2),
                "count": len(s),
            }
        return result

    def exact_cache_size(self) -> int:
        return len(self._exact_cache)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _exact_cache_get(self, text_hash: str) -> str | None:
        return self._exact_cache.get(text_hash)

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def _record(self, step: str, t0: float) -> None:
        elapsed_ms = (time.monotonic() - t0) * 1000
        self._step_latencies[step].append(elapsed_ms)
        if len(self._step_latencies[step]) > 500:
            self._step_latencies[step] = self._step_latencies[step][-500:]

    def _enqueue_background_work(
        self,
        text: str,
        session_id: str,
        user_id: str,
        speaker: str,
        normalized: str,
        importance: float,
    ) -> None:
        """Enqueue all background work. Returns immediately — never blocks."""
        # Persist turn to SQLite (WAL write, P1)
        self.background.enqueue("turn_persist", {
            "session_id": session_id,
            "user_id": user_id,
            "speaker": speaker,
            "text": text,
            "normalized_text": normalized,
            "importance_score": float(importance),
        }, priority=1)

        # Enqueue embedding update (P1)
        self.background.enqueue("embed_update", {
            "text": normalized,
            "session_id": session_id,
            "user_id": user_id,
        }, priority=1)

    def _maybe_enqueue_compression(
        self,
        session_id: str,
        user_id: str,
        last_turn_importance: float,
    ) -> None:
        """Check threshold and enqueue session_compress job if needed.

        Threshold check is pure logic (no I/O). Job enqueue is non-blocking.
        """
        session = self.store.get_session(session_id)
        if not session:
            return
        turn_count = self.store.get_turn_count(session_id)
        should, reason = self.compression_engine.should_compress(
            session, turn_count, last_turn_importance
        )
        if should:
            self.background.enqueue("session_compress", {
                "session_id": session_id,
                "user_id": user_id,
                "reason": reason,
            }, priority=1)
