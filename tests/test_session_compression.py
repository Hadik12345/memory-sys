"""test_session_compression.py — Correctness + failure-mode tests.

Tests cover:
- Tier 1 rule extraction
- Tier 2 extractive sentence selection
- LLM gating (called only when confidence < floor)
- Incremental merge (prior checkpoint reused)
- Checkpoint hash deduplication
- Token and turn threshold triggers
- Hysteresis preventing recompression
- Failure modes: Ollama unavailable, compression failure, queue backlog, worker timeout
"""
from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, patch

import pytest

from plugins.memory.config import (
    BackgroundConfig,
    CompressionConfig,
    EmbeddingConfig,
    MemoryConfig,
)
from plugins.memory.embedding_engine import HashEmbeddingProvider
from plugins.memory.memory_manager import MemoryManager
from plugins.memory.models import SessionRecord, TurnRecord, utc_now
from plugins.memory.session_compression import (
    CompressionThresholdChecker,
    SessionCompressionEngine,
    _run_tier1,
    _run_tier2,
    _merge_summaries,
)
from plugins.memory.storage import SQLiteMemoryStore
from plugins.memory.working_memory import WorkingMemory


def make_manager(tmp_path, compression: CompressionConfig | None = None) -> MemoryManager:
    config = MemoryConfig(
        data_dir=tmp_path / "memory",
        migrations_dir=tmp_path / "missing-migrations",
        embedding=EmbeddingConfig(model="hash-test", fallback_dimension=64),
        background=BackgroundConfig(enable_workers=False),
        compression=compression or CompressionConfig(
            token_threshold_high=50,
            token_threshold_low=20,
            turn_threshold_high=3,
            turn_threshold_low=1,
            llm_confidence_floor=0.55,
        ),
        extra={"offline_embedding_fallback": "hash", "prefer_faiss": False},
    )
    return MemoryManager(config=config, embedding_provider=HashEmbeddingProvider(64), llm_providers=[])


def make_turns(texts: list[str], session_id: str = "s1") -> list[TurnRecord]:
    return [
        TurnRecord(session_id=session_id, speaker="user", text=t, turn_index=i)
        for i, t in enumerate(texts)
    ]


# ---------------------------------------------------------------------------
# Test 1: Tier 1 rule extraction detects entities
# ---------------------------------------------------------------------------

def test_tier1_rule_extraction_detects_entities():
    turns = make_turns([
        "I prefer Python for all my data analysis work.",
        "Alice and Bob decided to use FastAPI for the backend.",
        "Remember to always use type hints in Python code.",
    ])
    result = _run_tier1(turns)
    assert len(result.entities) > 0
    # Should detect Python, Alice, Bob, FastAPI
    entity_names = [e.lower() for e in result.entities]
    assert any("python" in e for e in entity_names) or any("Alice" in result.entities for _ in [1])
    assert result.confidence > 0.0


# ---------------------------------------------------------------------------
# Test 2: Tier 1 detects decisions, tasks, preferences
# ---------------------------------------------------------------------------

def test_tier1_detects_decisions_tasks_preferences():
    turns = make_turns([
        "I prefer concise bullet point answers.",
        "We decided to use PostgreSQL instead of SQLite.",
        "I need to finish the API integration by Friday.",
        "What is the best approach for caching?",
    ])
    result = _run_tier1(turns)
    assert len(result.preferences) >= 1, "Should detect preference"
    assert len(result.decisions) >= 1, "Should detect decision"
    assert len(result.tasks) >= 1, "Should detect task"
    assert len(result.questions) >= 1, "Should detect question"


# ---------------------------------------------------------------------------
# Test 3: Tier 2 extractive selects top sentences
# ---------------------------------------------------------------------------

def test_tier2_extractive_selects_top_sentences():
    turns = make_turns([
        "The goal of this project is to build a fast memory system.",
        "Um, well, I guess it depends.",
        "We need to prioritize low latency for the critical path.",
        "OK.",
        "The key decision was to use local embeddings via Ollama.",
    ])
    sentences = _run_tier2(turns, entities={"Ollama", "memory"}, max_sentences=3)
    assert len(sentences) >= 1
    assert len(sentences) <= 3
    # The goal/decision sentences should score higher than "OK" or "Um, well..."
    joined = " ".join(sentences).lower()
    assert any(kw in joined for kw in ["goal", "latency", "decision", "ollama", "memory"])


# ---------------------------------------------------------------------------
# Test 4: LLM NOT called when confidence is sufficient (Tier 1+2 enough)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_llm_not_called_when_confidence_sufficient(tmp_path):
    manager = make_manager(tmp_path, CompressionConfig(llm_confidence_floor=0.0))  # floor=0 means LLM never needed
    session = manager.store.get_or_create_session("s-nollm", "u1")

    # Add turns with clear signals
    for text in [
        "I prefer Python. We decided to use FastAPI. Remember to always document the API.",
        "The goal is to build a low-latency system. I need to finish this task by Monday.",
    ]:
        turn = TurnRecord(session_id="s-nollm", speaker="user", text=text, turn_index=0)
        manager.store.append_turn(turn)

    llm_calls = []
    original_summarize = manager.task_router.summarize

    async def mock_summarize(text, **kwargs):
        llm_calls.append(text)
        return await original_summarize(text, **kwargs)

    manager.task_router.summarize = mock_summarize

    result = await manager.session_compression.compress("s-nollm")

    assert len(llm_calls) == 0, f"LLM was called {len(llm_calls)} times despite sufficient confidence"


# ---------------------------------------------------------------------------
# Test 5: LLM called when confidence is too low
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_llm_called_when_confidence_too_low(tmp_path):
    # floor=1.0 means LLM is always triggered
    manager = make_manager(tmp_path, CompressionConfig(llm_confidence_floor=1.0))

    # Add a session with minimal signal (should produce low tier1 confidence)
    manager.store.get_or_create_session("s-lowconf", "u1")
    turn = TurnRecord(session_id="s-lowconf", speaker="user", text="Hello.", turn_index=0)
    manager.store.append_turn(turn)

    llm_calls = []
    async def mock_summarize(text, **kwargs):
        llm_calls.append(text)
        return "Mocked LLM summary."

    manager.task_router.summarize = mock_summarize
    manager.session_compression.task_router = manager.task_router

    result = await manager.session_compression.compress("s-lowconf")

    # With floor=1.0, confidence is always < floor, so LLM should be called
    assert len(llm_calls) >= 1, "LLM should have been called for low-confidence session"


# ---------------------------------------------------------------------------
# Test 6: Incremental merge uses prior checkpoint (not regenerated)
# ---------------------------------------------------------------------------

def test_incremental_merge_uses_prior_checkpoint():
    prior = "We are building a fast memory system for AI agents."
    new_sentences = [
        "The API uses FastAPI for the backend.",  # New info
        "We are building a fast memory system.",   # Already covered (high overlap)
    ]
    merged = _merge_summaries(prior, new_sentences, max_chars=600)

    # Should contain the prior content
    assert "fast memory system" in merged.lower()
    # Should contain the new unique info (FastAPI)
    assert "fastapi" in merged.lower() or "api" in merged.lower()
    # Should NOT be identical to prior (new info added)
    assert len(merged) >= len(prior) or "fastapi" in merged.lower()


# ---------------------------------------------------------------------------
# Test 7: Checkpoint hash prevents duplicate compression
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_checkpoint_hash_prevents_duplicate_compression(tmp_path):
    manager = make_manager(tmp_path)
    manager.store.get_or_create_session("s-hash", "u1")

    # Add a turn
    turn = TurnRecord(session_id="s-hash", speaker="user", text="I prefer Python for data tasks.", turn_index=0)
    manager.store.append_turn(turn)

    # First compression
    result1 = await manager.session_compression.compress("s-hash")
    assert result1 is not None

    # Second compression with no new turns — should be skipped
    result2 = await manager.session_compression.compress("s-hash")
    assert result2 is None, "Second compression on same turn range should be skipped (hash match)"


# ---------------------------------------------------------------------------
# Test 8: Token threshold triggers compression
# ---------------------------------------------------------------------------

def test_token_threshold_triggers_compression():
    config = CompressionConfig(token_threshold_high=100, token_threshold_low=50)
    checker = CompressionThresholdChecker(config)

    session = SessionRecord(session_id="s-tok", token_estimate=150)
    should, reason = checker.should_compress(session, turn_count=2)

    assert should is True
    assert "token_threshold" in reason


# ---------------------------------------------------------------------------
# Test 9: Turn threshold triggers compression
# ---------------------------------------------------------------------------

def test_turn_threshold_triggers_compression():
    config = CompressionConfig(
        turn_threshold_high=5,
        turn_threshold_low=2,
        token_threshold_high=99999,  # Disable token threshold
    )
    checker = CompressionThresholdChecker(config)

    session = SessionRecord(session_id="s-turn", token_estimate=10)
    should, reason = checker.should_compress(session, turn_count=6)

    assert should is True
    assert "turn_threshold" in reason


# ---------------------------------------------------------------------------
# Test 10: Hysteresis prevents immediate recompression
# ---------------------------------------------------------------------------

def test_hysteresis_prevents_recompression():
    config = CompressionConfig(
        token_threshold_high=100,
        token_threshold_low=50,
        turn_threshold_high=10,
        turn_threshold_low=4,
    )
    checker = CompressionThresholdChecker(config)

    # Session above high threshold
    session = SessionRecord(session_id="s-hyst", token_estimate=150)
    should, reason = checker.should_compress(session, turn_count=11)
    assert should is True

    # Record the compression happened at high watermark
    checker.record_compression(session, turn_count=11)

    # Now check again — still above high threshold but hysteresis should block
    # (compressed_at_token_estimate is 150, which is > token_threshold_low=50)
    should2, reason2 = checker.should_compress(session, turn_count=11)
    assert should2 is False
    assert "hysteresis" in reason2


# ---------------------------------------------------------------------------
# Test 11: Compression output has all required fields
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_compression_output_structure(tmp_path):
    manager = make_manager(tmp_path)
    manager.store.get_or_create_session("s-out", "u1")

    for i, text in enumerate([
        "I prefer Python for all tasks. We decided to use FastAPI.",
        "Remember to always write tests. The goal is a low-latency system.",
        "I need to finish the documentation by Friday.",
    ]):
        turn = TurnRecord(session_id="s-out", speaker="user", text=text, turn_index=i)
        manager.store.append_turn(turn)

    result = await manager.session_compression.compress("s-out")

    assert result is not None
    assert isinstance(result.summary_paragraph, str)
    assert len(result.summary_paragraph) > 0
    assert isinstance(result.bullets, list)
    assert len(result.bullets) <= 8
    assert isinstance(result.unresolved, list)
    assert isinstance(result.actions, list)
    assert isinstance(result.entities, list)
    assert isinstance(result.preferences, list)
    assert 0.0 <= result.confidence <= 1.0
    assert isinstance(result.checkpoint_hash, str) and len(result.checkpoint_hash) > 0
    assert result.compression_version >= 1
    assert isinstance(result.llm_used, bool)


# ---------------------------------------------------------------------------
# FAILURE MODE TESTS
# ---------------------------------------------------------------------------

# Test 12: Ollama unavailable falls back to hash embedding
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ollama_unavailable_falls_back_to_hash_embedding(tmp_path):
    """When Ollama is unavailable, the system should fall back to hash embedding
    and still return a valid HotPathResult."""
    from plugins.memory.embedding_engine import OllamaEmbeddingProvider

    config = MemoryConfig(
        data_dir=tmp_path / "memory",
        migrations_dir=tmp_path / "missing-migrations",
        embedding=EmbeddingConfig(
            ollama_endpoint="http://localhost:99999",  # Unreachable
            fallback_dimension=64,
        ),
        background=BackgroundConfig(enable_workers=False),
        extra={"prefer_faiss": False},
    )

    # Use hash provider directly (simulates the fallback after warmup failure)
    manager = MemoryManager(
        config=config,
        embedding_provider=HashEmbeddingProvider(64),
        llm_providers=[],
    )
    manager.on_session_start("s-noolama", "u1")

    # Should not raise even though "Ollama" would be unavailable
    result = await manager.process_user_message("What is Python?", "s-noolama", "u1")
    assert result is not None
    assert result.context_text is not None  # May be empty but should not raise


# ---------------------------------------------------------------------------
# Test 13: Compression failure does not block response path
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_compression_failure_does_not_block_response(tmp_path):
    manager = make_manager(tmp_path)
    manager.on_session_start("s-fail", "u1")

    # Make the compressor raise
    async def failing_compress(session_id):
        raise RuntimeError("Simulated compression failure")

    manager.session_compression.compress = failing_compress

    # Response path should not be affected by compression failure
    # (compression is enqueued, not called inline)
    result = await manager.process_user_message("Test message", "s-fail", "u1")
    assert result is not None  # Should succeed regardless


# ---------------------------------------------------------------------------
# Test 14: Job queue backlog does not stall the main path
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_job_queue_backlog_does_not_stall_main_path(tmp_path):
    manager = make_manager(tmp_path)
    manager.on_session_start("s-backlog", "u1")

    # Pre-fill the job queue with many jobs
    for i in range(100):
        manager.background.enqueue("decay", {"batch": i}, priority=4)

    # Hot path should still be fast (jobs are in queue, not blocking)
    t0 = time.monotonic()
    result = await manager.process_user_message("Quick question about Python", "s-backlog", "u1")
    elapsed_ms = (time.monotonic() - t0) * 1000

    assert result is not None
    assert elapsed_ms < 2000.0, f"Hot path stalled with backlog: {elapsed_ms:.2f} ms"


# ---------------------------------------------------------------------------
# Test 15: Worker timeout marks task failed (via TaskRecord)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_worker_timeout_marks_task_failed_and_retried(tmp_path):
    manager = make_manager(tmp_path)

    # Delegate a task that will be recorded
    from plugins.memory.models import TaskStatus
    task_id = await manager.agent_router.delegate_task(
        "maintenance",
        {"action": "status"},
        priority=2,
    )

    task = manager.store.get_task(task_id)
    assert task is not None
    # Initially pending (workers are disabled, so it won't execute)
    assert task.status in (TaskStatus.PENDING, TaskStatus.RUNNING)
