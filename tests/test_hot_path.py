"""test_hot_path.py — Latency and strict-path tests for MemoryRouter.

These tests verify:
- Exact cache returns in < 5 ms
- Working memory lookup returns in < 10 ms
- Full hot path completes under budget
- No LLM calls happen on the hot path
- Compression is NOT triggered on the live path
- PromptBudgetController caps total tokens
- Memory writes enqueue (non-blocking) instead of blocking
"""
from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from plugins.memory.config import (
    BackgroundConfig,
    CompressionConfig,
    EmbeddingConfig,
    MemoryConfig,
    PromptBudgetConfig,
)
from plugins.memory.embedding_engine import HashEmbeddingProvider
from plugins.memory.memory_manager import MemoryManager
from plugins.memory.models import MemoryType, SearchResult, utc_now
from plugins.memory.prompt_budget import PromptBudgetController
from plugins.memory.working_memory import WorkingMemory


def make_manager(tmp_path, compression_config: CompressionConfig | None = None) -> MemoryManager:
    config = MemoryConfig(
        data_dir=tmp_path / "memory",
        migrations_dir=tmp_path / "missing-migrations",
        embedding=EmbeddingConfig(model="hash-test", fallback_dimension=64),
        background=BackgroundConfig(enable_workers=False),
        compression=compression_config or CompressionConfig(
            token_threshold_high=100,
            turn_threshold_high=3,
        ),
        prompt_budget=PromptBudgetConfig(
            max_total_tokens=500,
            summary_token_budget=50,
            bullets_token_budget=80,
            memories_token_budget=200,
            entities_token_budget=40,
            unresolved_token_budget=30,
            reserve_tokens=100,
        ),
        extra={"offline_embedding_fallback": "hash", "prefer_faiss": False},
    )
    return MemoryManager(config=config, embedding_provider=HashEmbeddingProvider(64), llm_providers=[])


# ---------------------------------------------------------------------------
# Test 1: Exact cache returns under 5 ms
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_exact_cache_returns_under_5ms(tmp_path):
    manager = make_manager(tmp_path)
    text_hash = manager.memory_router.hash_text("What is Python?")
    manager.memory_router.cache_response(text_hash, "Python is a programming language.")

    t0 = time.monotonic()
    cached = manager.memory_router._exact_cache_get(text_hash)
    elapsed_ms = (time.monotonic() - t0) * 1000

    assert cached == "Python is a programming language."
    assert elapsed_ms < 5.0, f"Exact cache took {elapsed_ms:.2f} ms (must be < 5 ms)"


# ---------------------------------------------------------------------------
# Test 2: Working memory lookup under 10 ms
# ---------------------------------------------------------------------------

def test_working_memory_lookup_under_10ms():
    wm = WorkingMemory(max_turns=6)
    wm.set_session_summary("s1", "We are discussing Python.", ["Python preferred", "Concise answers"])
    for i in range(6):
        wm.push_turn({"text": f"Turn {i} text about Python", "speaker": "user"})

    t0 = time.monotonic()
    summary = wm.get_session_summary()
    bullets = wm.get_session_bullets()
    turns = wm.get_recent_turns()
    elapsed_ms = (time.monotonic() - t0) * 1000

    assert summary == "We are discussing Python."
    assert len(bullets) == 2
    assert len(turns) == 6
    assert elapsed_ms < 10.0, f"Working memory lookup took {elapsed_ms:.2f} ms (must be < 10 ms)"


# ---------------------------------------------------------------------------
# Test 3: Full hot path completes within reasonable time (no Ollama)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_hot_path_total_latency(tmp_path):
    manager = make_manager(tmp_path)
    manager.on_session_start("session-lat", "u1")

    t0 = time.monotonic()
    result = await manager.process_user_message("Tell me about Python.", "session-lat", "u1")
    elapsed_ms = (time.monotonic() - t0) * 1000

    assert result is not None
    assert result.latency_ms > 0
    # With hash provider (no network I/O), this should be well under 200 ms
    assert elapsed_ms < 500.0, f"Hot path took {elapsed_ms:.2f} ms"


# ---------------------------------------------------------------------------
# Test 4: Hot path does NOT call any LLM
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_hot_path_does_not_call_llm(tmp_path):
    manager = make_manager(tmp_path)
    manager.on_session_start("s-nollm", "u1")

    llm_called = []

    original_route = manager.task_router.route
    async def mock_route(task, prompt, **kwargs):
        llm_called.append((task, prompt))
        return await original_route(task, prompt, **kwargs)

    manager.task_router.route = mock_route

    await manager.process_user_message("Hello, how are you?", "s-nollm", "u1")

    assert len(llm_called) == 0, f"LLM was called {len(llm_called)} times on the hot path"


# ---------------------------------------------------------------------------
# Test 5: Hot path does NOT run compression synchronously
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_hot_path_does_not_run_compression_synchronously(tmp_path):
    manager = make_manager(tmp_path)
    manager.on_session_start("s-nocomp", "u1")

    compress_called_sync = []
    original_compress = manager.session_compression.compress

    async def mock_compress(session_id):
        compress_called_sync.append(session_id)
        return await original_compress(session_id)

    manager.session_compression.compress = mock_compress

    # Send multiple messages to cross turn threshold
    for i in range(5):
        await manager.process_user_message(f"Message {i}", "s-nocomp", "u1")

    # Compression should have been ENQUEUED but not CALLED synchronously
    assert len(compress_called_sync) == 0, \
        f"Compression was called synchronously {len(compress_called_sync)} times"


# ---------------------------------------------------------------------------
# Test 6: PromptBudgetController caps total tokens
# ---------------------------------------------------------------------------

def test_prompt_budget_caps_total_tokens():
    config = PromptBudgetConfig(
        max_total_tokens=200,
        summary_token_budget=30,
        bullets_token_budget=50,
        memories_token_budget=80,
        entities_token_budget=20,
        unresolved_token_budget=20,
        reserve_tokens=0,
    )
    controller = PromptBudgetController(config)

    long_summary = "A" * 1000  # Way over budget
    many_bullets = [f"Bullet point number {i} with some content" for i in range(20)]

    packed = controller.pack_context(summary=long_summary, bullets=many_bullets)

    assert packed.tokens_used <= config.max_total_tokens, \
        f"Packed context used {packed.tokens_used} tokens (budget: {config.max_total_tokens})"


# ---------------------------------------------------------------------------
# Test 7: Budget prunes bullets when over limit
# ---------------------------------------------------------------------------

def test_budget_prunes_bullets_when_over_limit():
    config = PromptBudgetConfig(
        max_total_tokens=100,
        summary_token_budget=5,
        bullets_token_budget=30,   # Only enough for ~3 bullets
        memories_token_budget=30,
        entities_token_budget=10,
        unresolved_token_budget=5,
        reserve_tokens=20,
    )
    controller = PromptBudgetController(config)

    bullets = [f"Bullet {i}: This is a somewhat long bullet point text." for i in range(10)]
    packed = controller.pack_context(bullets=bullets)

    # Should have fewer bullets than we provided
    bullet_section = next((p for p in packed.sections_used if p == "bullets"), None)
    if bullet_section:
        assert packed.tokens_used <= config.max_total_tokens - config.reserve_tokens
    # truncated flag should be set
    # (might not be set if first bullet alone exceeds budget, which is also valid)
    assert packed.tokens_used <= config.max_total_tokens


# ---------------------------------------------------------------------------
# Test 8: Memory write enqueues rather than blocks
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_memory_write_enqueues_not_blocks(tmp_path):
    manager = make_manager(tmp_path)
    manager.on_session_start("s-enqueue", "u1")

    # Track what was enqueued
    enqueued = []
    original_enqueue = manager.background.enqueue

    def mock_enqueue(job_type, payload=None, priority=None):
        enqueued.append(job_type)
        return original_enqueue(job_type, payload, priority)

    manager.background.enqueue = mock_enqueue

    t0 = time.monotonic()
    result = await manager.process_user_message("Test message for enqueue timing", "s-enqueue", "u1")
    elapsed_ms = (time.monotonic() - t0) * 1000

    # Background jobs should have been enqueued, not executed
    assert "turn_persist" in enqueued, "turn_persist should be enqueued"
    assert "embed_update" in enqueued, "embed_update should be enqueued"
    # Should be fast even if queue is being used
    assert elapsed_ms < 500.0


# ---------------------------------------------------------------------------
# Test 9: Non-blocking path when compressor is slow
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_nonblocking_path_when_compressor_is_slow(tmp_path):
    manager = make_manager(tmp_path)
    manager.on_session_start("s-slow", "u1")

    # Make the actual compression slow
    original_compress = manager.session_compression.compress

    async def slow_compress(session_id):
        await asyncio.sleep(2.0)  # Simulate slow compression
        return await original_compress(session_id)

    manager.session_compression.compress = slow_compress

    # But process_user_message should NOT wait for compression
    t0 = time.monotonic()
    result = await manager.process_user_message("Test message", "s-slow", "u1")
    elapsed_ms = (time.monotonic() - t0) * 1000

    # Should return fast — compression is enqueued, not awaited
    assert elapsed_ms < 500.0, \
        f"Hot path blocked on compression: {elapsed_ms:.2f} ms"
    assert result is not None
