from __future__ import annotations

from datetime import timedelta

import pytest

from plugins.memory.config import BackgroundConfig, EmbeddingConfig, MemoryConfig, RetentionConfig
from plugins.memory.embedding_engine import HashEmbeddingProvider
from plugins.memory.memory_manager import MemoryManager
from plugins.memory.models import MemoryType, utc_now
from plugins.memory.vector_store import NumpyVectorStore


def make_manager(tmp_path):
    config = MemoryConfig(
        data_dir=tmp_path / "memory",
        migrations_dir=tmp_path / "missing-migrations",
        embedding=EmbeddingConfig(model="hash-test", fallback_dimension=64),
        retention=RetentionConfig(default_half_life_days=1.0, min_retention_score=0.05, prune_below_score=0.01),
        background=BackgroundConfig(enable_workers=False),
        extra={"offline_embedding_fallback": "hash", "prefer_faiss": False},
    )
    return MemoryManager(config=config, embedding_provider=HashEmbeddingProvider(64), llm_providers=[])


@pytest.mark.asyncio
async def test_write_and_search_memory(tmp_path):
    manager = make_manager(tmp_path)
    item = await manager.write_memory(
        "Alice prefers concise bullet point summaries about Python projects.",
        user_id="u1",
        session_id="s1",
        tags=["python"],
    )

    assert item.memory_type == MemoryType.PREFERENCE
    results = await manager.search_memory("How should I summarize Python work for Alice?", user_id="u1", top_k=3)

    assert results
    assert results[0].item.id == item.id
    assert results[0].final_score > 0


@pytest.mark.asyncio
async def test_duplicate_memory_merges_versions(tmp_path):
    manager = make_manager(tmp_path)
    first = await manager.write_memory("My name is Hardy.", user_id="u1")
    second = await manager.write_memory("My name is Hardy.", user_id="u1")

    assert first.id == second.id
    assert second.version == 2
    assert second.confidence_score >= first.confidence_score


@pytest.mark.asyncio
async def test_preference_profile_distinguishes_confirmed_and_inferred(tmp_path):
    manager = make_manager(tmp_path)
    await manager.write_memory(
        "I prefer compact answers.",
        user_id="u1",
        metadata={"confirmed": True},
    )
    await manager.write_memory("I like Python examples.", user_id="u1")

    profile = manager.get_preference_profile("u1")

    assert len(profile.confirmed) == 1
    assert len(profile.inferred) == 1


@pytest.mark.asyncio
async def test_decay_and_pin(tmp_path):
    manager = make_manager(tmp_path)
    item = await manager.write_memory("Transient low value observation.", user_id="u1")
    item.created_at = utc_now() - timedelta(days=30)
    item.importance_score = 0.01
    item.confidence_score = 0.1
    item.decay_rate = 4.0
    manager.store.upsert_memory(item)

    stats = manager.decay_memory()
    decayed = manager.read_memory(item.id)

    assert stats["updated"] >= 0
    assert decayed is None or decayed.retention_score < 0.2

    pinned = await manager.write_memory("Never forget this protected fact.", user_id="u1", pin=True)
    pinned.created_at = utc_now() - timedelta(days=365)
    manager.store.upsert_memory(pinned)
    manager.decay_memory()
    assert manager.read_memory(pinned.id).retention_score == 1.0


@pytest.mark.asyncio
async def test_consolidation_promotes_repeated_pattern(tmp_path):
    manager = make_manager(tmp_path)
    for text in [
        "I prefer Python examples in explanations.",
        "Please use Python examples when explaining systems.",
        "My favorite examples are Python snippets.",
    ]:
        await manager.write_memory(text, user_id="u1", tags=["python-examples"])

    result = await manager.consolidate_memory(user_id="u1")
    semantic_items = manager.store.query([MemoryType.SEMANTIC], user_id="u1")

    assert result["promoted"] >= 1
    assert any("python-examples" in item.tags for item in semantic_items)


@pytest.mark.asyncio
async def test_semantic_cache_reuses_similar_prompt(tmp_path):
    manager = make_manager(tmp_path)
    await manager.semantic_cache.put("Summarize Hardy's Python preferences", "Use compact Python examples.")

    cached = await manager.semantic_cache.get("Summarize Hardy's Python preferences")

    assert cached == "Use compact Python examples."


@pytest.mark.asyncio
async def test_export_import_roundtrip(tmp_path):
    manager = make_manager(tmp_path / "a")
    await manager.write_memory("Project Atlas uses a local memory plugin.", user_id="u1")
    payload = manager.export_memory(user_id="u1")

    other = make_manager(tmp_path / "b")
    count = await other.import_memory(payload)
    results = await other.search_memory("local memory plugin", user_id="u1")

    assert count == 1
    assert results


def test_diagnostics_dashboard(tmp_path):
    manager = make_manager(tmp_path)
    html = manager.diagnostics_dashboard()

    assert "Memory Diagnostics" in html
    assert "memory_count" in html


def test_vector_store_skips_mixed_dimensions(tmp_path):
    store = NumpyVectorStore(tmp_path / "vectors")
    store.add("old-hash-vector", [1.0, 0.0, 0.0])
    store.add("new-ollama-vector", [1.0, 0.0, 0.0, 0.0])

    results = store.search([1.0, 0.0, 0.0, 0.0])

    assert results == [("new-ollama-vector", 1.0)]
