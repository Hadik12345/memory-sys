from __future__ import annotations

from datetime import timedelta

import pytest

from plugins.memory.config import BackgroundConfig, EmbeddingConfig, MemoryConfig, RetentionConfig
from plugins.memory.embedding_engine import HashEmbeddingProvider
from plugins.memory.memory_manager import MemoryManager
from plugins.memory.models import MemoryType, SessionRecord, TurnRecord, utc_now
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


# ---------------------------------------------------------------------------
# NEW TESTS: Session records, turn records, agent routing, hot path
# ---------------------------------------------------------------------------

def test_session_record_created_on_session_start(tmp_path):
    manager = make_manager(tmp_path)
    session = manager.on_session_start("session-alpha", "u1")

    assert isinstance(session, SessionRecord)
    assert session.session_id == "session-alpha"
    assert session.user_id == "u1"

    retrieved = manager.store.get_session("session-alpha")
    assert retrieved is not None
    assert retrieved.session_id == "session-alpha"


def test_turn_record_appended_with_token_count(tmp_path):
    manager = make_manager(tmp_path)
    manager.on_session_start("session-turns", "u1")

    turn = TurnRecord(
        session_id="session-turns",
        speaker="user",
        text="Hello, this is a test message to check token counting.",
        turn_index=0,
    )
    manager.store.append_turn(turn)

    assert turn.token_count > 0
    assert turn.token_count == max(1, len(turn.text) // 4)

    turns = manager.store.get_turns_since("session-turns", -1)
    assert len(turns) == 1
    assert turns[0].text == turn.text


@pytest.mark.asyncio
async def test_session_record_gets_compression_output(tmp_path):
    manager = make_manager(tmp_path)
    manager.store.get_or_create_session("session-comp", "u1")

    for i, text in enumerate([
        "I prefer Python for all tasks. We decided to use FastAPI.",
        "Remember to always write tests. I need to finish the docs by Friday.",
    ]):
        turn = TurnRecord(session_id="session-comp", speaker="user", text=text, turn_index=i)
        manager.store.append_turn(turn)

    result = await manager.session_compression.compress("session-comp")
    assert result is not None

    session = manager.store.get_session("session-comp")
    assert session.compression_version == 1
    assert len(session.checkpoint_hash) > 0
    assert session.rolling_summary != ""


@pytest.mark.asyncio
async def test_agent_task_routing_routes_to_correct_worker(tmp_path):
    manager = make_manager(tmp_path)
    from plugins.memory.models import AgentType, TaskStatus

    task_id = await manager.agent_router.delegate_task(
        "maintenance", {"action": "status"}, priority=2
    )
    task = manager.store.get_task(task_id)
    assert task is not None
    assert task.agent_type == AgentType.MAINTENANCE
    assert task.status in (TaskStatus.PENDING, TaskStatus.RUNNING)

    task_id2 = await manager.agent_router.delegate_task(
        "memory", {"action": "read", "user_id": "u1"}, priority=1
    )
    task2 = manager.store.get_task(task_id2)
    assert task2 is not None
    assert task2.agent_type == AgentType.MEMORY


@pytest.mark.asyncio
async def test_process_user_message_returns_hot_path_result(tmp_path):
    manager = make_manager(tmp_path)
    manager.on_session_start("session-hot", "u1")

    await manager.write_memory("Python is Hardy's preferred language.", user_id="u1")

    result = await manager.process_user_message(
        "What language does Hardy prefer?", "session-hot", "u1"
    )

    from plugins.memory.models import HotPathResult
    assert isinstance(result, HotPathResult)
    assert result.latency_ms > 0
    assert result.tokens_budget > 0
    assert isinstance(result.sources_used, list)
