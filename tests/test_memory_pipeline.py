from __future__ import annotations

import asyncio

import pytest

from plugins.memory.config import BackgroundConfig, EmbeddingConfig, MemoryConfig
from plugins.memory.embedding_engine import HashEmbeddingProvider
from plugins.memory.entity_extractor import SpacyEntityExtractor
from plugins.memory.memory_manager import MemoryManager
from plugins.memory.memory_pipeline import MemoryPipeline
from plugins.memory.models import MemoryType


def make_manager(tmp_path) -> MemoryManager:
    config = MemoryConfig(
        data_dir=tmp_path / "memory",
        migrations_dir=tmp_path / "missing-migrations",
        embedding=EmbeddingConfig(model="hash-test", fallback_dimension=64),
        background=BackgroundConfig(enable_workers=False),
        extra={"offline_embedding_fallback": "hash", "prefer_faiss": False},
    )
    return MemoryManager(config=config, embedding_provider=HashEmbeddingProvider(64), llm_providers=[])


class FakeQwen:
    def __init__(self) -> None:
        self.calls = 0

    def classify(self, message: str):
        self.calls += 1
        return {
            "memory_type": "preference",
            "importance": 0.55,
            "entities": [{"text": "setup", "label": "PRODUCT", "normalized": "setup"}],
            "should_store": True,
        }


@pytest.mark.asyncio
async def test_identity_pipeline_structures_name_and_org(tmp_path):
    manager = make_manager(tmp_path)

    item = await manager.write_memory("My name is Hardik Singh and I mentor Hack Club", user_id="u1")

    assert item.memory_type == MemoryType.IDENTITY
    assert "Hardik Singh" in item.content
    assert "Hack Club" in item.entities
    assert item.metadata["memory_pipeline"]["source"] == "local"


@pytest.mark.asyncio
async def test_preference_pipeline_structures_favorite(tmp_path):
    manager = make_manager(tmp_path)

    item = await manager.write_memory("My favorite food is pizza", user_id="u1")

    assert item.memory_type == MemoryType.PREFERENCE
    assert "favorite_food" in item.content
    assert item.importance_score > 0.4


@pytest.mark.asyncio
async def test_ignore_pipeline_does_not_persist_chitchat(tmp_path):
    manager = make_manager(tmp_path)

    item = await manager.write_memory("hello", user_id="u1")

    assert item.memory_type == MemoryType.IGNORE
    assert item.metadata["not_stored"] is True
    assert manager.list_recent_memory(user_id="u1") == []


@pytest.mark.asyncio
async def test_semantic_dedup_merges_repeated_preference(tmp_path):
    manager = make_manager(tmp_path)

    first = await manager.write_memory("I like AI", user_id="u1")
    second = await manager.write_memory("I like AI", user_id="u1")

    assert first.id == second.id
    assert second.version == 2
    assert manager.get_statistics()["memory_pipeline"]["duplicates_prevented"] >= 1


def test_spacy_entity_extraction_outputs_structured_facts():
    extractor = SpacyEntityExtractor()

    result = extractor.extract("My name is Hardik Singh and I mentor Hack Club")

    assert result.structured_facts["name"] == "Hardik Singh"
    assert result.structured_facts["organization"] == "Hack Club"


def test_qwen_fallback_only_runs_for_ambiguous_cases():
    qwen = FakeQwen()
    pipeline = MemoryPipeline(qwen_fallback=qwen)

    clear = pipeline.process("I always prefer short answers")
    ambiguous = pipeline.process("I think this might matter for my setup someday")

    assert clear.source == "local"
    assert ambiguous.source == "qwen"
    assert qwen.calls == 1


@pytest.mark.asyncio
async def test_100_concurrent_duplicate_writes_do_not_explode(tmp_path):
    manager = make_manager(tmp_path)

    await asyncio.gather(*(manager.write_memory("I like AI", user_id="u1") for _ in range(100)))

    stored = manager.list_recent_memory(limit=200, user_id="u1")
    assert len(stored) == 1
    assert stored[0].access_count >= 99


def test_1000_message_simulation_keeps_qwen_under_10_percent():
    qwen = FakeQwen()
    pipeline = MemoryPipeline(qwen_fallback=qwen)
    messages = []
    for idx in range(1000):
        if idx % 10 == 0:
            messages.append(f"My favorite language is Python {idx}")
        elif idx % 25 == 0:
            messages.append("I think this might matter for my setup someday")
        else:
            messages.append("hello" if idx % 2 else "what is python?")

    for message in messages:
        pipeline.process(message)

    stats = pipeline.stats()
    assert stats["messages_processed"] == 1000
    assert stats["qwen_percentage"] < 10.0


@pytest.mark.asyncio
async def test_crash_recovery_keeps_dedup_state(tmp_path):
    manager = make_manager(tmp_path)
    first = await manager.write_memory("I always prefer short answers", user_id="u1")
    manager.store.close()

    recovered = make_manager(tmp_path)
    second = await recovered.write_memory("I always prefer short answers", user_id="u1")

    assert first.id == second.id
    assert len(recovered.list_recent_memory(user_id="u1")) == 1
