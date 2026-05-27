from __future__ import annotations

import asyncio
import pytest

from plugins.memory.config import BackgroundConfig, EmbeddingConfig, MemoryConfig
from plugins.memory.embedding_engine import HashEmbeddingProvider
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


@pytest.mark.asyncio
async def test_identity_pipeline_structures_name_and_org(tmp_path):
    manager = make_manager(tmp_path)
    # Mock GLiNER extraction
    manager.memory_pipeline.nlp_engine.process = lambda text: [
        {"text": "Hardik Singh", "label": "user_name", "score": 0.98},
        {"text": "Hack Club", "label": "user_occupation", "score": 0.85}
    ]

    item = await manager.write_memory("My name is Hardik Singh and I mentor Hack Club", user_id="u1")

    assert item.memory_type == MemoryType.IDENTITY
    assert "Hardik Singh" in item.content or "Hack Club" in item.content
    assert item.metadata["memory_pipeline"]["source"] == "gliner"


@pytest.mark.asyncio
async def test_preference_pipeline_structures_favorite(tmp_path):
    manager = make_manager(tmp_path)
    # Mock preference topic
    manager.memory_pipeline.nlp_engine.process = lambda text: [
        {"text": "pizza", "label": "preference_topic", "score": 0.95}
    ]

    item = await manager.write_memory("My favorite food is pizza", user_id="u1")

    assert item.memory_type == MemoryType.PREFERENCE
    assert "pizza" in item.content
    assert item.importance_score > 0.3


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
    manager.memory_pipeline.nlp_engine.process = lambda text: [
        {"text": "AI", "label": "preference_topic", "score": 0.92}
    ]

    first = await manager.write_memory("I like AI", user_id="u1")
    second = await manager.write_memory("I like AI", user_id="u1")

    assert first.id == second.id
    assert second.version == 2


def test_gliner_nlp_extraction_engine():
    from plugins.memory.nlp_engine import FastMemoryEngine
    engine = FastMemoryEngine()
    
    # Mock the inner model class
    class MockGLiNER:
        def predict_entities(self, text, labels):
            return [{"text": "Hardik", "label": "user_name", "score": 0.98}]
            
    engine.model = MockGLiNER()
    res = engine.process("Hardik")
    assert len(res) == 1
    assert res[0]["text"] == "Hardik"
    assert res[0]["label"] == "user_name"
    assert res[0]["score"] == 0.98


@pytest.mark.asyncio
async def test_multi_fact_extraction_creates_multiple_memories(tmp_path):
    manager = make_manager(tmp_path)
    
    # Mock GLiNER to return multiple facts
    manager.memory_pipeline.nlp_engine.process = lambda text: [
        {"text": "Hardik", "label": "user_name", "score": 0.98},
        {"text": "React", "label": "preference_topic", "score": 0.95},
        {"text": "NTU application", "label": "goal_task", "score": 0.90}
    ]
    
    await manager.write_memory("I am Hardik, I love React, and I need to finish my NTU application by Monday", user_id="u1")
    
    stored = manager.list_recent_memory(user_id="u1")
    types = {item.memory_type for item in stored}
    assert MemoryType.IDENTITY in types
    assert MemoryType.PREFERENCE in types
    assert MemoryType.GOAL in types


@pytest.mark.asyncio
async def test_100_concurrent_duplicate_writes_do_not_explode(tmp_path):
    manager = make_manager(tmp_path)
    manager.memory_pipeline.nlp_engine.process = lambda text: [
        {"text": "AI", "label": "preference_topic", "score": 0.92}
    ]

    await asyncio.gather(*(manager.write_memory("I like AI", user_id="u1") for _ in range(100)))

    stored = manager.list_recent_memory(limit=200, user_id="u1")
    assert len(stored) == 1
    assert stored[0].access_count >= 99


def test_pipeline_multi_candidate_grouping_logic():
    from plugins.memory.memory_pipeline import MemoryPipeline
    pipeline = MemoryPipeline()
    
    # Mock GLiNER to return mixed labels
    pipeline.nlp_engine.process = lambda text: [
        {"text": "Hardik", "label": "user_name", "score": 0.98},
        {"text": "NTU application", "label": "goal_task", "score": 0.90}
    ]
    
    res = pipeline.process("I am Hardik and I need to finish NTU application")
    assert len(res) == 2
    types = {c.memory_type for c in res}
    assert "identity" in types
    assert "goal" in types


def test_pipeline_fallback_to_episodic_when_gliner_fails():
    from plugins.memory.memory_pipeline import MemoryPipeline
    pipeline = MemoryPipeline()
    # Mock nlp_engine to fail
    pipeline.nlp_engine.process = lambda text: []
    res = pipeline.process("some random text")
    assert len(res) == 1
    assert res[0].memory_type == "episodic"


@pytest.mark.asyncio
async def test_crash_recovery_keeps_dedup_state(tmp_path):
    manager = make_manager(tmp_path)
    manager.memory_pipeline.nlp_engine.process = lambda text: [
        {"text": "short answers", "label": "preference_topic", "score": 0.92}
    ]
    first = await manager.write_memory("I always prefer short answers", user_id="u1")
    manager.store.close()

    recovered = make_manager(tmp_path)
    recovered.memory_pipeline.nlp_engine.process = lambda text: [
        {"text": "short answers", "label": "preference_topic", "score": 0.92}
    ]
    second = await recovered.write_memory("I always prefer short answers", user_id="u1")

    assert first.id == second.id
    assert len(recovered.list_recent_memory(user_id="u1")) == 1


def test_keyword_map_externalized_loading():
    from plugins.memory.memory_classifier import MemoryClassifier
    classifier = MemoryClassifier()
    assert "mentor" in classifier._keyword_map["identity"]
    assert "concise" in classifier._keyword_map["preference"]
    assert "deadline" in classifier._keyword_map["goal"]


def test_qwen_fallback_markdown_cleaning():
    from plugins.memory.qwen_fallback import QwenFallback
    fallback = QwenFallback()

    # Mock _generate to return markdown-wrapped JSON
    fallback._generate = lambda prompt: '```json\n{"memory_type": "preference", "importance": 0.6, "entities": ["AI"], "should_store": true}\n```'

    res = fallback.classify("I like AI")
    assert res["memory_type"] == "preference"
    assert res["importance"] == 0.6
    assert res["entities"] == ["AI"]
    assert res["should_store"] is True


@pytest.mark.asyncio
async def test_exact_cache_short_circuit_in_groq_manual_test():
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
        
    from examples.groq_manual_test import chat_turn, GroqClient
    from plugins.memory.models import HotPathResult
    from unittest.mock import AsyncMock, MagicMock
    
    # Mock MemoryManager
    mock_manager = MagicMock()
    mock_manager.write_memory = AsyncMock()
    # HotPathResult returning exact_cache
    mock_hot = HotPathResult(
        context_text="Cached Response Here",
        latency_ms=1.5,
        cache_hit=True,
        sources_used=["exact_cache"]
    )
    mock_manager.process_user_message = AsyncMock(return_value=mock_hot)
    
    # Mock GroqClient (should not be called)
    mock_groq = MagicMock(spec=GroqClient)
    mock_groq.is_configured.return_value = True
    mock_groq.chat = AsyncMock(side_effect=RuntimeError("Groq should not be called!"))
    
    reply, timings = await chat_turn(
        manager=mock_manager,
        groq=mock_groq,
        text="some query",
        session_id="s1",
        user_id="u1",
        use_llm=True
    )
    
    assert reply == "Cached Response Here"
    assert timings.groq_ms == 0.0
    mock_groq.chat.assert_not_called()
    mock_manager.write_memory.assert_not_called()
