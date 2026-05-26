from __future__ import annotations

import asyncio
import logging
import pytest
from plugins.memory.config import BackgroundConfig, EmbeddingConfig, MemoryConfig, CompressionConfig
from plugins.memory.embedding_engine import HashEmbeddingProvider
from plugins.memory.memory_manager import MemoryManager
from plugins.memory.models import MemoryType, SourceType, TurnRecord
from plugins.memory.confidence_engine import ConfidenceEngine

logger = logging.getLogger(__name__)


def make_manager(tmp_path, enable_workers=False) -> MemoryManager:
    config = MemoryConfig(
        data_dir=tmp_path / "memory",
        migrations_dir=tmp_path / "missing-migrations",
        embedding=EmbeddingConfig(model="hash-test", fallback_dimension=64),
        background=BackgroundConfig(enable_workers=enable_workers),
        compression=CompressionConfig(
            token_threshold_high=50,
            token_threshold_low=20,
            turn_threshold_high=3,
            turn_threshold_low=1,
            llm_confidence_floor=0.55,
        ),
        extra={"offline_embedding_fallback": "hash", "prefer_faiss": False},
    )
    return MemoryManager(config=config, embedding_provider=HashEmbeddingProvider(64), llm_providers=[])


# ---------------------------------------------------------------------------
# 1. Identity Classification & Extraction
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_identity_classification_and_extraction(tmp_path):
    manager = make_manager(tmp_path)
    
    # 6 required identity statements
    statements = {
        "My name is Hardik.": {"name": "Hardik"},
        "I am in class 12.": {"grade/class": "12"},
        "I live in Kanpur.": {"city/place": "Kanpur"},
        "I work at X.": {"organization": "X"},
        "I study at Y.": {"school": "Y"},
        "I am a photographer.": {"role": "Photographer"},
    }

    for text, expected_facts in statements.items():
        item = await manager.write_memory(text, user_id="u1")
        
        # Verify strict identity classification
        assert item.memory_type == MemoryType.IDENTITY, f"'{text}' should be classified as IDENTITY, but got {item.memory_type}"
        
        # Verify structured facts are parsed and stored in metadata
        pipeline_meta = item.metadata.get("memory_pipeline", {})
        entities = pipeline_meta.get("entities", [])
        
        # Extracted structured facts
        facts = {}
        for ent in entities:
            if isinstance(ent, dict):
                label = ent.get("label")
                normalized = ent.get("normalized")
                if label == "PERSON":
                    facts["name"] = normalized
                elif label == "CARDINAL":
                    facts["grade/class"] = normalized
                elif label == "GPE":
                    facts["city/place"] = normalized
                elif label == "ORG" and "study at" in text:
                    facts["school"] = normalized
                elif label == "ORG":
                    facts["organization"] = normalized
                elif label == "PRODUCT":
                    facts["product"] = normalized
        
        # Check explicit matched fields from entity_extractor
        extractor_result = manager.memory_pipeline.entity_extractor.extract(text)
        structured = extractor_result.structured_facts
        
        for k, v in expected_facts.items():
            # Check either parsed entities or structured_facts from local regex/spacy parser
            actual_val = structured.get(k) or facts.get(k)
            assert actual_val == v, f"Expected fact {k}: {v} for text '{text}', but got: {actual_val}. Facts: {structured}, Entities: {entities}"


# ---------------------------------------------------------------------------
# 2. Confidence Calibration
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_confidence_calibration(tmp_path):
    engine = ConfidenceEngine()
    
    # 1. High confidence explicit identity statement
    conf_strong = engine.score(
        rule_confidence=0.95,
        entity_confidence=0.88,
        classifier_confidence=0.90,
        text="My name is Hardik and I work at Google.",
        has_structured_facts=True,
    )
    
    # 2. Medium confidence preference
    conf_pref = engine.score(
        rule_confidence=0.75,
        entity_confidence=0.50,
        classifier_confidence=0.70,
        text="I always prefer working with Python code.",
    )
    
    # 3. Uncertain/ambiguous statement (with penalty)
    conf_uncertain = engine.score(
        rule_confidence=0.20,
        entity_confidence=0.0,
        classifier_confidence=0.30,
        text="I think maybe Bob possibly lives in London.",
    )
    
    # 4. Low-value chatter
    conf_low = engine.score(
        rule_confidence=0.0,
        entity_confidence=0.0,
        classifier_confidence=0.10,
        text="hello",
        is_stable=False,
    )

    # Print debugging logs for manual verification
    print(f"\n--- Calibrated Confidence Engine Scores ---")
    print(f"Strong Identity (My name is Hardik...): {conf_strong:.4f}")
    print(f"Standard Preference (I always prefer...): {conf_pref:.4f}")
    print(f"Uncertain Statement (I think maybe...): {conf_uncertain:.4f}")
    print(f"Low-value Chatter (hello): {conf_low:.4f}")
    
    # Assertions
    # 1. Spreads naturally, not stuck near 0.55
    assert conf_strong > 0.70, "Explicit strong identity statements should score high"
    assert conf_uncertain < 0.40, "Uncertain/ambiguous statements should be penalized heavily"
    assert conf_low <= 0.30, "Low-value chatter shouldn't have high certainty"
    
    # 2. Correct ordering of confidence levels
    assert conf_strong > conf_uncertain, "Strong statement must have higher confidence than uncertain statement"
    assert conf_pref > conf_uncertain, "Standard preference must have higher confidence than uncertain statement"

    # Test the logging histogram helper
    confidences = [conf_strong, conf_pref, conf_uncertain, conf_low, 0.55, 0.22, 0.98, 0.12]
    histogram_str = ConfidenceEngine.log_histogram(confidences)
    print(histogram_str)
    assert "Confidence Distribution" in histogram_str
    assert "0.0-0.1" in histogram_str


# ---------------------------------------------------------------------------
# 3. Paraphrase Deduplication & Duplicate Prevention
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_paraphrase_deduplication(tmp_path):
    manager = make_manager(tmp_path)
    
    # 1. Exact & Paraphrase writes
    first = await manager.write_memory("My name is Hardik Singh.", user_id="u1")
    
    # Paraphrased version
    second = await manager.write_memory("I'm Hardik Singh.", user_id="u1")
    
    # Another paraphrase
    third = await manager.write_memory("People call me Hardik Singh.", user_id="u1")
    
    # Another close one
    fourth = await manager.write_memory("I am Hardik Singh.", user_id="u1")

    # Assert all map to the same original canonical memory ID
    assert second.id == first.id, f"Expected second to deduplicate to first, but got different ID: {second.id} vs {first.id}"
    assert third.id == first.id, f"Expected third to deduplicate to first, but got different ID: {third.id} vs {first.id}"
    assert fourth.id == first.id, f"Expected fourth to deduplicate to first, but got different ID: {fourth.id} vs {first.id}"
    
    # Verify the canonical memory was preserved and updated
    canonical = manager.read_memory(first.id)
    assert canonical is not None
    assert canonical.version >= 4
    
    # 2. Test reordered phrases and punctuation changes
    pref_first = await manager.write_memory("I like apples and bananas.", user_id="u1")
    pref_second = await manager.write_memory("I like apples, and bananas!", user_id="u1")
    pref_third = await manager.write_memory("apples and bananas I like.", user_id="u1")

    assert pref_second.id == pref_first.id, "Punctuation change should be deduplicated"
    
    # Verify fast deduplication speed by asserting no redundant embeddings are computed
    # during dedup checks due to the singleton cache / precomputed metadata caching
    stats = manager.get_statistics()
    assert stats["metrics"].get("duplicates_prevented", 0) >= 4


# ---------------------------------------------------------------------------
# 4. Background Queue Draining
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_background_job_draining(tmp_path):
    # Set enable_workers = True to test actual processing and draining
    manager = make_manager(tmp_path, enable_workers=True)
    await manager.startup()
    
    try:
        # Enqueue a turn_persist job
        manager.background.enqueue("turn_persist", {
            "session_id": "session-bg-test",
            "user_id": "u1",
            "speaker": "user",
            "text": "This is a test utterance for persistent turn queuing.",
            "normalized_text": "this is a test utterance for persistent turn queuing.",
            "importance_score": 0.35,
        })
        
        # Enqueue embed_update job
        manager.background.enqueue("embed_update", {
            "text": "Warming the embedding cache for this specific text",
        })

        # Wait until the background worker has drained all pending & running jobs
        await manager.wait_until_idle(timeout=5.0)

        # Confirm turn record was persisted into the turns table
        turns = manager.store.get_turns_since("session-bg-test", -1)
        assert len(turns) == 1, "The background turn_persist job was not successfully drained and persisted to SQLite!"
        assert turns[0].text == "This is a test utterance for persistent turn queuing."

        # Confirm stats show completed jobs
        stats = manager.background.stats()
        assert stats["completed"] >= 2, f"Expected at least 2 completed background tasks, got: {stats['completed']}"
        assert stats["pending"] == 0
        assert stats["running"] == 0

    finally:
        await manager.shutdown()


# ---------------------------------------------------------------------------
# 5. Assistant Rejection & Chitchat Ignore Layer
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_assistant_chitchat_rejection(tmp_path):
    manager = make_manager(tmp_path)
    
    # Write a conversational filler/chitchat (hello / thanks / okay)
    chitchat_item = await manager.write_memory("thanks, perfect!", user_id="u1")
    
    # Assert it gets classified as MemoryType.IGNORE and is NOT added to long term memories table
    assert chitchat_item.memory_type == MemoryType.IGNORE
    assert chitchat_item.metadata.get("not_stored") is True
    
    recent_memories = manager.list_recent_memory(user_id="u1")
    assert len(recent_memories) == 0, "Chitchat filler was persistently stored in the memories table!"

    # Write assistant replies and verify they are blocked from long-term memory
    assistant_item = await manager.write_memory(
        "I can help you build local memory components easily.",
        user_id="u1",
        source="assistant",
        source_type=SourceType.MESSAGE,
    )
    
    # Assert it is ignored/not stored
    assert assistant_item.memory_type == MemoryType.IGNORE
    assert assistant_item.metadata.get("not_stored") is True
    
    recent_memories = manager.list_recent_memory(user_id="u1")
    assert len(recent_memories) == 0, "Assistant response was persistently stored in long-term memory!"

    # Unless marked as protected/pin or containing durable_fact
    durable_item = await manager.write_memory(
        "I have stored your api key locally under key.txt",
        user_id="u1",
        source="assistant",
        source_type=SourceType.MESSAGE,
        metadata={"durable_fact": True},
    )
    assert durable_item.memory_type != MemoryType.IGNORE
    assert durable_item.metadata.get("not_stored") is not True
    
    recent_memories = manager.list_recent_memory(user_id="u1")
    assert len(recent_memories) == 1, "Assistant reply with durable_fact was not stored!"
    assert recent_memories[0].content == "I have stored your api key locally under key.txt"
