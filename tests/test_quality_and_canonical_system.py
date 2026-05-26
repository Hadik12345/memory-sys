import asyncio
import logging
import pytest
from pathlib import Path
from plugins.memory.config import MemoryConfig, EmbeddingConfig, BackgroundConfig, CompressionConfig
from plugins.memory.embedding_engine import HashEmbeddingProvider
from plugins.memory.memory_manager import MemoryManager
from plugins.memory.models import MemoryType, SourceType
from plugins.memory.config import MEMORY_FLAGS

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

@pytest.mark.asyncio
async def test_quality_and_canonical_system(tmp_path):
    manager = make_manager(tmp_path)
    
    # 1. Identity Name Consolidation
    first = await manager.write_memory("My name is Hardik.", user_id="u1")
    second = await manager.write_memory("My name is Hardik Singh.", user_id="u1")
    
    assert second.id == first.id, "Expected second identity write to consolidate into first"
    canonical = manager.read_memory(first.id)
    assert canonical.structured_data.get("first") == "Hardik"
    assert canonical.structured_data.get("last") == "Singh"
    assert canonical.structured_data.get("full") == "Hardik Singh"

    # 2. Fuzzy Ignore filter
    fuzzy_ignore_item = await manager.write_memory("heloo!!", user_id="u1")
    assert fuzzy_ignore_item.memory_type == MemoryType.IGNORE
    assert fuzzy_ignore_item.metadata.get("not_stored") is True

    # 3. Canonical Preference Reinforcement
    pref_first = await manager.write_memory("I really like photography.", user_id="u1")
    pref_second = await manager.write_memory("I like taking photos.", user_id="u1")
    
    assert pref_second.id == pref_first.id, "Expected preference write to consolidate/reinforce"
    canonical_pref = manager.read_memory(pref_first.id)
    assert canonical_pref.identity_key == "interest.photography"
    assert canonical_pref.metadata.get("reinforcement") == 2

    # 4. Short Fragment Rejection
    fragment_item = await manager.write_memory("I'm H", user_id="u1")
    assert fragment_item.memory_type == MemoryType.IGNORE
    assert fragment_item.metadata.get("not_stored") is True

    # 5. Summary Guard Prevention
    summary_text = "This is a rolling session summary of conversation."
    sum_first = await manager.write_memory(summary_text, user_id="u1", tags=["session-summary"])
    assert sum_first.metadata.get("not_stored") is not True
    
    sum_second = await manager.write_memory(summary_text, user_id="u1", tags=["session-summary"])
    assert sum_second.memory_type == MemoryType.IGNORE
    assert sum_second.metadata.get("not_stored") is True
