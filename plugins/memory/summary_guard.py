from __future__ import annotations

import hashlib
import re
from typing import Any


class SummaryGuard:
    """Guards episodic database memories from duplicate session summaries."""

    def __init__(self, store: Any, vector_store: Any, embedding_engine: Any) -> None:
        self.store = store
        self.vector_store = vector_store
        self.embedding_engine = embedding_engine

    async def should_store(self, summary: str, user_id: str = "default") -> bool:
        """Returns True if the summary is unique and should be stored."""
        # Direct exact match check
        normalized_direct = " ".join(summary.lower().strip().split())
        try:
            row = self.store._connection.execute(
                "SELECT id FROM memories WHERE user_id=? AND (normalized_content=? OR content=?)",
                (user_id, normalized_direct, summary),
            ).fetchone()
            if row:
                return False
        except Exception:
            pass

        # Normalize
        normalized = " ".join(re.sub(r"[^\w\s]", "", summary.lower()).strip().split())
        if not normalized:
            return False

        # 1. Exact Hash Check
        summary_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        try:
            row = self.store._connection.execute(
                "SELECT id FROM memories WHERE user_id=? AND (metadata_json LIKE ? OR content LIKE ?)",
                (user_id, f"%{summary_hash}%", f"%{summary_hash}%"),
            ).fetchone()
            if row:
                return False
        except Exception:
            pass

        # 2. Semantic Similarity Check
        try:
            vector = await self.embedding_engine.embed(normalized)
            results = self.vector_store.search(vector, limit=10)
            for vec_id, similarity in results:
                if similarity >= 0.92:
                    memory_id = vec_id.split(":")[-1]
                    mem = self.store.get_memory(memory_id)
                    if mem and mem.user_id == user_id and ("session-summary" in mem.tags or mem.memory_type == "episodic"):
                        return False
        except Exception:
            pass

        return True
