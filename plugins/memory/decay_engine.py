from __future__ import annotations

import math
from datetime import datetime, timezone

from .config import RetentionConfig
from .models import MemoryItem
from .storage import SQLiteMemoryStore


class DecayEngine:
    def __init__(self, store: SQLiteMemoryStore, config: RetentionConfig):
        self.store = store
        self.config = config

    def calculate_retention(self, item: MemoryItem, now: datetime | None = None) -> float:
        if item.protected:
            return 1.0
        now = now or datetime.now(timezone.utc)
        age_days = max((now - item.created_at).total_seconds() / 86400, 0.0)
        half_life = self.config.protected_half_life_days if item.protected else self.config.default_half_life_days
        importance_multiplier = 0.5 + max(item.importance_score, 0.0)
        confidence_multiplier = 0.75 + max(item.confidence_score, 0.0) / 2
        access_multiplier = 1.0 + math.log1p(item.access_count) / 4
        effective_half_life = half_life * importance_multiplier * confidence_multiplier * access_multiplier / max(item.decay_rate, 0.01)
        retention = math.exp(-math.log(2) * age_days / effective_half_life)
        return max(0.0, min(1.0, retention))

    def reinforce(self, item: MemoryItem, amount: float = 0.08) -> MemoryItem:
        item.importance_score = min(1.0, item.importance_score + amount)
        item.retention_score = min(1.0, item.retention_score + amount)
        item.access_count += 1
        return self.store.upsert_memory(item)

    def run_decay(self, limit: int = 1000) -> dict[str, int]:
        candidates = self.store.query(limit=limit)
        updated = 0
        archived = 0
        pruned = 0
        for item in candidates:
            retention = self.calculate_retention(item)
            item.retention_score = retention
            if not item.protected and retention < self.config.prune_below_score:
                self.store.soft_delete(item.id)
                pruned += 1
                continue
            if not item.protected and retention < self.config.min_retention_score:
                item.archived = True
                archived += 1
            self.store.upsert_memory(item)
            updated += 1
        self.store.increment_metric("decay_runs")
        self.store.increment_metric("decay_updated", updated)
        return {"updated": updated, "archived": archived, "pruned": pruned}

