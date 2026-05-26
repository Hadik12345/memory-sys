from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .storage import SQLiteMemoryStore


class MetricsTracker:
    """Helper class to track and persist memory quality metrics."""

    def __init__(self, store: SQLiteMemoryStore) -> None:
        self.store = store

    def increment(self, key: str, amount: float = 1.0) -> None:
        """Atomically increment a metric key in SQLite storage."""
        self.store.increment_metric(key, amount)


def increment_metric(store: SQLiteMemoryStore, key: str, amount: float = 1.0) -> None:
    """Convenience utility function to increment a metric key."""
    store.increment_metric(key, amount)
