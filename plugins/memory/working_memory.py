from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any


@dataclass
class WorkingEntry:
    key: str
    value: Any
    owner: str = "system"
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class WorkingMemory:
    """In-memory short-term context store.

    All operations are O(1) or O(N) with no I/O — safe for the hot path.
    """

    def __init__(self, default_ttl_seconds: int = 1800, max_turns: int = 6):
        self.default_ttl_seconds = default_ttl_seconds
        self.max_turns = max_turns
        self._entries: dict[str, WorkingEntry] = {}
        # Bounded deque: holds the last `max_turns` TurnRecord-like dicts
        self._turn_buffer: deque[dict[str, Any]] = deque(maxlen=max_turns)
        # Cached session summary artifacts (written by SessionCompressionEngine)
        self._session_summary: str = ""
        self._session_bullets: list[str] = []
        self._session_id: str | None = None

    # ------------------------------------------------------------------
    # Key/value store (existing interface, preserved)
    # ------------------------------------------------------------------

    def set(self, key: str, value: Any, ttl_seconds: int | None = None, owner: str = "system", metadata: dict | None = None) -> None:
        now = datetime.now(timezone.utc)
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        expires_at = now + timedelta(seconds=ttl) if ttl > 0 else None
        self._entries[key] = WorkingEntry(key, value, owner, now, now, expires_at, metadata or {})

    def get(self, key: str, default: Any = None) -> Any:
        self.expire()
        entry = self._entries.get(key)
        return entry.value if entry else default

    def update(self, key: str, value: Any) -> bool:
        self.expire()
        entry = self._entries.get(key)
        if not entry:
            return False
        entry.value = value
        entry.updated_at = datetime.now(timezone.utc)
        return True

    def delete(self, key: str) -> bool:
        return self._entries.pop(key, None) is not None

    def snapshot(self) -> dict[str, Any]:
        self.expire()
        return {key: entry.value for key, entry in self._entries.items()}

    def expire(self) -> int:
        now = datetime.now(timezone.utc)
        expired = [key for key, entry in self._entries.items() if entry.expires_at and entry.expires_at <= now]
        for key in expired:
            self._entries.pop(key, None)
        return len(expired)

    # ------------------------------------------------------------------
    # Turn buffer — bounded deque, hot-path safe
    # ------------------------------------------------------------------

    def push_turn(self, turn: dict[str, Any]) -> None:
        """Append a turn to the bounded deque. Oldest turns are evicted automatically."""
        self._turn_buffer.append(turn)

    def get_recent_turns(self) -> list[dict[str, Any]]:
        """Return recent turns in chronological order. O(N), N <= max_turns."""
        return list(self._turn_buffer)

    def clear_turns(self) -> None:
        self._turn_buffer.clear()

    # ------------------------------------------------------------------
    # Token estimation — char // 4, no LLM, no network
    # ------------------------------------------------------------------

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Fast token estimate. Uses char/4 heuristic — no dependencies."""
        return max(1, len(text) // 4)

    def estimate_turn_buffer_tokens(self) -> int:
        """Estimate total tokens for all turns in the buffer."""
        return sum(self.estimate_tokens(t.get("text", "")) for t in self._turn_buffer)

    def token_budget_exceeded(self, budget: int) -> bool:
        return self.estimate_turn_buffer_tokens() > budget

    # ------------------------------------------------------------------
    # Session summary cache — written by SessionCompressionEngine (async),
    # read on the hot path (sync, no I/O).
    # ------------------------------------------------------------------

    def set_session_summary(self, session_id: str, summary: str, bullets: list[str]) -> None:
        """Cache the latest session compression output. Called from background."""
        self._session_id = session_id
        self._session_summary = summary
        self._session_bullets = bullets

    def get_session_summary(self) -> str:
        """Return cached rolling summary paragraph. Returns '' if not yet compressed."""
        return self._session_summary

    def get_session_bullets(self) -> list[str]:
        """Return cached bullet context list. Returns [] if not yet compressed."""
        return list(self._session_bullets)

    def has_session_summary(self) -> bool:
        return bool(self._session_summary)


class SharedMemory:
    """Cross-agent blackboard for posting and reading task results.

    Workers post results here keyed by task_id.
    The main agent reads from here without blocking on worker completion.
    """

    def __init__(self, default_ttl_seconds: int = 3600):
        self.default_ttl_seconds = default_ttl_seconds
        self._working = WorkingMemory(default_ttl_seconds)
        # Latency tracking for diagnostics
        self._write_times: deque[float] = deque(maxlen=200)
        self._read_times: deque[float] = deque(maxlen=200)

    def post(self, key: str, value: Any, owner: str, ttl_seconds: int | None = None, metadata: dict | None = None) -> None:
        t0 = time.monotonic()
        self._working.set(key, value, ttl_seconds=ttl_seconds, owner=owner, metadata=metadata)
        self._write_times.append((time.monotonic() - t0) * 1000)

    def read(self, key: str, default: Any = None) -> Any:
        t0 = time.monotonic()
        result = self._working.get(key, default)
        self._read_times.append((time.monotonic() - t0) * 1000)
        return result

    def update(self, key: str, value: Any, owner: str | None = None) -> bool:
        return self._working.update(key, value if owner is None else {"owner": owner, "value": value})

    def delete(self, key: str) -> bool:
        return self._working.delete(key)

    def expire(self) -> int:
        return self._working.expire()

    def snapshot(self) -> dict[str, Any]:
        return self._working.snapshot()

    def latency_stats(self) -> dict[str, float]:
        def percentile(data: deque, p: float) -> float:
            if not data:
                return 0.0
            sorted_data = sorted(data)
            idx = int(len(sorted_data) * p / 100)
            return sorted_data[min(idx, len(sorted_data) - 1)]

        return {
            "write_p50_ms": percentile(self._write_times, 50),
            "write_p95_ms": percentile(self._write_times, 95),
            "read_p50_ms": percentile(self._read_times, 50),
            "read_p95_ms": percentile(self._read_times, 95),
        }
