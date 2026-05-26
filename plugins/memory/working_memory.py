from __future__ import annotations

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
    def __init__(self, default_ttl_seconds: int = 1800):
        self.default_ttl_seconds = default_ttl_seconds
        self._entries: dict[str, WorkingEntry] = {}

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


class SharedMemory:
    def __init__(self, default_ttl_seconds: int = 3600):
        self.default_ttl_seconds = default_ttl_seconds
        self._working = WorkingMemory(default_ttl_seconds)

    def post(self, key: str, value: Any, owner: str, ttl_seconds: int | None = None, metadata: dict | None = None) -> None:
        self._working.set(key, value, ttl_seconds=ttl_seconds, owner=owner, metadata=metadata)

    def read(self, key: str, default: Any = None) -> Any:
        return self._working.get(key, default)

    def update(self, key: str, value: Any, owner: str | None = None) -> bool:
        return self._working.update(key, value if owner is None else {"owner": owner, "value": value})

    def expire(self) -> int:
        return self._working.expire()

    def snapshot(self) -> dict[str, Any]:
        return self._working.snapshot()

