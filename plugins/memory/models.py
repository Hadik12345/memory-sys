from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import uuid4


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def dt_to_iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def dt_from_iso(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


class MemoryType(StrEnum):
    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    PREFERENCE = "preference"
    SHARED = "shared"
    CACHE = "semantic_cache"


class SourceType(StrEnum):
    MESSAGE = "message"
    EVENT = "event"
    TOOL = "tool"
    SYSTEM = "system"
    IMPORT = "import"
    CONSOLIDATION = "consolidation"


@dataclass
class MemoryItem:
    content: str
    memory_type: MemoryType
    id: str = field(default_factory=lambda: str(uuid4()))
    normalized_content: str = ""
    summary: str = ""
    embedding_vector_id: str | None = None
    source: str = ""
    source_type: str = SourceType.MESSAGE
    user_id: str = "default"
    session_id: str | None = None
    thread_id: str | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    last_accessed: datetime | None = None
    access_count: int = 0
    importance_score: float = 0.5
    confidence_score: float = 0.7
    retention_score: float = 1.0
    decay_rate: float = 1.0
    entities: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    topic: str | None = None
    intent: str | None = None
    sentiment: str | None = None
    emotion: str | None = None
    version: int = 1
    parent_id: str | None = None
    supersedes_id: str | None = None
    canonical: bool = False
    protected: bool = False
    expires_at: datetime | None = None
    retrieval_history: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    tool_context: dict[str, Any] = field(default_factory=dict)
    provenance: list[dict[str, Any]] = field(default_factory=list)
    safety_flags: list[str] = field(default_factory=list)
    deleted_at: datetime | None = None
    archived: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.memory_type, MemoryType):
            self.memory_type = MemoryType(self.memory_type)
        if not self.normalized_content:
            self.normalized_content = " ".join(self.content.lower().split())
        if not self.summary:
            self.summary = self.content[:500]

    def to_record(self) -> dict[str, Any]:
        data = asdict(self)
        data["memory_type"] = str(self.memory_type)
        for key in ("created_at", "updated_at", "last_accessed", "expires_at", "deleted_at"):
            data[key] = dt_to_iso(data[key])
        return data

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "MemoryItem":
        data = dict(record)
        for key in ("created_at", "updated_at", "last_accessed", "expires_at", "deleted_at"):
            data[key] = dt_from_iso(data.get(key))
        return cls(**data)


@dataclass(slots=True)
class SearchResult:
    item: MemoryItem
    final_score: float
    similarity: float = 0.0
    recency_score: float = 0.0
    importance_score: float = 0.0
    frequency_score: float = 0.0
    confidence_score: float = 0.0
    contextual_score: float = 0.0
    reason: str = ""


@dataclass(slots=True)
class EntityProfile:
    entity: str
    facts: list[MemoryItem]
    episodes: list[MemoryItem]
    preferences: list[MemoryItem]
    last_seen: datetime | None
    confidence: float


@dataclass(slots=True)
class PreferenceProfile:
    user_id: str
    confirmed: list[MemoryItem]
    inferred: list[MemoryItem]
    communication_style: list[str]
    recurring_interests: list[str]

