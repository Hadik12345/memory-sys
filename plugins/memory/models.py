from __future__ import annotations

import hashlib
import json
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
    IDENTITY = "identity"
    PROCEDURAL = "procedural"
    PREFERENCE = "preference"
    GOAL = "goal"
    TEMPORARY = "temporary"
    IGNORE = "ignore"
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
    normalized_content_hash: str = ""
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
    identity_key: str | None = None
    structured_data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        import hashlib
        if not isinstance(self.memory_type, MemoryType):
            self.memory_type = MemoryType(self.memory_type)
        if not self.normalized_content:
            self.normalized_content = " ".join(self.content.lower().split())
        if not self.normalized_content_hash:
            self.normalized_content_hash = hashlib.sha256(self.normalized_content.encode("utf-8")).hexdigest()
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



# ---------------------------------------------------------------------------
# Session / Turn / Task records — used by the session compression layer,
# hot path, and multi-agent router.
# ---------------------------------------------------------------------------


class EmbeddingStatus(StrEnum):
    PENDING = "pending"
    DONE = "done"
    FAILED = "failed"


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class AgentType(StrEnum):
    MEMORY = "memory"
    SUMMARIZATION = "summarization"
    CONSOLIDATION = "consolidation"
    REFLECTION = "reflection"
    MAINTENANCE = "maintenance"


@dataclass
class SessionRecord:
    """Live session state managed by the session compression layer."""

    session_id: str
    user_id: str = "default"
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    # Compression artifacts — what gets sent to the LLM
    rolling_summary: str = ""          # ≤ 600 chars, one compact paragraph
    bullet_context: list[str] = field(default_factory=list)   # ≤ 8 bullets
    unresolved_items: list[str] = field(default_factory=list)
    action_items: list[str] = field(default_factory=list)
    current_topic: str | None = None
    # Checkpoint tracking — enables safe incremental compression
    compression_version: int = 0
    checkpoint_hash: str = ""          # sha256 of compressed turn id range
    last_compressed_turn: int = 0      # turn index (not turn_id)
    token_estimate: int = 0            # fast char/4 estimate of session tokens

    def compute_checkpoint_hash(self, turn_ids: list[str]) -> str:
        raw = json.dumps(sorted(turn_ids)).encode()
        return hashlib.sha256(raw).hexdigest()[:16]

    def to_record(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "created_at": dt_to_iso(self.created_at),
            "updated_at": dt_to_iso(self.updated_at),
            "rolling_summary": self.rolling_summary,
            "bullet_context_json": json.dumps(self.bullet_context),
            "unresolved_items_json": json.dumps(self.unresolved_items),
            "action_items_json": json.dumps(self.action_items),
            "current_topic": self.current_topic,
            "compression_version": self.compression_version,
            "checkpoint_hash": self.checkpoint_hash,
            "last_compressed_turn": self.last_compressed_turn,
            "token_estimate": self.token_estimate,
        }

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "SessionRecord":
        data = dict(record)
        data["bullet_context"] = json.loads(data.pop("bullet_context_json", "[]") or "[]")
        data["unresolved_items"] = json.loads(data.pop("unresolved_items_json", "[]") or "[]")
        data["action_items"] = json.loads(data.pop("action_items_json", "[]") or "[]")
        data["created_at"] = dt_from_iso(data.get("created_at"))
        data["updated_at"] = dt_from_iso(data.get("updated_at"))
        return cls(**data)


@dataclass
class TurnRecord:
    """A single user or assistant turn within a session."""

    session_id: str
    speaker: str                        # "user" | "assistant" | "system"
    text: str
    turn_id: str = field(default_factory=lambda: str(uuid4()))
    normalized_text: str = ""
    token_count: int = 0                # fast char/4 estimate
    embedding_status: str = EmbeddingStatus.PENDING
    importance_score: float = 0.5
    turn_index: int = 0                 # position within session, 0-based
    timestamp: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        if not self.normalized_text:
            self.normalized_text = " ".join(self.text.lower().split())
        if not self.token_count:
            self.token_count = max(1, len(self.text) // 4)

    def to_record(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "session_id": self.session_id,
            "speaker": self.speaker,
            "text": self.text,
            "normalized_text": self.normalized_text,
            "token_count": self.token_count,
            "embedding_status": self.embedding_status,
            "importance_score": self.importance_score,
            "turn_index": self.turn_index,
            "timestamp": dt_to_iso(self.timestamp),
        }

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "TurnRecord":
        data = dict(record)
        data["timestamp"] = dt_from_iso(data.get("timestamp"))
        return cls(**data)


@dataclass
class TaskRecord:
    """A unit of work delegated to a specialist worker agent."""

    agent_type: str
    input_data: dict[str, Any] = field(default_factory=dict)
    task_id: str = field(default_factory=lambda: str(uuid4()))
    status: str = TaskStatus.PENDING
    output_data: dict[str, Any] | None = None
    priority: int = 2                   # 1 = highest
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    error: str | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "agent_type": self.agent_type,
            "status": self.status,
            "input_json": json.dumps(self.input_data),
            "output_json": json.dumps(self.output_data) if self.output_data is not None else None,
            "priority": self.priority,
            "created_at": dt_to_iso(self.created_at),
            "updated_at": dt_to_iso(self.updated_at),
            "error": self.error,
        }

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "TaskRecord":
        data = dict(record)
        data["input_data"] = json.loads(data.pop("input_json", "{}") or "{}")
        raw_out = data.pop("output_json", None)
        data["output_data"] = json.loads(raw_out) if raw_out else None
        data["created_at"] = dt_from_iso(data.get("created_at"))
        data["updated_at"] = dt_from_iso(data.get("updated_at"))
        return cls(**data)


@dataclass
class CompressionOutput:
    """Result produced by SessionCompressionEngine after a compression pass."""

    session_id: str
    summary_paragraph: str
    bullets: list[str]
    unresolved: list[str]
    actions: list[str]
    entities: list[str]
    preferences: list[str]
    confidence: float
    source_turn_range: tuple[int, int]
    checkpoint_hash: str
    compression_version: int
    llm_used: bool = False


@dataclass
class HotPathResult:
    """The result returned by MemoryRouter.process_message on the live path."""

    context_text: str
    latency_ms: float
    cache_hit: bool = False
    sources_used: list[str] = field(default_factory=list)
    tokens_used: int = 0
    tokens_budget: int = 1800
