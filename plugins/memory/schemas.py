from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

AllowedMemoryType = Literal[
    "identity",
    "preference",
    "episodic",
    "procedural",
    "working",
    "goal",
    "temporary",
    "ignore",
]

ALLOWED_MEMORY_TYPES = {
    "identity",
    "preference",
    "episodic",
    "procedural",
    "working",
    "goal",
    "temporary",
    "ignore",
}


try:
    from pydantic import BaseModel, Field, field_validator

    class MemoryCandidate(BaseModel):
        content: str
        memory_type: AllowedMemoryType
        importance: float = Field(ge=0.0, le=1.0)
        confidence: float = Field(ge=0.0, le=1.0)
        entities: list[Any] = Field(default_factory=list)
        keywords: list[str] = Field(default_factory=list)
        should_store: bool
        source: str
        embedding: list[float] | None = None
        duplicate_of: str | None = None
        identity_key: str | None = None
        structured_data: dict[str, Any] = Field(default_factory=dict)

        @field_validator("memory_type")
        @classmethod
        def _validate_memory_type(cls, value: str) -> str:
            if value not in ALLOWED_MEMORY_TYPES:
                raise ValueError(f"Unsupported memory_type: {value}")
            return value

        @field_validator("importance", "confidence")
        @classmethod
        def _clamp_score(cls, value: float) -> float:
            return max(0.0, min(1.0, float(value)))

except Exception:

    @dataclass
    class MemoryCandidate:  # type: ignore[no-redef]
        content: str
        memory_type: str
        importance: float
        confidence: float
        entities: list[Any] = field(default_factory=list)
        keywords: list[str] = field(default_factory=list)
        should_store: bool = True
        source: str = "local"
        embedding: list[float] | None = None
        duplicate_of: str | None = None
        identity_key: str | None = None
        structured_data: dict[str, Any] = field(default_factory=dict)

        def __post_init__(self) -> None:
            if self.memory_type not in ALLOWED_MEMORY_TYPES:
                raise ValueError(f"Unsupported memory_type: {self.memory_type}")
            self.importance = max(0.0, min(1.0, float(self.importance)))
            self.confidence = max(0.0, min(1.0, float(self.confidence)))

        def model_dump(self) -> dict[str, Any]:
            return {
                "content": self.content,
                "memory_type": self.memory_type,
                "importance": self.importance,
                "confidence": self.confidence,
                "entities": self.entities,
                "keywords": self.keywords,
                "should_store": self.should_store,
                "source": self.source,
                "embedding": self.embedding,
                "duplicate_of": self.duplicate_of,
                "identity_key": self.identity_key,
                "structured_data": self.structured_data,
            }


@dataclass(slots=True)
class RuleResult:
    memory_type: str = "ignore"
    confidence: float = 0.0
    keywords: list[str] = field(default_factory=list)
    matched_rule: str | None = None


@dataclass(slots=True)
class ClassificationResult:
    memory_type: str
    confidence: float
    keywords: list[str] = field(default_factory=list)
    source: str = "classifier"


@dataclass(slots=True)
class EntityExtractionResult:
    entities: list[dict[str, str]] = field(default_factory=list)
    structured_facts: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    source: str = "spacy"
    identity_key: str | None = None
    structured_data: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DedupResult:
    duplicate_of: str | None = None
    similarity: float = 0.0
    method: str = "none"


@dataclass(slots=True)
class PipelineMetricsSnapshot:
    messages_processed: int
    rule_hits: int
    qwen_calls: int
    qwen_percentage: float
    average_latency_ms: float
    duplicates_prevented: int
    memory_type_distribution: dict[str, int]
