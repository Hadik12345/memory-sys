from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class EmbeddingConfig:
    provider: str = "ollama"
    ollama_endpoint: str = "http://localhost:11434"
    model: str = "nomic-embed-text"
    timeout_seconds: float = 20.0
    retries: int = 2
    batch_size: int = 16
    cache_size: int = 10000
    fallback_dimension: int = 384
    warmup_text: str = "memory engine warmup"


@dataclass(slots=True)
class LLMProviderConfig:
    name: str
    endpoint: str
    api_key_env: str
    default_model: str
    timeout_seconds: float = 45.0
    max_retries: int = 2
    enabled: bool = True


@dataclass(slots=True)
class RetrievalConfig:
    top_k: int = 12
    similarity_weight: float = 0.46
    recency_weight: float = 0.14
    importance_weight: float = 0.16
    frequency_weight: float = 0.08
    confidence_weight: float = 0.10
    contextual_weight: float = 0.06
    semantic_cache_threshold: float = 0.92


@dataclass(slots=True)
class RetentionConfig:
    default_half_life_days: float = 45.0
    protected_half_life_days: float = 3650.0
    min_retention_score: float = 0.05
    prune_below_score: float = 0.02


@dataclass(slots=True)
class BackgroundConfig:
    embedding_workers: int = 1
    consolidation_interval_seconds: float = 300.0
    decay_interval_seconds: float = 900.0
    cache_cleanup_interval_seconds: float = 600.0
    backup_interval_seconds: float = 3600.0
    enable_workers: bool = True


@dataclass(slots=True)
class CompressionConfig:
    """Controls when and how session compression is triggered.

    Hysteresis rule: compress when token_estimate > token_threshold_high,
    but do not compress again until it falls below token_threshold_low.
    Same pattern applies to turn thresholds.
    """

    # Token-count thresholds (high watermark triggers, low watermark is hysteresis floor)
    token_threshold_high: int = 1600
    token_threshold_low: int = 900

    # Turn-count thresholds
    turn_threshold_high: int = 10
    turn_threshold_low: int = 4

    # Time-based threshold: compress after this many seconds of inactivity
    idle_seconds: float = 180.0

    # Importance spike: compress if any turn has importance >= this value
    importance_threshold: float = 0.75

    # Topic shift: compress if cosine distance between topic embeddings >= this
    topic_shift_threshold: float = 0.45

    # Output limits
    max_summary_chars: int = 600
    max_bullets: int = 8
    max_unresolved: int = 6
    max_actions: int = 6

    # LLM gating: only call LLM if rule/extractive confidence < this floor
    llm_confidence_floor: float = 0.55


@dataclass(slots=True)
class PromptBudgetConfig:
    """Hard token budgets for each section injected into the main LLM prompt.

    Estimates use char // 4 (no tokenizer dependency).
    Total injected context must not exceed max_total_tokens.
    """

    max_total_tokens: int = 1800        # absolute ceiling for injected context
    summary_token_budget: int = 150     # rolling session paragraph
    bullets_token_budget: int = 200     # bullet list
    memories_token_budget: int = 800    # retrieved long-term memories
    entities_token_budget: int = 150    # entity snapshot
    unresolved_token_budget: int = 100  # open questions / unresolved items
    reserve_tokens: int = 400           # headroom for system prompt + user message


@dataclass(slots=True)
class AgentConfig:
    """Controls multi-agent routing and worker behaviour."""

    max_workers: int = 4
    task_queue_size: int = 128
    worker_timeout_seconds: float = 30.0
    blackboard_ttl_seconds: int = 3600


@dataclass(slots=True)
class MemoryConfig:
    data_dir: Path = Path("data/memory")
    sqlite_path: Path | None = None
    vector_path: Path | None = None
    migrations_dir: Path = Path("migrations")
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    retention: RetentionConfig = field(default_factory=RetentionConfig)
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    prompt_budget: PromptBudgetConfig = field(default_factory=PromptBudgetConfig)
    agents: AgentConfig = field(default_factory=AgentConfig)
    llm_providers: list[LLMProviderConfig] = field(default_factory=lambda: [
        LLMProviderConfig("gemini", "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", "GEMINI_API_KEY", "gemini-1.5-flash"),
        LLMProviderConfig("groq", "https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", "llama-3.1-8b-instant"),
        LLMProviderConfig("openrouter", "https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY", "meta-llama/llama-3.1-8b-instruct:free"),
        LLMProviderConfig("deepseek", "https://api.deepseek.com/chat/completions", "DEEPSEEK_API_KEY", "deepseek-chat"),
        LLMProviderConfig("together", "https://api.together.xyz/v1/chat/completions", "TOGETHER_API_KEY", "meta-llama/Llama-3.3-70B-Instruct-Turbo-Free"),
    ])
    extra: dict[str, Any] = field(default_factory=dict)

    def resolved_sqlite_path(self) -> Path:
        return self.sqlite_path or self.data_dir / "memory.sqlite3"

    def resolved_vector_path(self) -> Path:
        return self.vector_path or self.data_dir / "vectors"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_vector_path().mkdir(parents=True, exist_ok=True)


MEMORY_FLAGS = {
    "identity_merge": True,
    "quality_gate": True,
    "fuzzy_ignore": True,
    "summary_dedup": True,
    "debug_pipeline": False,
    "fragment_reject": True
}

