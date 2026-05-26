# Memory System — Multi-Agent Local-First Memory for AI Applications

A production-oriented, **local-first**, multi-agent memory subsystem for AI applications. The core design goal is **LLM minimisation**: the live response path never waits on a language model, embeddings, or memory consolidation. Everything non-essential runs asynchronously in a priority-aware background queue.

---

## Features at a Glance

| Feature | Implementation |
|---|---|
| **Strict 5-step hot path** | Exact cache → Working memory → Local embed → Vector search → Pack context |
| **Jarvis Memory Pipeline** | spaCy facts → MiniLM embed → rule+classifier type → RapidFuzz dedup → Qwen fallback |
| **Hard prompt budget** | `PromptBudgetController` — per-section token limits, never expands |
| **Session compression** | 4-tier: rule → extractive → merge → LLM (only if confidence < floor) |
| **Background job queue** | 5-priority SQLite-backed, idempotent, restart-safe |
| **Multi-agent routing** | `AgentRouter` + 5 specialist workers, 3-method main-agent interface |
| **Incremental compression** | Checkpoint hash deduplication — never re-compresses the same turn range |
| **Memory layers** | Working, Episodic, Semantic, Procedural, Preference, Shared, Semantic Cache |
| **Vector storage** | NumPy cosine store (zero deps) or FAISS (optional) |
| **Embeddings** | Ollama `nomic-embed-text` with deterministic hash fallback |
| **LLM providers** | Groq, Gemini, DeepSeek, OpenRouter, Together — with offline fallback |
| **No-LLM mode** | All memory read/write/search/decay works fully offline |

---

## Quick Start

### 1. Install

```powershell
python -m venv venv
.\venv\Scripts\pip install -e .[dev]
```

### 2. Configure

```powershell
Copy-Item .env.example .env
# Open .env and set your GROQ_API_KEY
```

### 3. Run the manual test chatbot (with Groq)

```powershell
# Hash embeddings (no Ollama required) — fastest way to test Groq integration
python examples\groq_manual_test.py --hash-embeddings

# With Ollama embeddings (production-like)
ollama pull nomic-embed-text
python examples\groq_manual_test.py

# Benchmark mode (5 fixed prompts, reports per-step latency)
python examples\groq_manual_test.py --benchmark --hash-embeddings

# Fully offline — no Groq, no Ollama
python examples\groq_manual_test.py --hash-embeddings --no-llm
```

### 4. Run the test suite

```powershell
python -m pytest -q
```

---

## Architecture Overview

```
User message arrives
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  HOT PATH  (live, never blocks)                          │
│  1. exact_cache      → return cached reply if hash match │
│  2. working_memory   → attach session summary + bullets  │
│  3. embed_locally    → hash or Ollama (< 20 ms typical)  │
│  4. vector_search    → top-K cosine or FAISS             │
│  5. pack_context     → PromptBudgetController enforces   │
│                        hard token limits per section     │
└──────────────────┬───────────────────────────────────────┘
                   │ returns HotPathResult (context + budget)
                   ▼
            Main LLM called by host app
                   │
                   ▼
┌──────────────────────────────────────────────────────────┐
│  ASYNC BACKGROUND (never on the live path)               │
│  P1  turn_persist, embed_update, session_compress        │
│  P2  consolidate                                         │
│  P3  decay                                               │
│  P4  cache_cleanup                                       │
│  P5  backup                                              │
└──────────────────────────────────────────────────────────┘
```

See [`docs/architecture.md`](docs/architecture.md) for detailed component diagrams.

---

## Primary API

```python
from plugins.memory import MemoryManager

manager = MemoryManager()
await manager.startup()

# ── Session management ────────────────────────────────────
session = manager.on_session_start("session-001", user_id="alice")

# ── Hot path (use this in your agent's message handler) ───
result = await manager.process_user_message(
    text="What is the status of Project Atlas?",
    session_id="session-001",
    user_id="alice",
)
# result.context_text  → inject into your LLM system prompt
# result.latency_ms    → hot path timing (target < 80 ms)
# result.tokens_budget → remaining token headroom

# Cache the LLM's reply for future exact-cache hits
manager.cache_llm_response("What is the status of Project Atlas?", llm_reply)

# ── Direct memory CRUD ────────────────────────────────────
item = await manager.write_memory(
    "Project Atlas is in Phase 3.",
    user_id="alice",
    session_id="session-001",
    tags=["project", "atlas"],
    pin=True,
)

results = await manager.search_memory("Project Atlas status", user_id="alice", top_k=5)

# ── Agent delegation (non-blocking) ───────────────────────
task_id = await manager.agent_router.delegate_task(
    "consolidate", {"user_id": "alice"}, priority=2
)
result = manager.agent_router.poll_task(task_id)  # None if not yet done

await manager.shutdown()
```

See [`docs/api.md`](docs/api.md) for the full method reference.

---

## Configuration

All thresholds are in [`memory_config.yaml`](memory_config.yaml) — edit without touching code:

```yaml
compression:
  token_threshold_high: 1600   # compress when session exceeds this
  token_threshold_low:  900    # hysteresis floor
  llm_confidence_floor: 0.55   # use LLM only below this

prompt_budget:
  max_total_tokens:     1800
  summary_token_budget: 150
  memories_token_budget: 800

agents:
  worker_timeout_seconds: 30.0
  max_workers: 4
```

---

## Documentation

| Doc | What it covers |
|-----|----------------|
| [`docs/memory_pipeline.md`](docs/memory_pipeline.md) | **[NEW]** Jarvis Memory Pipeline (Rule, spaCy, MiniLM, Dedup, Qwen fallback) |
| [`docs/architecture.md`](docs/architecture.md) | Hot path, compression tiers, agent router, background queue |
| [`docs/api.md`](docs/api.md) | Full method reference with parameter tables |
| [`docs/setup.md`](docs/setup.md) | Install, Ollama, cloud provider keys |
| [`docs/hot_path.md`](docs/hot_path.md) | 5-step strict hot path design and latency targets |
| [`docs/session_compression.md`](docs/session_compression.md) | 4-tier compression, checkpoints, hysteresis |
| [`docs/agent_router.md`](docs/agent_router.md) | Multi-agent contracts, worker boundaries, blackboard |
| [`docs/prompt_budget.md`](docs/prompt_budget.md) | Token budget controller, per-section limits |
| [`docs/retrieval.md`](docs/retrieval.md) | Multi-factor retrieval scoring formula |
| [`docs/consolidation.md`](docs/consolidation.md) | Memory promotion and deduplication |
| [`docs/decay.md`](docs/decay.md) | Retention scoring and pruning |
| [`docs/storage.md`](docs/storage.md) | SQLite schema, WAL, vector store backends |
| [`docs/plugin_guide.md`](docs/plugin_guide.md) | Lifecycle hooks, tool registration |

---

## Project Layout

```
memory sys/
├── plugins/memory/
│   ├── memory_manager.py       ← Main entry point
│   ├── memory_pipeline.py      ← Jarvis NLP memory pipeline
│   ├── memory_classifier.py    ← Local rule + keyword-based type classifier
│   ├── entity_extractor.py     ← spaCy + regex named entity parser
│   ├── importance_engine.py    ← Local importance scoring formula
│   ├── confidence_engine.py    ← Weighted multi-signal confidence metric
│   ├── dedup_engine.py         ← RapidFuzz + MiniLM semantic deduplication
│   ├── qwen_fallback.py        ← Local Ollama qwen2.5:0.5b last-resort fallback
│   ├── schemas.py              ← MemoryCandidate Pydantic / Dataclass schemas
│   ├── memory_router.py        ← Strict 5-step hot path
│   ├── agent_router.py         ← Multi-agent controller + 5 workers
│   ├── session_compression.py  ← 4-tier background compressor
│   ├── prompt_budget.py        ← Hard token budget enforcement
│   ├── working_memory.py       ← Turn buffer + session cache
│   ├── background.py           ← 5-priority job queue (SQLite-backed)
│   ├── storage.py              ← SQLite store + WAL
│   ├── embedding_engine.py     ← Ollama + hash fallback
│   ├── retrieval_engine.py     ← Multi-factor scoring
│   ├── config.py               ← All config dataclasses
│   ├── models.py               ← Core dataclasses
│   └── llm_provider.py         ← TaskRouter + cloud providers
├── migrations/                 ← SQL migration files
├── examples/
│   ├── groq_manual_test.py     ← Interactive Groq API test (primary manual test)
│   └── sample_integration.py   ← Minimal integration snippet
├── tests/
│   ├── test_memory_pipeline.py ← 9 NLP pipeline, dedup, and Qwen fallback tests
│   ├── test_hot_path.py        ← 9 latency + strict-path tests
│   ├── test_session_compression.py ← 15 compression + failure-mode tests
│   └── test_memory_system.py   ← 14 integration tests
├── docs/                       ← Documentation
├── memory_config.yaml          ← Human-editable runtime config
└── .env.example                ← API key template
```

---

## Test Summary

```
47 tests · 0 failures · ~1.3 seconds
```

Tests run entirely offline (hash embeddings, no Ollama, no Groq required).

