# System Architecture Overview

This project implements a **low-latency, local-first, multi-agent memory management system** with background session compression and aggressive context budget enforcement. It maintains a clean separation between the synchronous hot path (for real-time responses) and asynchronous background tasks (for memory consolidation, summarization, and maintenance).

---

## Architectural Layout

```
                  ┌─────────────────────────────────────────┐
                  │          Incoming User Message          │
                  └────────────────────┬────────────────────┘
                                       │
  ┌────────────────────────────────────▼────────────────────────────────────┐
  │                      LIVE REQUEST HOT PATH (< 80ms)                     │
  │                                                                         │
  │  Step 1: Exact Cache Lookup ─────────────────────────► [Hit] Return     │
  │    │ [Miss]                                            Cached Response  │
  │  Step 2: Working Memory Retrieval (Session Summary)                     │
  │  Step 3: Local Text Embedding (Ollama / Local Hash)                     │
  │  Step 4: Vector Search (Similarity scan)                                │
  │  Step 5: Context Assembly & Prompt Budget Enforcement                   │
  └────────────────────────────────────┬────────────────────────────────────┘
                                       │ Enqueue async jobs only
                                       │ (Never wait on live thread)
  ┌────────────────────────────────────▼────────────────────────────────────┐
  │                         ASYNC BACKGROUND QUEUE                          │
  │                                                                         │
  │  Priority 1: turn_persist, embed_update, session_compress               │
  │  Priority 2: consolidate, dedup                                         │
  │  Priority 3: contradiction, reflect                                     │
  │  Priority 4: decay, cache_cleanup                                       │
  │  Priority 5: backup, archival                                           │
  └────────────────────────────────────┬────────────────────────────────────┘
                                       │
  ┌────────────────────────────────────▼────────────────────────────────────┐
  │                           SPECIALIST AGENTS                             │
  │                                                                         │
  │      [Memory]      [Summarizer]    [Consolidator]   [Reflector] [Maint] │
  └────────────────────────────────────┬────────────────────────────────────┘
                                       │ Writes state
                                       ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │                           PERSISTENCE LAYER                             │
  │                                                                         │
  │  SQLite: memories, events, embeddings, sessions, turns, tasks, jobs    │
  │  Vector: FAISS / Cosine NumPy (Episodic, Semantic, Preference, Proc)    │
  └─────────────────────────────────────────────────────────────────────────┘
```

---

## 1. Live Hot Path (< 80ms)
The hot path is managed by the `MemoryRouter`. When a user message arrives, the router executes five lightweight steps sequentially. It completely bypasses SQLite I/O (except for fast WAL turn appending), LLM generations, and heavy database operations.
* **Exact Cache Lookup**: Scans the cache using SHA-256 query hashes.
* **Working Memory Lookup**: Retrieves the rolling summary and recent turns directly from memory.
* **Local Embedding**: Embeds the text using Ollama or fallback hashing.
* **Vector Search**: Performs a rapid similarity search on active memories.
* **Prompt Budget Packing**: Assembles and truncates the context according to strict token budgets.

For details, see [docs/hot_path.md](file:///c:/Users/hardi/Documents/memory%20sys/docs/hot_path.md).

---

## 2. Async Background Job Queue
Tasks are queued persistently in the SQLite `background_jobs` table. The `BackgroundJobRunner` processes jobs in a dedicated worker pool using a **5-tier priority system** (`P1` to `P5`). This guarantees that critical tasks like session compression and embedding backfills run before maintenance tasks, and never block user responses.

---

## 3. Session Compression Engine
Rather than relying on continuous context growth, the system triggers incremental compression passes in the background. It utilizes a **5-tier progressive fallback model** (Exact Cache → Rule-Based → Centrality sentence ranking → Hybrid Merge → LLM worker task). This minimizes cost and latency while maintaining highly cohesive, rolling summaries of active user conversations.

For details, see [docs/session_compression.md](file:///c:/Users/hardi/Documents/memory%20sys/docs/session_compression.md).

---

## 4. Multi-Agent Router
A dedicated `AgentRouter` handles task delegation. It routes jobs to five specialized, thin workers (`MemoryAgent`, `SummarizationAgent`, `ConsolidationAgent`, `ReflectionAgent`, and `MaintenanceAgent`). The main agent interacts solely with the router interface, writing and reading asynchronously from `SharedMemory` (Blackboard pattern).

For details, see [docs/agent_router.md](file:///c:/Users/hardi/Documents/memory%20sys/docs/agent_router.md).

---

## 5. Persistence Layer
The storage layer is built using SQLite with Write-Ahead Logging (WAL) enabled, accompanied by a swappable Vector store:
* **SQLite Tables**: Tracks `memories`, `memory_events`, `embeddings`, `semantic_cache`, `sessions`, `turns`, `tasks`, and `background_jobs`.
* **Vector Storage**: Supports high-performance FAISS or lightweight NumPy cosine-similarity scanning.
* **Memory Layers**: Segregates records into Episodic, Semantic, Procedural, and Preference memory types.

For details, see [docs/storage.md](file:///c:/Users/hardi/Documents/memory%20sys/docs/storage.md).

---

## 6. Jarvis Memory Classification & Extraction Pipeline
To maintain human-like, high-precision storage while containing API overhead, the system routes incoming memories through the `MemoryPipeline` before database writes. It uses:
* **Preprocessor & Regex-Keyword Rule Engine**: Captures structured preferences, identity keys, and chitchat targets.
* **spaCy Entity Extractor**: Converts sentences containing PERSON or ORG references into structured metadata facts.
* **RapidFuzz & MiniLM Deduplicator**: Measures string and semantic similarity to prevent identical or near-identical memories from bloating storage.
* **Confidence Engine**: Combines multiple signals into a weighted formula to determine if the turn must escalate to the last-resort `qwen2.5:0.5b` fallback running on local Ollama.

For details, see [docs/memory_pipeline.md](file:///c:/Users/hardi/Documents/memory%20sys/docs/memory_pipeline.md).

