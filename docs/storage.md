# Storage Schema & Persistence Layer

The persistence layer consists of a relational **SQLite database** (with WAL mode enabled for concurrent, non-blocking reads and writes) and a local, lightweight **Vector Store** (utilizing FAISS if installed, or falling back to NumPy-backed cosine-similarity matrix operations).

---

## SQLite Database Tables

SQLite schema creation and updates are managed by SQL migrations under the `migrations/` directory:
1. `migrations/001_initial.sql`: Sets up core memory layers, tags, event auditing, caching, and metrics.
2. `migrations/002_session_and_tasks.sql`: Adds the conversational session framework, turns buffer, multi-agent task blackboard, and the background job execution table.

Here is the complete schema overview of all nine active SQLite tables:

### 1. `memories`
Stores the unified long-term memory items (Episodic, Semantic, Procedural, Preference).
* `memory_id` (TEXT PRIMARY KEY): Unique UUID string.
* `memory_type` (TEXT NOT NULL): Type of memory layer (`episodic`, `semantic`, `procedural`, `preference`).
* `content` (TEXT NOT NULL): Raw memory text content.
* `summary` (TEXT): Optional brief summarized paragraph.
* `importance` (REAL NOT NULL DEFAULT 0.5): Importance rating (0.0 to 1.0) for retention.
* `confidence` (REAL NOT NULL DEFAULT 1.0): Confidence score.
* `created_at` (TEXT NOT NULL): ISO 8601 timestamp.
* `updated_at` (TEXT NOT NULL): ISO 8601 timestamp.
* `user_id` (TEXT NOT NULL DEFAULT 'default'): Key for multi-user isolation.
* `session_id` (TEXT): Session identifier.
* `tags_json` (TEXT NOT NULL DEFAULT '[]'): JSON array of string tags.
* `parent_id` (TEXT): Memory graph parent reference (Phase 2 link).
* `supersedes_id` (TEXT): Reference to memory superseded by this version.
* `is_pinned` (INTEGER NOT NULL DEFAULT 0): 1 if pinned (exempt from decay/cleanup), else 0.
* `last_accessed_at` (TEXT NOT NULL): Last query touch for LRU decay calculations.

### 2. `sessions`
Represents active and completed chat sessions. Holds rolling summaries and checkpoint state.
* `session_id` (TEXT PRIMARY KEY): Unique identifier.
* `user_id` (TEXT NOT NULL DEFAULT 'default'): Multi-tenant key.
* `created_at` / `updated_at` (TEXT NOT NULL): ISO 8601 timestamps.
* `rolling_summary` (TEXT NOT NULL DEFAULT ''): High-quality compact paragraph context.
* `bullet_context_json` (TEXT NOT NULL DEFAULT '[]'): Bounded list of bullet points.
* `unresolved_items_json` (TEXT NOT NULL DEFAULT '[]'): Unresolved user questions.
* `action_items_json` (TEXT NOT NULL DEFAULT '[]'): Actionable next steps.
* `current_topic` (TEXT): Active conversation topic tag.
* `compression_version` (INTEGER NOT NULL DEFAULT 0): Increments on every compression pass.
* `checkpoint_hash` (TEXT NOT NULL DEFAULT ''): SHA-256 slice identifying compressed turns.
* `last_compressed_turn` (INTEGER NOT NULL DEFAULT 0): Bounded turn index checkpoint.
* `token_estimate` (INTEGER NOT NULL DEFAULT 0): Cumulative rolling token count.

### 3. `turns`
Stores the individual conversational turns within a session.
* `turn_id` (TEXT PRIMARY KEY): Unique turn UUID.
* `session_id` (TEXT NOT NULL REFERENCES sessions(session_id)): Session association.
* `speaker` (TEXT NOT NULL): `"user"`, `"assistant"`, or `"system"`.
* `text` (TEXT NOT NULL): Raw spoken utterance.
* `normalized_text` (TEXT NOT NULL DEFAULT ''): Cleaned lowercase version for fast search.
* `token_count` (INTEGER NOT NULL DEFAULT 0): Character-based token estimate.
* `embedding_status` (TEXT NOT NULL DEFAULT 'pending'): `"pending"`, `"done"`, or `"failed"`.
* `importance_score` (REAL NOT NULL DEFAULT 0.5): Scored importance.
* `turn_index` (INTEGER NOT NULL DEFAULT 0): 0-based conversational offset index.
* `timestamp` (TEXT NOT NULL): ISO 8601 timestamp.

### 4. `tasks`
Serves as the blackboard state for multi-agent delegation.
* `task_id` (TEXT PRIMARY KEY): Unique task ID.
* `agent_type` (TEXT NOT NULL): `"memory"`, `"summarization"`, `"consolidation"`, `"reflection"`, `"maintenance"`.
* `status` (TEXT NOT NULL DEFAULT 'pending'): `"pending"`, `"running"`, `"completed"`, `"failed"`.
* `input_json` (TEXT NOT NULL DEFAULT '{}'): Parameters for the worker task.
* `output_json` (TEXT): Output results written by workers.
* `priority` (INTEGER NOT NULL DEFAULT 2): 1 = highest, 5 = lowest.
* `created_at` / `updated_at` (TEXT NOT NULL): ISO timestamps.
* `error` (TEXT): Exception details if execution failed.

### 5. `background_jobs`
System execution queue managing asynchronous retries and job checkpoints.
* `job_id` (TEXT PRIMARY KEY): Stable hash preventing duplicate enqueues.
* `job_type` (TEXT NOT NULL): e.g. `session_compress`, `consolidate`, `decay`, `embed_update`.
* `status` (TEXT NOT NULL DEFAULT 'pending'): `"pending"`, `"running"`, `"completed"`, `"failed"`.
* `payload_json` (TEXT NOT NULL DEFAULT '{}'): Payload parameters.
* `priority` (INTEGER NOT NULL DEFAULT 2): Execution priority.
* `retry_count` / `max_retries` (INTEGER): Retry thresholds (default max 2).
* `created_at` / `started_at` / `completed_at` (TEXT): Lifecycle timestamps.
* `error` (TEXT): Job failure logs.
* `checkpoint` (TEXT): Intermediate state string for job recovery upon crashes.

### 6. `memory_events`
Audit log recording every write, edit, and deletion event for debugging and compliance.
* `event_id` (TEXT PRIMARY KEY), `memory_id` (TEXT NOT NULL), `event_type` (TEXT NOT NULL), `timestamp` (TEXT NOT NULL), `details` (TEXT).

### 7. `embeddings`
Speeds up text similarity scans by caching locally computed vectors.
* `text_hash` (TEXT PRIMARY KEY), `vector_json` (TEXT NOT NULL), `model` (TEXT NOT NULL), `created_at` (TEXT NOT NULL).

### 8. `semantic_cache`
In-memory cache caching completed responses to prevent redundant LLM generations.
* `cache_id` (TEXT PRIMARY KEY), `query_text` (TEXT NOT NULL), `query_hash` (TEXT NOT NULL), `response_text` (TEXT NOT NULL), `model` (TEXT NOT NULL), `created_at` (TEXT NOT NULL), `last_used_at` (TEXT NOT NULL).

### 9. `metrics`
Stores diagnostics and performance telemetry counts.
* `key` (TEXT PRIMARY KEY), `value` (REAL NOT NULL DEFAULT 0), `updated_at` (TEXT NOT NULL).

---

## Vector Storage Layer

The Vector Store manages embeddings for all active memories to perform fast semantic searches.
* **FAISS Engine**: Used automatically when `prefer_faiss=True` is enabled in configuration and `faiss` is installed. Builds a high-speed flat vector index.
* **NumPy Cosine Store**: Default fallback. A lightweight, dependency-free matrix implementation in pure Python and NumPy that scales seamlessly under thousands of memories.
* **Index Persistence**: Vectors are written asynchronously to the configured directory path (e.g. `data/vector_store.pkl`). They are loaded into memory at startup for O(1) latency during hot-path searches.
