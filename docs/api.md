# Public API Reference

The primary API entry point for the memory subsystem is the `MemoryManager` class. It manages core databases, vector stores, prompt budgeting, and coordinates agent worker routing.

---

## Startup & Shutdown

```python
from plugins.memory import MemoryManager, MemoryConfig

# Initialize and startup
config = MemoryConfig()
manager = MemoryManager(config=config)
await manager.startup()

# ... application lifecycle ...

# Shutdown and cleanly stop workers
await manager.shutdown()
```

---

## 1. Primary Hot Path API

These methods are designed for real-time user-facing interaction loops. They execute with high performance and enforce budget constraints.

### `process_user_message`
Processes an incoming user message, runs the strict 5-step hot path, and returns a formatted context payload.
```python
result = await manager.process_user_message(
    text="I am developing a python application using sqlite.",
    session_id="session-1234",
    user_id="default"
)

# Access results
print(result.context_text)      # Compact context string
print(result.latency_ms)         # Hot path execution latency
print(result.cache_hit)          # True if exact cache matched query
print(result.sources_used)      # List: e.g. ["summary", "memories"]
```

### `cache_llm_response`
Caches the LLM response against the user's input, enabling immediate cache hits for repeated queries.
```python
manager.cache_llm_response(
    text="I am developing a python application using sqlite.",
    response="Great! Sqlite is a wonderful database choice..."
)
```

---

## 2. Session Lifecycle API

Manages conversation sessions, rolls up working memory, and triggers background summarization checkpoints.

### `on_session_start`
Warms up working memory from the persisted session's rolling summary and bullets.
```python
session_record = manager.on_session_start(
    session_id="session-1234",
    user_id="default"
)
```

### `on_session_end`
Gracefully ends a session. Enqueues a final compression pass at P1 priority and writes a working memory snapshot to episodic memory.
```python
await manager.on_session_end(
    session_id="session-1234",
    user_id="default"
)
```

### `get_session`
Retrieves the complete `SessionRecord` from the database.
```python
session = manager.get_session(session_id="session-1234")
```

---

## 3. Agent Task Routing API

Delegates reasoning-heavy or administrative tasks to specialist worker agents.

### `agent_router.delegate_task`
Asynchronously schedules a task for a specialist agent worker. Returns a unique `task_id`.
```python
task_id = await manager.agent_router.delegate_task(
    task_type="reflection",
    payload={"user_id": "default"},
    priority=2
)
```

### `agent_router.poll_task`
Polls the status and results of a delegated task from `SharedMemory` or SQLite.
```python
task_record = await manager.agent_router.poll_task(task_id)
if task_record and task_record.status == "completed":
    print(task_record.output_data)
```

### `agent_router.get_worker_status`
Gets diagnostics on active workers, including their running task IDs and queue depths.
```python
status = manager.agent_router.get_worker_status()
print(status) # e.g. {"SummarizationAgent": {"backlog": 0, "status": "idle"}}
```

---

## 4. Long-Term Memory CRUD (Preserved Interfaces)

These core operations manage long-term episodic, semantic, procedural, and preference memory records.

| Method | Parameters | Return Type | Description |
|:---|:---|:---|:---|
| **`write_memory`** | `content, memory_type, **ctx` | `MemoryItem` | Writes a memory item to the db and vectors it. |
| **`read_memory`** | `memory_id` | `MemoryItem \| None`| Reads a memory item by ID. |
| **`search_memory`** | `query, memory_types, top_k` | `list[SearchResult]` | Scans memory vectors matching filters. |
| **`update_memory`**| `memory_id, **updates` | `MemoryItem \| None`| Updates metadata or contents of a memory. |
| **`delete_memory`**| `memory_id, hard=False` | `bool` | Soft or hard-deletes a memory record. |
| **`pin_memory`** | `memory_id` | `MemoryItem \| None`| Pins a memory to prevent decay. |
| **`unpin_memory`** | `memory_id` | `MemoryItem \| None`| Unpins a memory to allow normal decay. |
| **`list_recent`** | `limit, memory_type` | `list[MemoryItem]` | Returns recently written memories. |
| **`export_memory`**| `path, user_id` | `dict[str, Any]` | Exports a user's memory database to JSON. |
| **`import_memory`**| `payload_or_path` | `int` | Imports memories into the database. |

---

## 5. Profiling & Observability

### `get_statistics`
Fetches high-level database counts, semantic cache performance, and system metrics.
```python
stats = manager.get_statistics()
```

### `diagnostics_dashboard`
Compiles an ASCII diagnostics panel including job queues, compression health, and hot-path latency percentiles.
```python
print(manager.diagnostics_dashboard())
```
