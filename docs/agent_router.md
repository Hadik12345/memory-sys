# Multi-Agent Router & Worker Contracts

The memory subsystem is built around a decoupled **multi-agent worker pool**. A central `AgentRouter` coordinates tasks, shielding the main chat agent from database schemas, embedding calculations, and underlying LLM providers.

---

## Agent Communication Architecture

Communication between the main agent and specialist workers is entirely asynchronous, mediated by a **Blackboard Pattern** using `SharedMemory` and the persistent SQLite-backed `tasks` table.

```
  ┌────────────────────────────────────────────────────────┐
  │                       Main Agent                       │
  └───────┬───────────────────▲────────────────────▲───────┘
          │ (1) delegate      │ (4) poll           │ (5) read
          │     task          │     status         │     output
  ┌───────▼───────────────────┴────────────────────┼────────┐
  │                      Agent Router              │        │
  └───────┬────────────────────────────────────────┼────────┘
          │ (2) persist                            │
  ┌───────▼────────────────────────────────────────┼────────┐
  │                 Job Queue & Task Table         │        │
  └───────┬────────────────────────────────────────┼────────┘
          │ (3) execute task                       │
  ┌───────▼────────────────────────────────────────┴────────┐
  │                    Specialist Workers                  │
  │  [Memory] [Summarize] [Consolidate] [Reflect] [Maint]   │
  └────────────────────────────────────────────────────────┘
```

---

## Main Agent Interface

To preserve low latency and modularity, the main agent interacts with the memory subsystem through exactly three public interface methods:

```python
class MainAgentInterface:
    async def delegate_task(self, task_type: str, payload: dict, priority: int = 2) -> str:
        """Enqueue a background task for a specialist worker. Returns a task_id."""
        
    async def poll_task(self, task_id: str) -> TaskRecord | None:
        """Retrieve current state and output of a specific task."""
        
    def get_worker_status(self) -> dict[str, Any]:
        """Get the current depth, backlog, and health of all worker queues."""
```

### Strict Isolation Rules
The main agent is **categorically forbidden** from performing the following operations directly:
* ❌ Reading/writing from SQLite databases.
* ❌ Querying Vector search engines.
* ❌ Reading raw conversation turns (it only consumes the compiled hot-path context).
* ❌ Directly invoking Ollama, Gemini, Groq, or other LLM providers.

---

## Specialist Worker Agents

The subsystem allocates tasks to five distinct, dedicated worker agents. Each worker operates with narrow permissions and is defined by the `AgentType` enum:

| Worker (`AgentType`) | Input Payload | Primary Responsibility | Writes To |
|:---|:---|:---|:---|
| **`Memory`** | User query, vector parameters | Fetches, pre-filters, and scores episodic and semantic memories. | `SharedMemory` (results) |
| **`Summarization`**| Uncompressed turn range | Runs the 5-tier condensation hierarchy on active session segments. | SQLite `sessions` table |
| **`Consolidation`**| Episodic items threshold | Promotes highly-frequent facts and behaviors to long-term layers. | SQLite `memories` table |
| **`Reflection`** | Semantic facts, patterns | Scans user logs to discover behavioral patterns and preferences. | SQLite `memories` table (Preference type) |
| **`Maintenance`** | TTL limits, decay curves | Performs priority-based decay, soft delete sweeps, and compaction. | SQLite tables (cleanup) |

---

## Blackboard Pattern via `SharedMemory`

When a worker finishes executing a task, it does not send the result back directly to the main agent. Instead, it writes the result to **`SharedMemory`**, indexed by the unique `task_id`:

1. **Task Delegation**: The main agent delegates a reflection task:
   ```python
   task_id = await agent_router.delegate_task("reflection", {"user_id": "default"})
   ```
2. **Worker Writes**: The `ReflectionAgent` processes the logs, determines that the user prefers python, and writes to shared memory:
   ```python
   shared_memory.set(f"task:{task_id}", {
       "status": "completed",
       "preferences": ["Prefers Python for coding examples"]
   })
   ```
3. **Main Agent Polls**: On a subsequent turn, the main agent polls `SharedMemory` or `poll_task()` to pull the fresh preference data and merge it into its reasoning flow.

This design guarantees that slow worker tasks never cause locking or wait conditions on the active user conversation thread.
