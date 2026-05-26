# Plugin & Integration Guide

The memory subsystem is packaged as a standard plugin located at `plugins/memory/`. Host applications integrate with the subsystem by registering lifecycle hooks, intercepting events, and subscribing to background worker blackboards.

---

## 1. Plugin Manifest & Manifest Keys

The plugin configuration is defined in `plugins/memory/manifest.json`. It specifies the required entry points, capabilities, and defaults.

---

## 2. Manager Lifecycle Hooks

The host application registers callbacks on key lifecycle events. The `MemoryManager` exposes the following main hooks:

| Hook / Method | Target Path | Purpose |
|:---|:---:|:---|
| **`startup()`** | Initialization | Loads stored memories into memory cache, boots background worker thread pools, and establishes database WAL mode. |
| **`shutdown()`** | Cleanup | Gracefully joins background workers, flushes persistent vector stores, and commits outstanding transactions. |
| **`process_user_message(...)`** | Live Path (Inbound) | Processes the incoming user turn. Runs the strict 5-step hot path. Returns the packed prompt context. |
| **`cache_llm_response(...)`** | Live Path (Outbound) | Registers the generated LLM response into the exact matching query cache for fast sub-5ms future hits. |
| **`on_session_start(...)`** | Session Start | Prepares the session, loads rolling summaries, and populates the in-memory working buffer. |
| **`on_session_end(...)`** | Session End | Enqueues a final compression job at high priority, and persists a snapshot of the final working state. |
| **`on_message(...)`** | Classic Event | Legacy direct-write event channel (retained for backward compatibility). |
| **`on_event(...)`** | System Events | Processes asynchronous system alerts, system errors, or external sensor triggers. |

---

## 3. Dependency Injection & Tool Registration

Host applications can inject custom tools directly into the memory subsystem's reasoning loop using `add_tool` or `register_memory_tools`.

### Registering Built-in System Tools
To bind the standard memory management tools (such as searching or writing memories) to an external agent execution framework:

```python
from plugins.memory.memory_tools import register_memory_tools

# Binds 'search_memory', 'write_memory', etc. to the host app
register_memory_tools(app, manager)
```

### Injecting Custom Tool Handlers
To expose an application-specific function to memory workers:

```python
def check_external_issue_tracker(issue_id: str) -> str:
    # Custom business logic
    return "Issue status: Closed"

# Register the custom tool inside the manager
manager.add_tool("check_issues", check_external_issue_tracker)
```

### Event Handlers Subscription
You can register multiple handlers for events to chain custom tasks:

```python
async def on_compression_completed(event_payload: dict) -> None:
    print(f"Session {event_payload['session_id']} was successfully compressed!")

# Bind to the event channel
manager.register_handler("on_compression", on_compression_completed)
```
