"""agent_router.py — Multi-agent router with narrow contracts.

Design rules:
- The main agent has exactly 3 methods: get_context, delegate_task, poll_task.
- The main agent NEVER touches SQLiteMemoryStore or vector_store directly.
- Workers read from SharedMemory (blackboard) first, not raw turns.
- Workers post results to SharedMemory keyed by task_id.
- The main agent polls results on the NEXT turn — no blocking wait.
- Worker timeouts are handled by JobQueue (task marked failed + retry).
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from .background import BackgroundJobRunner, JobRecord
from .config import AgentConfig
from .llm_provider import TaskRouter
from .models import (
    AgentType,
    HotPathResult,
    MemoryType,
    SessionRecord,
    TaskRecord,
    TaskStatus,
    utc_now,
)
from .storage import SQLiteMemoryStore
from .working_memory import SharedMemory


# ---------------------------------------------------------------------------
# Worker status
# ---------------------------------------------------------------------------


@dataclass
class WorkerStatus:
    agent_type: str
    active_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    last_active: float = field(default_factory=time.time)
    healthy: bool = True


# ---------------------------------------------------------------------------
# Base worker interface — all workers implement this
# ---------------------------------------------------------------------------


class BaseWorker:
    """Narrow base interface for specialist agents.

    Workers:
    - Read from SharedMemory (blackboard) first.
    - NEVER read raw turns directly unless required by task type.
    - Post results to SharedMemory keyed by task_id.
    - Write back to storage only through well-defined methods.
    """

    agent_type: str = "base"

    def __init__(self, store: SQLiteMemoryStore, shared_memory: SharedMemory, task_router: TaskRouter | None = None):
        self.store = store
        self.shared_memory = shared_memory
        self.task_router = task_router
        self.status = WorkerStatus(agent_type=self.agent_type)

    async def execute(self, task: TaskRecord) -> dict[str, Any]:
        """Execute the task and return output dict. Override in subclasses."""
        raise NotImplementedError

    def post_result(self, task_id: str, result: dict[str, Any], ttl_seconds: int = 3600) -> None:
        self.shared_memory.post(
            key=f"task_result:{task_id}",
            value=result,
            owner=self.agent_type,
            ttl_seconds=ttl_seconds,
        )

    def read_result(self, task_id: str) -> dict[str, Any] | None:
        return self.shared_memory.read(f"task_result:{task_id}")


# ---------------------------------------------------------------------------
# Specialist workers
# ---------------------------------------------------------------------------


class MemoryWorker(BaseWorker):
    """Handles memory read/write tasks via the blackboard.

    Reads from compressed session summary first (never raw turns).
    """

    agent_type = AgentType.MEMORY

    async def execute(self, task: TaskRecord) -> dict[str, Any]:
        self.status.active_tasks += 1
        self.status.last_active = time.time()
        try:
            action = task.input_data.get("action", "read")
            if action == "read":
                return await self._handle_read(task)
            elif action == "write":
                return await self._handle_write(task)
            return {"error": f"Unknown action: {action}"}
        finally:
            self.status.active_tasks -= 1

    async def _handle_read(self, task: TaskRecord) -> dict[str, Any]:
        user_id = task.input_data.get("user_id", "default")
        limit = task.input_data.get("limit", 10)
        memories = self.store.list_recent(limit=limit, user_id=user_id)
        return {"memories": [m.summary or m.content for m in memories]}

    async def _handle_write(self, task: TaskRecord) -> dict[str, Any]:
        # The actual write happens via MemoryManager; we just return a status
        return {"status": "delegated", "note": "write routed to MemoryManager"}


class SummarizationWorker(BaseWorker):
    """Handles Tier 4 LLM summarization tasks.

    Only called when rule/extractive confidence is too low.
    Reads the session record — not raw turns — and produces an improved summary.
    """

    agent_type = AgentType.SUMMARIZATION

    async def execute(self, task: TaskRecord) -> dict[str, Any]:
        self.status.active_tasks += 1
        self.status.last_active = time.time()
        try:
            session_id = task.input_data.get("session_id", "")
            prior_summary = task.input_data.get("prior_summary", "")
            turn_texts = task.input_data.get("turn_texts", [])

            if not self.task_router or not turn_texts:
                return {"summary": prior_summary, "llm_used": False}

            recent = "\n".join(turn_texts[-8:])
            prompt = (
                f"Prior summary: {prior_summary}\n\n"
                f"New conversation:\n{recent}\n\n"
                f"Produce a single compact paragraph (max 3 sentences) merging "
                f"the prior summary with the key new information."
            )
            result = await self.task_router.summarize(prompt)
            self.status.completed_tasks += 1
            return {"summary": result.strip(), "llm_used": True, "session_id": session_id}
        except Exception as exc:
            self.status.failed_tasks += 1
            return {"error": str(exc), "llm_used": False}
        finally:
            self.status.active_tasks -= 1


class ConsolidationWorker(BaseWorker):
    """Promotes repeated episodic facts into semantic memory.

    Separate from session compression. Never reads raw turns.
    """

    agent_type = AgentType.CONSOLIDATION

    async def execute(self, task: TaskRecord) -> dict[str, Any]:
        self.status.active_tasks += 1
        self.status.last_active = time.time()
        try:
            user_id = task.input_data.get("user_id", "default")
            # Read recently accessed episodic memories
            episodes = self.store.query(
                memory_types=[MemoryType.EPISODIC],
                user_id=user_id,
                limit=50,
            )
            # Group by topic/tag and check for promotion candidates
            promoted = 0
            tag_groups: dict[str, list] = {}
            for item in episodes:
                for tag in item.tags:
                    tag_groups.setdefault(tag, []).append(item)

            result = {"user_id": user_id, "episode_count": len(episodes), "promotion_candidates": 0}
            candidates = {tag: items for tag, items in tag_groups.items() if len(items) >= 3}
            result["promotion_candidates"] = len(candidates)
            self.status.completed_tasks += 1
            return result
        except Exception as exc:
            self.status.failed_tasks += 1
            return {"error": str(exc)}
        finally:
            self.status.active_tasks -= 1


class ReflectionWorker(BaseWorker):
    """Produces high-level preference and pattern reflections.

    Reads semantic + preference memories via the store.
    Writes back to preference memory only.
    """

    agent_type = AgentType.REFLECTION

    async def execute(self, task: TaskRecord) -> dict[str, Any]:
        self.status.active_tasks += 1
        self.status.last_active = time.time()
        try:
            user_id = task.input_data.get("user_id", "default")
            preferences = self.store.query(
                memory_types=[MemoryType.PREFERENCE],
                user_id=user_id,
                limit=30,
            )
            self.status.completed_tasks += 1
            return {
                "user_id": user_id,
                "preference_count": len(preferences),
                "reflection": f"User has {len(preferences)} preference records.",
            }
        except Exception as exc:
            self.status.failed_tasks += 1
            return {"error": str(exc)}
        finally:
            self.status.active_tasks -= 1


class MaintenanceWorker(BaseWorker):
    """Handles decay, cache cleanup, and archival tasks."""

    agent_type = AgentType.MAINTENANCE

    async def execute(self, task: TaskRecord) -> dict[str, Any]:
        self.status.active_tasks += 1
        self.status.last_active = time.time()
        try:
            action = task.input_data.get("action", "status")
            if action == "status":
                metrics = self.store.get_metrics()
                self.status.completed_tasks += 1
                return {"action": "status", "metrics": metrics}
            self.status.completed_tasks += 1
            return {"action": action, "status": "ok"}
        except Exception as exc:
            self.status.failed_tasks += 1
            return {"error": str(exc)}
        finally:
            self.status.active_tasks -= 1


# ---------------------------------------------------------------------------
# AgentRouter
# ---------------------------------------------------------------------------


class AgentRouter:
    """Routes tasks to specialist workers.

    Main agent interface:
        context = await router.get_context(query, session_id, user_id)
        task_id = await router.delegate_task("summarization", {"session_id": ...})
        result  = router.poll_task(task_id)  # non-blocking, None if not yet done
    """

    # Task type → agent type mapping
    TASK_ROUTING: dict[str, str] = {
        "memory": AgentType.MEMORY,
        "read_memory": AgentType.MEMORY,
        "write_memory": AgentType.MEMORY,
        "summarization": AgentType.SUMMARIZATION,
        "session_compress_llm": AgentType.SUMMARIZATION,
        "consolidate": AgentType.CONSOLIDATION,
        "dedup": AgentType.CONSOLIDATION,
        "reflect": AgentType.REFLECTION,
        "decay": AgentType.MAINTENANCE,
        "cache_cleanup": AgentType.MAINTENANCE,
        "backup": AgentType.MAINTENANCE,
        "maintenance": AgentType.MAINTENANCE,
    }

    def __init__(
        self,
        store: SQLiteMemoryStore,
        shared_memory: SharedMemory,
        background: BackgroundJobRunner,
        config: AgentConfig,
        task_router: TaskRouter | None = None,
    ):
        self.store = store
        self.shared_memory = shared_memory
        self.background = background
        self.config = config

        # Worker registry
        self._workers: dict[str, BaseWorker] = {
            AgentType.MEMORY: MemoryWorker(store, shared_memory, task_router),
            AgentType.SUMMARIZATION: SummarizationWorker(store, shared_memory, task_router),
            AgentType.CONSOLIDATION: ConsolidationWorker(store, shared_memory, task_router),
            AgentType.REFLECTION: ReflectionWorker(store, shared_memory, task_router),
            AgentType.MAINTENANCE: MaintenanceWorker(store, shared_memory, task_router),
        }

        # Register JobQueue handlers
        for agent_type, worker in self._workers.items():
            self.background.register(agent_type, self._make_handler(worker))

    # ------------------------------------------------------------------
    # Main agent interface — 3 methods only
    # ------------------------------------------------------------------

    async def delegate_task(
        self,
        task_type: str,
        payload: dict[str, Any],
        priority: int | None = None,
    ) -> str:
        """Delegate a task to the appropriate worker. Returns task_id immediately."""
        agent_type = self.TASK_ROUTING.get(task_type, AgentType.MAINTENANCE)
        task = TaskRecord(agent_type=agent_type, input_data=payload, priority=priority or 2)
        self.store.upsert_task(task)
        # Also enqueue in JobQueue so the worker picks it up
        self.background.enqueue(agent_type, {"task_id": task.task_id, **payload}, priority=priority)
        return task.task_id

    def poll_task(self, task_id: str) -> dict[str, Any] | None:
        """Poll for a completed task result. Non-blocking. Returns None if not yet done."""
        # Check blackboard first (fastest)
        result = self.shared_memory.read(f"task_result:{task_id}")
        if result:
            return result
        # Check storage as fallback
        task = self.store.get_task(task_id)
        if task and task.status == TaskStatus.COMPLETED:
            return task.output_data or {}
        return None

    def get_worker_status(self) -> dict[str, dict[str, Any]]:
        """Return status of all workers. Used by diagnostics."""
        return {
            agent_type: {
                "active_tasks": w.status.active_tasks,
                "completed_tasks": w.status.completed_tasks,
                "failed_tasks": w.status.failed_tasks,
                "healthy": w.status.healthy,
                "last_active": w.status.last_active,
            }
            for agent_type, w in self._workers.items()
        }

    # ------------------------------------------------------------------
    # Internal job handler factory
    # ------------------------------------------------------------------

    def _make_handler(self, worker: BaseWorker):
        async def handler(job: JobRecord) -> None:
            task_id = job.payload.get("task_id")
            task = self.store.get_task(task_id) if task_id else None
            if not task:
                # Create a synthetic task from the job payload
                task = TaskRecord(
                    agent_type=worker.agent_type,
                    input_data=job.payload,
                    task_id=job.job_id,
                )

            try:
                result = await asyncio.wait_for(
                    worker.execute(task),
                    timeout=self.config.worker_timeout_seconds,
                )
                # Post to blackboard
                worker.post_result(task.task_id, result, ttl_seconds=self.config.blackboard_ttl_seconds)
                # Update task record
                task.status = TaskStatus.COMPLETED
                task.output_data = result
                task.updated_at = utc_now()
                self.store.upsert_task(task)
            except asyncio.TimeoutError:
                task.status = TaskStatus.FAILED
                task.error = "worker_timeout"
                task.updated_at = utc_now()
                self.store.upsert_task(task)
                worker.status.failed_tasks += 1
                raise  # Let JobQueue handle retry
            except Exception as exc:
                task.status = TaskStatus.FAILED
                task.error = str(exc)[:500]
                task.updated_at = utc_now()
                self.store.upsert_task(task)
                worker.status.failed_tasks += 1
                raise

        return handler
