"""background.py — 5-priority persistent job queue.

Design rules:
- enqueue() returns immediately. Never awaited on the hot path.
- Jobs are persisted to SQLite so they survive process restarts.
- Idempotency: job_id = sha256(job_type + sorted payload)[:16].
  Duplicate enqueues for pending/running jobs are silent no-ops.
- Interrupt safety: workers claim jobs atomically. Stale 'running' jobs
  are reset to 'pending' on startup.
- Priority tiers (lower number = higher priority):
    P1: embed_update, session_compress, turn_persist
    P2: consolidate, dedup
    P3: contradiction, reflect
    P4: decay, cache_cleanup
    P5: backup, archival
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sqlite3
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)
from datetime import datetime, timezone
from typing import Any


# ---------------------------------------------------------------------------
# Priority mapping — lower number = higher priority
# ---------------------------------------------------------------------------

JOB_PRIORITY: dict[str, int] = {
    "embed_update": 1,
    "session_compress": 1,
    "turn_persist": 1,
    "consolidate": 2,
    "dedup": 2,
    "contradiction": 3,
    "reflect": 3,
    "decay": 4,
    "cache_cleanup": 4,
    "backup": 5,
    "archival": 5,
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_job_id(job_type: str, payload: dict[str, Any]) -> str:
    raw = f"{job_type}:{json.dumps(payload, sort_keys=True)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# JobRecord
# ---------------------------------------------------------------------------


@dataclass
class JobRecord:
    job_id: str
    job_type: str
    payload: dict[str, Any] = field(default_factory=dict)
    status: str = "pending"            # pending | running | completed | failed
    priority: int = 2
    retry_count: int = 0
    max_retries: int = 2
    created_at: str = field(default_factory=_utc_now_iso)
    started_at: str | None = None
    completed_at: str | None = None
    error: str | None = None
    checkpoint: str | None = None      # JSON string for mid-job resume

    def to_row(self) -> tuple:
        return (
            self.job_id, self.job_type, self.status,
            json.dumps(self.payload), self.priority,
            self.retry_count, self.max_retries,
            self.created_at, self.started_at, self.completed_at,
            self.error, self.checkpoint,
        )

    @classmethod
    def from_row(cls, row: sqlite3.Row | dict) -> "JobRecord":
        d = dict(row)
        return cls(
            job_id=d["job_id"],
            job_type=d["job_type"],
            status=d["status"],
            payload=json.loads(d.get("payload_json", "{}") or "{}"),
            priority=d["priority"],
            retry_count=d["retry_count"],
            max_retries=d["max_retries"],
            created_at=d["created_at"],
            started_at=d.get("started_at"),
            completed_at=d.get("completed_at"),
            error=d.get("error"),
            checkpoint=d.get("checkpoint"),
        )


# ---------------------------------------------------------------------------
# JobStore — thin SQLite-backed persistence layer
# ---------------------------------------------------------------------------


class JobStore:
    """Thin SQLite wrapper for background_jobs table."""

    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn

    def enqueue(self, record: JobRecord) -> bool:
        """Insert job if not already pending/running. Returns True if inserted."""
        existing = self._conn.execute(
            "SELECT status FROM background_jobs WHERE job_id=?", (record.job_id,)
        ).fetchone()
        if existing and existing["status"] in ("pending", "running"):
            return False  # idempotent: duplicate suppressed
        row = record.to_row()
        self._conn.execute(
            """INSERT INTO background_jobs
               (job_id, job_type, status, payload_json, priority,
                retry_count, max_retries, created_at, started_at, completed_at, error, checkpoint)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(job_id) DO UPDATE SET
                 status=excluded.status,
                 retry_count=excluded.retry_count,
                 created_at=excluded.created_at,
                 started_at=NULL,
                 completed_at=NULL,
                 error=NULL,
                 checkpoint=NULL
               WHERE background_jobs.status IN ('failed', 'completed')
            """,
            row,
        )
        self._conn.commit()
        return True

    def claim_next(self, job_types: list[str] | None = None) -> JobRecord | None:
        """Atomically claim the highest-priority pending job."""
        extra = ""
        params: list[Any] = []
        if job_types:
            placeholders = ", ".join("?" for _ in job_types)
            extra = f" AND job_type IN ({placeholders})"
            params.extend(job_types)
        row = self._conn.execute(
            f"SELECT * FROM background_jobs WHERE status='pending'{extra} ORDER BY priority ASC, created_at ASC LIMIT 1",
            params,
        ).fetchone()
        if not row:
            return None
        job = JobRecord.from_row(row)
        now = _utc_now_iso()
        self._conn.execute(
            "UPDATE background_jobs SET status='running', started_at=? WHERE job_id=? AND status='pending'",
            (now, job.job_id),
        )
        self._conn.commit()
        job.status = "running"
        job.started_at = now
        return job

    def claim_specific(self, job_id: str) -> JobRecord | None:
        """Atomically claim a specific pending job by its ID."""
        row = self._conn.execute(
            "SELECT * FROM background_jobs WHERE job_id=? AND status='pending'",
            (job_id,),
        ).fetchone()
        if not row:
            return None
        job = JobRecord.from_row(row)
        now = _utc_now_iso()
        self._conn.execute(
            "UPDATE background_jobs SET status='running', started_at=? WHERE job_id=? AND status='pending'",
            (now, job.job_id),
        )
        self._conn.commit()
        job.status = "running"
        job.started_at = now
        return job

    def complete(self, job_id: str) -> None:
        now = _utc_now_iso()
        self._conn.execute(
            "UPDATE background_jobs SET status='completed', completed_at=? WHERE job_id=?",
            (now, job_id),
        )
        self._conn.commit()

    def fail(self, job_id: str, error: str, retry: bool = False) -> None:
        if retry:
            self._conn.execute(
                "UPDATE background_jobs SET status='pending', retry_count=retry_count+1, error=? WHERE job_id=?",
                (error, job_id),
            )
        else:
            now = _utc_now_iso()
            self._conn.execute(
                "UPDATE background_jobs SET status='failed', completed_at=?, error=? WHERE job_id=?",
                (now, error, job_id),
            )
        self._conn.commit()

    def reset_stale_running(self) -> int:
        """On startup, reset jobs stuck in 'running' back to 'pending'."""
        cur = self._conn.execute(
            "UPDATE background_jobs SET status='pending', started_at=NULL WHERE status='running'"
        )
        self._conn.commit()
        return cur.rowcount

    def queue_depth(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT status, COUNT(*) as cnt FROM background_jobs GROUP BY status"
        ).fetchall()
        return {row["status"]: row["cnt"] for row in rows}

    def queue_depth_by_priority(self) -> dict[int, int]:
        rows = self._conn.execute(
            "SELECT priority, COUNT(*) as cnt FROM background_jobs WHERE status='pending' GROUP BY priority"
        ).fetchall()
        return {row["priority"]: row["cnt"] for row in rows}


# ---------------------------------------------------------------------------
# JobQueue — main public interface
# ---------------------------------------------------------------------------


HandlerFn = Callable[[JobRecord], Awaitable[None] | None]


class JobQueue:
    """5-priority async job queue with SQLite persistence.

    Usage:
        queue = JobQueue(conn)
        queue.register("session_compress", handler_fn)
        await queue.startup(workers=2)

        # on hot path — enqueue only, never await:
        queue.enqueue("session_compress", {"session_id": "s1"})

        await queue.shutdown()
    """

    def __init__(self, conn: sqlite3.Connection, max_workers: int = 2):
        self._store = JobStore(conn)
        self._handlers: dict[str, HandlerFn] = {}
        self._tasks: list[asyncio.Task] = []
        self._running = False
        self._max_workers = max_workers
        self._in_memory: asyncio.PriorityQueue = asyncio.PriorityQueue()
        # Stats
        self._enqueued = 0
        self._completed = 0
        self._failed = 0
        self._latencies: list[float] = []

    def register(self, job_type: str, handler: HandlerFn) -> None:
        """Register a handler function for a job type."""
        self._handlers[job_type] = handler

    def enqueue(self, job_type: str, payload: dict[str, Any] | None = None, priority: int | None = None) -> str:
        """Enqueue a job. Returns job_id. Non-blocking. Safe to call on the hot path."""
        payload = payload or {}
        priority = priority if priority is not None else JOB_PRIORITY.get(job_type, 2)
        job_id = _stable_job_id(job_type, payload)
        record = JobRecord(job_id=job_id, job_type=job_type, payload=payload, priority=priority)
        inserted = self._store.enqueue(record)
        if inserted:
            self._enqueued += 1
            try:
                self._in_memory.put_nowait((priority, time.monotonic(), record))
            except asyncio.QueueFull:
                pass  # Persist-only fallback: workers will still pick it up from SQLite
        return job_id

    async def startup(self, workers: int | None = None) -> None:
        if self._running:
            return
        self._running = True
        stale = self._store.reset_stale_running()
        if stale:
            pass  # recovered stale jobs; they'll be claimed normally
            
        # Task 4: Load any pending jobs from SQLite into in-memory queue at startup
        try:
            pending_rows = self._store._conn.execute(
                "SELECT * FROM background_jobs WHERE status='pending' ORDER BY priority ASC, created_at ASC"
            ).fetchall()
            for row in pending_rows:
                job = JobRecord.from_row(row)
                try:
                    self._in_memory.put_nowait((job.priority, time.monotonic(), job))
                except asyncio.QueueFull:
                    pass
        except Exception:
            pass
            
        n = workers or self._max_workers
        for _ in range(max(1, n)):
            self._tasks.append(asyncio.create_task(self._worker()))

    async def shutdown(self) -> None:
        self._running = False
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

    async def wait_until_idle(self, timeout: float = 10.0) -> None:
        """Task 4: Wait until all pending or running jobs in the queue are completed."""
        start_time = time.monotonic()
        while time.monotonic() - start_time < timeout:
            depth = self._store.queue_depth()
            pending = depth.get("pending", 0)
            running = depth.get("running", 0)
            if pending == 0 and running == 0:
                return
            await asyncio.sleep(0.05)
        raise TimeoutError("Timeout waiting for background job queue to drain")

    def stats(self) -> dict[str, Any]:
        depth = self._store.queue_depth()
        by_priority = self._store.queue_depth_by_priority()
        p50 = p95 = 0.0
        if self._latencies:
            s = sorted(self._latencies)
            p50 = s[int(len(s) * 0.50)]
            p95 = s[int(len(s) * 0.95)]
        return {
            "enqueued": self._enqueued,
            "completed": self._completed,
            "failed": self._failed,
            "pending": depth.get("pending", 0),
            "running": depth.get("running", 0),
            "completed_db": depth.get("completed", 0),
            "failed_db": depth.get("failed", 0),
            "queue_depth": depth,
            "queue_depth_by_priority": by_priority,
            "latency_p50_ms": round(p50, 2),
            "latency_p95_ms": round(p95, 2),
        }

    async def _worker(self) -> None:
        while self._running:
            job = await self._claim_next()
            if not job:
                await asyncio.sleep(0.1) # Fast checking
                continue
            t0 = time.monotonic()
            logger.info("START %s", job.job_id)
            try:
                handler = self._handlers.get(job.job_type)
                if handler:
                    result = handler(job)
                    if asyncio.isfuture(result) or asyncio.iscoroutine(result):
                        await asyncio.wait_for(result, timeout=60.0)  # type: ignore[arg-type]
                self._store.complete(job.job_id)
                self._completed += 1
                logger.info("DONE %s", job.job_id)
            except asyncio.TimeoutError:
                should_retry = job.retry_count < job.max_retries
                self._store.fail(job.job_id, "timeout", retry=should_retry)
                self._failed += 1
                logger.info("FAILED %s", job.job_id)
            except Exception as exc:
                should_retry = job.retry_count < job.max_retries
                self._store.fail(job.job_id, str(exc)[:500], retry=should_retry)
                self._failed += 1
                logger.info("FAILED %s", job.job_id)
            finally:
                elapsed = (time.monotonic() - t0) * 1000
                self._latencies.append(elapsed)
                if len(self._latencies) > 500:
                    self._latencies = self._latencies[-500:]

    async def _claim_next(self) -> JobRecord | None:
        # Try in-memory queue first (fast path)
        try:
            _, _, job = self._in_memory.get_nowait()
            confirmed = self._store.claim_specific(job.job_id)
            if confirmed:
                return confirmed
        except asyncio.QueueEmpty:
            pass
        # Fall back to SQLite (handles restarts and missed in-memory jobs)
        return self._store.claim_next()


# ---------------------------------------------------------------------------
# BackgroundJobRunner — backward-compatible wrapper around JobQueue
# ---------------------------------------------------------------------------


class BackgroundJobRunner:
    """Backward-compatible wrapper that also supports legacy periodic jobs."""

    def __init__(self, conn: sqlite3.Connection | None = None, max_workers: int = 2):
        self._conn = conn
        self._job_queue: JobQueue | None = None
        self._periodic_tasks: list[asyncio.Task] = []
        self.running = False
        self.tasks: list[asyncio.Task] = []
        if conn:
            self._job_queue = JobQueue(conn, max_workers=max_workers)

    @property
    def job_queue(self) -> JobQueue | None:
        return self._job_queue

    def enqueue(self, job_type: str, payload: dict[str, Any] | None = None, priority: int | None = None) -> str | None:
        if self._job_queue:
            return self._job_queue.enqueue(job_type, payload, priority)
        return None

    def register(self, job_type: str, handler: HandlerFn) -> None:
        if self._job_queue:
            self._job_queue.register(job_type, handler)

    async def start_periodic(self, interval_seconds: float, job: Callable[[], Awaitable[object] | object]) -> None:
        self.running = True
        task = asyncio.create_task(self._loop(interval_seconds, job))
        self._periodic_tasks.append(task)
        self.tasks.append(task)

    async def startup(self, workers: int = 2) -> None:
        self.running = True
        if self._job_queue:
            await self._job_queue.startup(workers)

    async def stop(self) -> None:
        self.running = False
        all_tasks = self._periodic_tasks + (self._job_queue._tasks if self._job_queue else [])
        for task in all_tasks:
            task.cancel()
        await asyncio.gather(*all_tasks, return_exceptions=True)
        self._periodic_tasks.clear()
        self.tasks.clear()

    async def wait_until_idle(self, timeout: float = 10.0) -> None:
        if self._job_queue:
            await self._job_queue.wait_until_idle(timeout)

    def stats(self) -> dict[str, Any]:
        if self._job_queue:
            return self._job_queue.stats()
        return {}

    async def _loop(self, interval_seconds: float, job: Callable[[], Awaitable[object] | object]) -> None:
        while self.running:
            await asyncio.sleep(interval_seconds)
            result = job()
            if hasattr(result, "__await__"):
                await result  # type: ignore[misc]
