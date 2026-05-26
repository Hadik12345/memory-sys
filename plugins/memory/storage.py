from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from .models import MemoryItem, MemoryType, utc_now

JSON_FIELDS = {
    "entities": "entities_json",
    "tags": "tags_json",
    "retrieval_history": "retrieval_history_json",
    "metadata": "metadata_json",
    "tool_context": "tool_context_json",
    "provenance": "provenance_json",
    "safety_flags": "safety_flags_json",
}


class SQLiteMemoryStore:
    def __init__(self, db_path: Path, migrations_dir: Path | None = None):
        self.db_path = Path(db_path)
        self.migrations_dir = migrations_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.db_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA foreign_keys=ON")
        self._connection.execute("PRAGMA synchronous=NORMAL")

    def initialize(self) -> None:
        if self.migrations_dir and self.migrations_dir.exists():
            for migration in sorted(self.migrations_dir.glob("*.sql")):
                self._connection.executescript(migration.read_text(encoding="utf-8"))
        else:
            self._connection.executescript(INLINE_SCHEMA)
        self._connection.commit()

    @contextmanager
    def transaction(self):
        try:
            yield self._connection
            self._connection.commit()
        except Exception:
            self._connection.rollback()
            raise

    def close(self) -> None:
        self._connection.close()

    def upsert_memory(self, item: MemoryItem) -> MemoryItem:
        item.updated_at = utc_now()
        record = self._serialize_item(item)
        fields = list(record)
        placeholders = ", ".join("?" for _ in fields)
        updates = ", ".join(f"{field}=excluded.{field}" for field in fields if field != "id")
        sql = f"""
            INSERT INTO memories ({", ".join(fields)})
            VALUES ({placeholders})
            ON CONFLICT(id) DO UPDATE SET {updates}
        """
        with self.transaction() as conn:
            conn.execute(sql, [record[field] for field in fields])
            self.record_event(item.id, "upsert", {"memory_type": str(item.memory_type)}, conn=conn)
        return item

    def get_memory(self, memory_id: str, include_deleted: bool = False) -> MemoryItem | None:
        sql = "SELECT * FROM memories WHERE id=?"
        params: list[Any] = [memory_id]
        if not include_deleted:
            sql += " AND deleted_at IS NULL"
        row = self._connection.execute(sql, params).fetchone()
        return self._deserialize_item(row) if row else None

    def update_memory(self, item: MemoryItem) -> MemoryItem:
        return self.upsert_memory(item)

    def soft_delete(self, memory_id: str) -> bool:
        now = utc_now().isoformat()
        with self.transaction() as conn:
            cur = conn.execute("UPDATE memories SET deleted_at=?, updated_at=? WHERE id=? AND deleted_at IS NULL", (now, now, memory_id))
            self.record_event(memory_id, "soft_delete", {}, conn=conn)
        return cur.rowcount > 0

    def hard_delete(self, memory_id: str) -> bool:
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM memories WHERE id=?", (memory_id,))
            self.record_event(memory_id, "hard_delete", {}, conn=conn)
        return cur.rowcount > 0

    def list_recent(
        self,
        limit: int = 25,
        memory_type: MemoryType | None = None,
        user_id: str | None = None,
        include_archived: bool = False,
    ) -> list[MemoryItem]:
        clauses = ["deleted_at IS NULL"]
        params: list[Any] = []
        if memory_type:
            clauses.append("memory_type=?")
            params.append(str(memory_type))
        if user_id:
            clauses.append("user_id=?")
            params.append(user_id)
        if not include_archived:
            clauses.append("archived=0")
        sql = f"SELECT * FROM memories WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?"
        rows = self._connection.execute(sql, [*params, limit]).fetchall()
        return [self._deserialize_item(row) for row in rows]

    def query(
        self,
        memory_types: Iterable[MemoryType] | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        thread_id: str | None = None,
        tags: Iterable[str] | None = None,
        limit: int = 100,
    ) -> list[MemoryItem]:
        clauses = ["deleted_at IS NULL", "archived=0"]
        params: list[Any] = []
        if memory_types:
            values = [str(t) for t in memory_types]
            clauses.append(f"memory_type IN ({', '.join('?' for _ in values)})")
            params.extend(values)
        if user_id:
            clauses.append("user_id=?")
            params.append(user_id)
        if session_id:
            clauses.append("session_id=?")
            params.append(session_id)
        if thread_id:
            clauses.append("thread_id=?")
            params.append(thread_id)
        for tag in tags or []:
            clauses.append("tags_json LIKE ?")
            params.append(f"%{json.dumps(tag)[1:-1]}%")
        sql = f"SELECT * FROM memories WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC LIMIT ?"
        rows = self._connection.execute(sql, [*params, limit]).fetchall()
        return [self._deserialize_item(row) for row in rows]

    def find_duplicates(self, normalized_content: str, memory_type: MemoryType, user_id: str) -> list[MemoryItem]:
        rows = self._connection.execute(
            """
            SELECT * FROM memories
            WHERE deleted_at IS NULL AND user_id=? AND memory_type=? AND normalized_content=?
            ORDER BY confidence_score DESC
            """,
            (user_id, str(memory_type), normalized_content),
        ).fetchall()
        return [self._deserialize_item(row) for row in rows]

    def touch_memory(self, memory_id: str, retrieval_payload: dict[str, Any] | None = None) -> None:
        item = self.get_memory(memory_id)
        if not item:
            return
        item.last_accessed = utc_now()
        item.access_count += 1
        if retrieval_payload:
            item.retrieval_history.append(retrieval_payload)
            item.retrieval_history = item.retrieval_history[-50:]
        self.upsert_memory(item)

    def record_event(self, memory_id: str, event_type: str, payload: dict[str, Any], conn: sqlite3.Connection | None = None) -> None:
        target = conn or self._connection
        target.execute(
            "INSERT INTO memory_events(memory_id, event_type, payload_json, created_at) VALUES (?, ?, ?, ?)",
            (memory_id, event_type, json.dumps(payload), utc_now().isoformat()),
        )

    def increment_metric(self, key: str, amount: float = 1.0) -> None:
        now = utc_now().isoformat()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO metrics(key, value, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=value+excluded.value, updated_at=excluded.updated_at
                """,
                (key, amount, now),
            )

    def get_metrics(self) -> dict[str, float]:
        rows = self._connection.execute("SELECT key, value FROM metrics").fetchall()
        return {row["key"]: row["value"] for row in rows}

    def store_embedding_cache(self, key: str, model: str, vector: list[float]) -> None:
        now = utc_now().isoformat()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO embeddings(cache_key, model, dimension, vector_json, created_at, last_accessed, access_count)
                VALUES (?, ?, ?, ?, ?, ?, 1)
                ON CONFLICT(cache_key) DO UPDATE SET
                  vector_json=excluded.vector_json,
                  dimension=excluded.dimension,
                  last_accessed=excluded.last_accessed,
                  access_count=embeddings.access_count+1
                """,
                (key, model, len(vector), json.dumps(vector), now, now),
            )

    def get_embedding_cache(self, key: str) -> list[float] | None:
        row = self._connection.execute("SELECT vector_json FROM embeddings WHERE cache_key=?", (key,)).fetchone()
        if not row:
            return None
        now = utc_now().isoformat()
        self._connection.execute("UPDATE embeddings SET last_accessed=?, access_count=access_count+1 WHERE cache_key=?", (now, key))
        self._connection.commit()
        return json.loads(row["vector_json"])

    def backup(self, backup_dir: Path) -> Path:
        backup_dir.mkdir(parents=True, exist_ok=True)
        target = backup_dir / f"memory-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}.sqlite3"
        self._connection.commit()
        shutil.copy2(self.db_path, target)
        return target

    def compact(self) -> None:
        self._connection.execute("VACUUM")

    def _serialize_item(self, item: MemoryItem) -> dict[str, Any]:
        raw = item.to_record()
        record: dict[str, Any] = {}
        for key, value in raw.items():
            if key in JSON_FIELDS:
                record[JSON_FIELDS[key]] = json.dumps(value)
            elif key == "memory_type":
                record[key] = str(value)
            elif isinstance(value, bool):
                record[key] = int(value)
            else:
                record[key] = value
        return record

    def _deserialize_item(self, row: sqlite3.Row) -> MemoryItem:
        data = dict(row)
        for item_key, db_key in JSON_FIELDS.items():
            default = "{}" if item_key in {"metadata", "tool_context"} else "[]"
            data[item_key] = json.loads(data.pop(db_key) or default)
        data["canonical"] = bool(data["canonical"])
        data["protected"] = bool(data["protected"])
        data["archived"] = bool(data["archived"])
        return MemoryItem.from_record(data)


INLINE_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
  id TEXT PRIMARY KEY,
  memory_type TEXT NOT NULL,
  content TEXT NOT NULL,
  normalized_content TEXT NOT NULL,
  summary TEXT,
  embedding_vector_id TEXT,
  source TEXT,
  source_type TEXT,
  user_id TEXT,
  session_id TEXT,
  thread_id TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  last_accessed TEXT,
  access_count INTEGER NOT NULL DEFAULT 0,
  importance_score REAL NOT NULL DEFAULT 0.5,
  confidence_score REAL NOT NULL DEFAULT 0.7,
  retention_score REAL NOT NULL DEFAULT 1.0,
  decay_rate REAL NOT NULL DEFAULT 1.0,
  entities_json TEXT NOT NULL DEFAULT '[]',
  tags_json TEXT NOT NULL DEFAULT '[]',
  topic TEXT,
  intent TEXT,
  sentiment TEXT,
  emotion TEXT,
  version INTEGER NOT NULL DEFAULT 1,
  parent_id TEXT,
  supersedes_id TEXT,
  canonical INTEGER NOT NULL DEFAULT 0,
  protected INTEGER NOT NULL DEFAULT 0,
  expires_at TEXT,
  retrieval_history_json TEXT NOT NULL DEFAULT '[]',
  metadata_json TEXT NOT NULL DEFAULT '{}',
  tool_context_json TEXT NOT NULL DEFAULT '{}',
  provenance_json TEXT NOT NULL DEFAULT '[]',
  safety_flags_json TEXT NOT NULL DEFAULT '[]',
  deleted_at TEXT,
  archived INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type);
CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at);
CREATE TABLE IF NOT EXISTS memory_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  memory_id TEXT NOT NULL,
  event_type TEXT NOT NULL,
  payload_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
  cache_key TEXT PRIMARY KEY,
  model TEXT NOT NULL,
  dimension INTEGER NOT NULL,
  vector_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  last_accessed TEXT NOT NULL,
  access_count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS semantic_cache (
  id TEXT PRIMARY KEY,
  prompt TEXT NOT NULL,
  response TEXT NOT NULL,
  embedding_vector_id TEXT,
  provider TEXT,
  model TEXT,
  created_at TEXT NOT NULL,
  expires_at TEXT,
  access_count INTEGER NOT NULL DEFAULT 0,
  metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS metrics (
  key TEXT PRIMARY KEY,
  value REAL NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL
);
"""
