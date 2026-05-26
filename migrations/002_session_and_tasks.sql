-- Migration 002: Session layer, turn records, task records, background job queue
-- All statements use IF NOT EXISTS / ON CONFLICT so this migration is idempotent.

-- -------------------------------------------------------------------------
-- sessions: rolling compression artifacts for each live session
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS sessions (
  session_id             TEXT PRIMARY KEY,
  user_id                TEXT NOT NULL DEFAULT 'default',
  created_at             TEXT NOT NULL,
  updated_at             TEXT NOT NULL,
  rolling_summary        TEXT NOT NULL DEFAULT '',
  bullet_context_json    TEXT NOT NULL DEFAULT '[]',
  unresolved_items_json  TEXT NOT NULL DEFAULT '[]',
  action_items_json      TEXT NOT NULL DEFAULT '[]',
  current_topic          TEXT,
  compression_version    INTEGER NOT NULL DEFAULT 0,
  checkpoint_hash        TEXT NOT NULL DEFAULT '',
  last_compressed_turn   INTEGER NOT NULL DEFAULT 0,
  token_estimate         INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_sessions_user     ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_updated  ON sessions(updated_at);

-- -------------------------------------------------------------------------
-- turns: per-message records within a session
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS turns (
  turn_id          TEXT PRIMARY KEY,
  session_id       TEXT NOT NULL REFERENCES sessions(session_id),
  speaker          TEXT NOT NULL,   -- 'user' | 'assistant' | 'system'
  text             TEXT NOT NULL,
  normalized_text  TEXT NOT NULL DEFAULT '',
  token_count      INTEGER NOT NULL DEFAULT 0,
  embedding_status TEXT NOT NULL DEFAULT 'pending',
  importance_score REAL NOT NULL DEFAULT 0.5,
  turn_index       INTEGER NOT NULL DEFAULT 0,
  timestamp        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_turns_session      ON turns(session_id);
CREATE INDEX IF NOT EXISTS idx_turns_session_idx  ON turns(session_id, turn_index);
CREATE INDEX IF NOT EXISTS idx_turns_embed_status ON turns(embedding_status);
CREATE INDEX IF NOT EXISTS idx_turns_ts           ON turns(timestamp);

-- -------------------------------------------------------------------------
-- tasks: agent work items with priority and lifecycle status
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS tasks (
  task_id     TEXT PRIMARY KEY,
  agent_type  TEXT NOT NULL,
  status      TEXT NOT NULL DEFAULT 'pending',
  input_json  TEXT NOT NULL DEFAULT '{}',
  output_json TEXT,
  priority    INTEGER NOT NULL DEFAULT 2,
  created_at  TEXT NOT NULL,
  updated_at  TEXT NOT NULL,
  error       TEXT
);

CREATE INDEX IF NOT EXISTS idx_tasks_status   ON tasks(status);
CREATE INDEX IF NOT EXISTS idx_tasks_priority ON tasks(priority, created_at);
CREATE INDEX IF NOT EXISTS idx_tasks_agent    ON tasks(agent_type, status);

-- -------------------------------------------------------------------------
-- background_jobs: persistent job queue for the JobQueue implementation
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS background_jobs (
  job_id        TEXT PRIMARY KEY,   -- sha256(job_type + payload_hash)[:16]
  job_type      TEXT NOT NULL,
  status        TEXT NOT NULL DEFAULT 'pending',
  payload_json  TEXT NOT NULL DEFAULT '{}',
  priority      INTEGER NOT NULL DEFAULT 2,
  retry_count   INTEGER NOT NULL DEFAULT 0,
  max_retries   INTEGER NOT NULL DEFAULT 2,
  created_at    TEXT NOT NULL,
  started_at    TEXT,
  completed_at  TEXT,
  error         TEXT,
  checkpoint    TEXT              -- optional mid-job resume state (JSON string)
);

CREATE INDEX IF NOT EXISTS idx_bgjobs_status   ON background_jobs(status, priority, created_at);
CREATE INDEX IF NOT EXISTS idx_bgjobs_type     ON background_jobs(job_type, status);
CREATE INDEX IF NOT EXISTS idx_bgjobs_created  ON background_jobs(created_at);
