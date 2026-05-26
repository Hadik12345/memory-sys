-- Migration 003: Canonical Identity Facts support
-- All statements use IF NOT EXISTS / ON CONFLICT / errors handled gracefully.

ALTER TABLE memories ADD COLUMN identity_key TEXT;
ALTER TABLE memories ADD COLUMN structured_data_json TEXT NOT NULL DEFAULT '{}';

CREATE INDEX IF NOT EXISTS idx_memories_identity ON memories(identity_key);
