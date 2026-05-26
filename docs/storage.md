# Storage Documentation

SQLite tables:

- `memories`: unified memory item schema.
- `memory_events`: append-only audit events.
- `embeddings`: local embedding cache.
- `semantic_cache`: cached reasoning responses.
- `metrics`: counters for observability.

Migration SQL lives in `migrations/001_initial.sql`. The store supports transactions, backup snapshots, compaction, soft delete, hard delete, and query filters by type, date, session, user, and tag.

