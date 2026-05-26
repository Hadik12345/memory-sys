# Public Memory API

Primary entrypoint:

```python
from plugins.memory import MemoryManager

manager = MemoryManager()
await manager.startup()
```

Important methods:

- `write_memory(content, memory_type=None, **context)`
- `read_memory(memory_id)`
- `search_memory(query, memory_types=None, user_id=None, top_k=None)`
- `update_memory(memory_id, **updates)`
- `delete_memory(memory_id, hard=False)`
- `summarize_memory(memory_ids=None, user_id="default")`
- `consolidate_memory(user_id="default")`
- `decay_memory()`
- `pin_memory(memory_id)` and `unpin_memory(memory_id)`
- `export_memory(path=None, user_id=None)`
- `import_memory(payload_or_path)`
- `list_recent_memory(limit=25, memory_type=None, user_id=None)`
- `get_entity_profile(entity, user_id="default")`
- `get_preference_profile(user_id="default")`
- `get_statistics()`

All core read/write/search/decay functionality works without cloud APIs.

