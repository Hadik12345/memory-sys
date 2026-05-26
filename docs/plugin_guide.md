# Plugin Guide

The plugin manifest is at `plugins/memory/manifest.json`. The manager exposes lifecycle hooks:

- `startup()`
- `shutdown()`
- `on_message(message, **context)`
- `on_event(event)`
- `on_session_start(session_id, user_id="default")`
- `on_session_end(session_id, user_id="default")`

Host apps can register public tools:

```python
from plugins.memory.memory_tools import register_memory_tools

register_memory_tools(app, manager)
```

The manager also supports `add_tool()` and `register_handler()` for dependency injection and external integrations.

