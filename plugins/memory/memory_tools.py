from __future__ import annotations

from .memory_manager import MemoryManager


def register_memory_tools(app: object, manager: MemoryManager) -> None:
    """Register memory tools on host apps exposing add_tool(name, callable)."""

    add_tool = getattr(app, "add_tool", None)
    if not callable(add_tool):
        raise TypeError("Host app must expose add_tool(name, callable)")
    for name, fn in manager.tools.items():
        add_tool(name, fn)

