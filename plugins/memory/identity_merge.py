from __future__ import annotations

from typing import Any


def merge_identity(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Merge two identity structured data dictionaries.

    Rules:
    - Longer string values win
    - More complete string values win
    - Non-empty fields override empty ones
    """
    merged = dict(existing)
    for key, val in incoming.items():
        if val is None or val == "":
            continue
        existing_val = existing.get(key)
        if existing_val is None or existing_val == "":
            merged[key] = val
        else:
            # If both are strings, compare length to decide the winner
            if isinstance(existing_val, str) and isinstance(val, str):
                if len(val) > len(existing_val):
                    merged[key] = val
            else:
                merged[key] = val
    return merged
