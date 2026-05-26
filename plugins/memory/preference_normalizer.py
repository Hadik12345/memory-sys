from __future__ import annotations

import re

PREF_MAP = {
    "taking photographs": "photography",
    "photos": "photography",
    "photographs": "photography",
    "photography": "photography",
    "coding": "programming",
    "writing code": "programming",
    "programming": "programming",
}


def normalize_preference(text: str) -> tuple[str | None, str | None]:
    """Returns (preference_key, normalized_concept) if mapped, otherwise (None, None)."""
    lowered = text.lower()
    for raw, canonical in PREF_MAP.items():
        if raw in lowered:
            return f"interest.{canonical}", canonical
    return None, None
