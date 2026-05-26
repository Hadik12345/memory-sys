from __future__ import annotations

import re


def validate_memory(content: str) -> bool:
    """Validate a candidate memory string.

    Returns False if it is a low-quality fragment, e.g.:
    - Less than 8 characters
    - Less than 3 words
    - Incomplete/cut-off endings like "I'm", "I", "My"
    - Contains only entity/capitalized tokens without supporting words
    """
    cleaned = content.strip()
    if len(cleaned) < 8:
        return False

    words = cleaned.split()
    if len(words) < 3:
        return False

    # Check for incomplete endings
    lowered = cleaned.lower()
    if lowered.endswith((" i'm", " i", " my")):
        return False
    if lowered in ("i'm", "i", "my"):
        return False

    # Check if only entity/capitalized words are present (e.g. "Hardik Singh")
    # But do not reject structured JSON identity strings
    if cleaned.startswith("{") and cleaned.endswith("}"):
        return True

    capitalized = [w for w in words if w[0].isupper() and w.lower() not in ("i'm", "i", "my")]
    if len(capitalized) == len(words):
        # Only capitalized words (likely just a name or title fragment)
        return False

    # Check if it looks like a partial chunk (e.g. starts or ends with ellipses or cut off)
    if cleaned.startswith("...") or cleaned.endswith("..."):
        return False

    return True
