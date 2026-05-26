from __future__ import annotations

import re
from difflib import SequenceMatcher

IGNORE_TERMS = {
    "hello",
    "helo",
    "heloo",
    "hi",
    "hey",
    "thanks",
    "thank you",
    "okay",
    "ok",
    "cool",
    "nice",
    "good",
    "sure",
}


def normalize_ignore_text(text: str) -> str:
    """Normalize input text: lowercase, strip punctuation, collapse whitespace."""
    lowered = text.lower().strip()
    cleaned = re.sub(r"[^\w\s]", "", lowered)
    return " ".join(cleaned.split())


def should_ignore(text: str, fuzzy_enabled: bool = True) -> bool:
    """Check if normalized input matches or fuzzy matches any IGNORE_TERMS at >= 90 ratio."""
    norm = normalize_ignore_text(text)
    if not norm:
        return True
    if norm in IGNORE_TERMS:
        return True

    if not fuzzy_enabled:
        return False

    # Try fuzzy matching using rapidfuzz
    try:
        from rapidfuzz import fuzz

        for term in IGNORE_TERMS:
            if fuzz.ratio(norm, term) >= 90.0:
                return True
    except Exception:
        # Fall back to SequenceMatcher
        for term in IGNORE_TERMS:
            ratio = SequenceMatcher(None, norm, term).ratio() * 100.0
            if ratio >= 90.0:
                return True

    return False
