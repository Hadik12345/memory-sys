from __future__ import annotations

import re


class QualityEngine:
    """Calculates memory quality score using local heuristics for completeness and coherence."""

    def evaluate(
        self,
        *,
        confidence: float,
        importance: float,
        text: str = "",
        memory_type: str = "",
    ) -> float:
        # Heuristics for completeness (subject/verb/length details)
        completeness = 0.50
        words = text.split()
        if len(words) >= 6:
            completeness += 0.25
        if text.strip().endswith((".", "!", "?")):
            completeness += 0.15
        # Structured facts are extremely complete
        if text.startswith("{") and text.endswith("}"):
            completeness = 0.95
        elif memory_type == "identity":
            completeness = 0.90

        # Heuristics for coherence (structure, capitalization, stop words)
        coherence = 0.60
        if len(words) > 0:
            # Check capitalization of first word
            if words[0][0].isupper():
                coherence += 0.15
            # Stop word check (coherent sentences have standard glue words)
            stop_words = {"i", "my", "me", "the", "a", "an", "is", "are", "prefer", "always", "in", "at", "to", "for"}
            if any(w.lower() in stop_words for w in words):
                coherence += 0.15
            # Punctuation presence
            if re.search(r"[,;:.!?]", text):
                coherence += 0.10
        if text.startswith("{") and text.endswith("}"):
            coherence = 0.95

        completeness = max(0.0, min(1.0, completeness))
        coherence = max(0.0, min(1.0, coherence))

        # Core Quality Formula
        # quality = 0.3 * confidence + 0.3 * importance + 0.2 * completeness + 0.2 * coherence
        quality = (
            0.3 * confidence
            + 0.3 * importance
            + 0.2 * completeness
            + 0.2 * coherence
        )

        return max(0.0, min(1.0, quality))
