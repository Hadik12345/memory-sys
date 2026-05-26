from __future__ import annotations


class ImportanceEngine:
    """Scores how useful a candidate is likely to be for long-term memory."""

    TYPE_WEIGHTS = {
        "identity": 0.35,
        "preference": 0.25,
        "goal": 0.20,
        "procedural": 0.20,
        "episodic": 0.16,
        "working": 0.12,
        "temporary": 0.08,
        "ignore": 0.0,
    }
    PERSISTENCE_MARKERS = {"always", "never", "important", "remember", "favorite", "prefer"}

    def score(
        self,
        text: str,
        memory_type: str,
        *,
        entity_count: int = 0,
        repeated_mentions: int = 0,
    ) -> float:
        lowered = text.lower()
        if memory_type == "ignore":
            return 0.01 if text.strip() else 0.0

        score = self.TYPE_WEIGHTS.get(memory_type, 0.10)
        score += 0.10  # recency: this was just said
        score += min(0.10, entity_count * 0.035)
        if repeated_mentions > 0:
            score += min(0.10, repeated_mentions * 0.05)
        if any(marker in lowered for marker in self.PERSISTENCE_MARKERS):
            score += 0.10
        if memory_type == "preference" and any(word in lowered for word in ("favorite", "always prefer", "really like")):
            score += 0.08
        if len(text.strip()) < 8:
            score *= 0.25
        return max(0.0, min(1.0, score))
