from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


class ConfidenceEngine:
    """Combines independent local signals into the qwen escalation gate."""

    def score(
        self,
        *,
        rule_confidence: float = 0.0,
        entity_confidence: float = 0.0,
        classifier_confidence: float = 0.0,
        semantic_consistency: float = 0.0,
        text: str = "",
        source_type: str = "message",
        explicit_confirmed: bool = False,
        has_structured_facts: bool = False,
        is_stable: bool = True,
    ) -> float:
        # 1. Start low baseline (around 0.20 instead of stuck at 0.55)
        score = 0.20
        
        # 2. Strong rule boosts (e.g., strong rule matches like 0.95)
        if rule_confidence >= 0.95:
            score += 0.35
        elif rule_confidence > 0.0:
            score += rule_confidence * 0.25
            
        # 3. Entity presence boosts
        if entity_confidence > 0.0:
            score += entity_confidence * 0.15
            
        # 4. Classifier confidence boosts
        if classifier_confidence > 0.0:
            score += classifier_confidence * 0.15
            
        # 5. Semantic consistency / deduplication boosts
        if semantic_consistency > 0.0:
            score += semantic_consistency * 0.10
            
        # 6. Confirmation / Source type boosts
        if explicit_confirmed or (text and any(word in text.lower() for word in ["fact:", "indeed", "correct", "confirm"])):
            score += 0.20
        if str(source_type).lower() in {"system", "tool"}:
            score += 0.10
            
        # 7. Structured facts boosts
        if has_structured_facts:
            score += 0.15
            
        # 8. Ambiguity penalties (subtract for uncertainty/weak evidence)
        if text:
            lowered = text.lower()
            if any(word in lowered for word in ["maybe", "might", "possibly", "i think", "not sure", "not certain"]):
                score -= 0.25
            if len(lowered.split()) < 4:
                score -= 0.10
                
        # 9. Transient penalty
        if not is_stable:
            score -= 0.15
            
        # Clamp to [0, 1]
        final_score = max(0.0, min(1.0, score))
        return final_score

    @classmethod
    def log_histogram(cls, confidences: list[float]) -> str:
        """Helper to print a text-based histogram of confidence values for debugging."""
        bins = [0] * 10
        for c in confidences:
            idx = min(9, int(c * 10))
            bins[idx] += 1
        lines = ["--- Confidence Distribution ---"]
        for i in range(10):
            bar = "*" * bins[i]
            lines.append(f"{i/10:.1f}-{(i+1)/10:.1f}: {bar} ({bins[i]})")
        lines.append("--------------------------------")
        result = "\n".join(lines)
        logger.info(result)
        return result
