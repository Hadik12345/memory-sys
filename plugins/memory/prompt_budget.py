"""prompt_budget.py — Hard token budget controller for context injection.

This module is called synchronously on the hot path.
It contains NO I/O, NO LLM calls, NO async operations.
All token estimates use char // 4 (no tokenizer dependency).

Budget allocation order (highest priority first):
  1. Summary paragraph (rolling session summary)
  2. Bullet context (session state bullets)
  3. Retrieved memories (top-k, sorted by score)
  4. Entity snapshot
  5. Unresolved items
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import PromptBudgetConfig
from .models import SearchResult


def _estimate_tokens(text: str) -> int:
    """Fast char/4 token estimate. No deps, no I/O."""
    return max(0, len(text) // 4)


@dataclass
class PackedContext:
    """The assembled prompt context after budget enforcement."""

    text: str
    sections_used: list[str] = field(default_factory=list)
    tokens_used: int = 0
    tokens_budget: int = 1800
    truncated: bool = False

    @property
    def utilization_pct(self) -> float:
        return round(100 * self.tokens_used / max(1, self.tokens_budget), 1)


class PromptBudgetController:
    """Assembles and enforces a hard token budget for the injected context.

    Call pack_context() on every hot path request.
    The result contains a ready-to-inject string that fits within the budget.
    """

    def __init__(self, config: PromptBudgetConfig | None = None):
        self.config = config or PromptBudgetConfig()

    def pack_context(
        self,
        summary: str = "",
        bullets: list[str] | None = None,
        memories: list[SearchResult] | None = None,
        entity_snapshot: str = "",
        unresolved: list[str] | None = None,
    ) -> PackedContext:
        """Pack all context sections respecting per-section and total budgets.

        Sections are allocated in priority order. If a section exceeds its
        budget, it is truncated (bullets pruned from tail, memories by score).
        """
        bullets = bullets or []
        memories = memories or []
        unresolved = unresolved or []

        cfg = self.config
        total_budget = cfg.max_total_tokens - cfg.reserve_tokens
        used = 0
        parts: list[str] = []
        sections_used: list[str] = []
        truncated = False

        # ---- Section 1: Summary paragraph --------------------------------
        if summary:
            allowed = min(cfg.summary_token_budget, total_budget - used)
            truncated_summary = self._truncate_to_tokens(summary, allowed)
            if truncated_summary:
                parts.append(f"[Session Summary]\n{truncated_summary}")
                sections_used.append("summary")
                used += _estimate_tokens(truncated_summary)
                if truncated_summary != summary:
                    truncated = True

        # ---- Section 2: Bullet context -----------------------------------
        if bullets:
            allowed = min(cfg.bullets_token_budget, total_budget - used)
            packed_bullets, bullet_truncated = self._pack_bullets(bullets, allowed)
            if packed_bullets:
                parts.append(f"[Context]\n{packed_bullets}")
                sections_used.append("bullets")
                used += _estimate_tokens(packed_bullets)
                if bullet_truncated:
                    truncated = True

        # ---- Section 3: Retrieved memories (sorted by score) -------------
        if memories:
            allowed = min(cfg.memories_token_budget, total_budget - used)
            packed_memories, mem_truncated = self._pack_memories(memories, allowed)
            if packed_memories:
                parts.append(f"[Relevant Memory]\n{packed_memories}")
                sections_used.append("memories")
                used += _estimate_tokens(packed_memories)
                if mem_truncated:
                    truncated = True

        # ---- Section 4: Entity snapshot ----------------------------------
        if entity_snapshot:
            allowed = min(cfg.entities_token_budget, total_budget - used)
            truncated_entity = self._truncate_to_tokens(entity_snapshot, allowed)
            if truncated_entity:
                parts.append(f"[Active Entity]\n{truncated_entity}")
                sections_used.append("entities")
                used += _estimate_tokens(truncated_entity)
                if truncated_entity != entity_snapshot:
                    truncated = True

        # ---- Section 5: Unresolved items ---------------------------------
        if unresolved:
            allowed = min(cfg.unresolved_token_budget, total_budget - used)
            packed_unresolved, ur_truncated = self._pack_bullets(unresolved, allowed)
            if packed_unresolved:
                parts.append(f"[Open Questions]\n{packed_unresolved}")
                sections_used.append("unresolved")
                used += _estimate_tokens(packed_unresolved)
                if ur_truncated:
                    truncated = True

        context_text = "\n\n".join(parts)
        return PackedContext(
            text=context_text,
            sections_used=sections_used,
            tokens_used=used,
            tokens_budget=total_budget,
            truncated=truncated,
        )

    def estimate_tokens(self, text: str) -> int:
        return _estimate_tokens(text)

    def fits_in_budget(self, text: str) -> bool:
        budget = self.config.max_total_tokens - self.config.reserve_tokens
        return _estimate_tokens(text) <= budget

    # ------------------------------------------------------------------
    # Private helpers — all pure computation, no I/O
    # ------------------------------------------------------------------

    def _truncate_to_tokens(self, text: str, token_budget: int) -> str:
        if token_budget <= 0:
            return ""
        max_chars = token_budget * 4
        if len(text) <= max_chars:
            return text
        return text[:max_chars].rsplit(" ", 1)[0]  # word-boundary truncation

    def _pack_bullets(self, bullets: list[str], token_budget: int) -> tuple[str, bool]:
        """Pack bullets until budget is exhausted. Prune from the tail."""
        if token_budget <= 0 or not bullets:
            return "", False
        lines: list[str] = []
        used = 0
        truncated = False
        for bullet in bullets:
            line = f"• {bullet}"
            cost = _estimate_tokens(line)
            if used + cost > token_budget:
                truncated = True
                break
            lines.append(line)
            used += cost
        return "\n".join(lines), truncated

    def _pack_memories(self, memories: list[SearchResult], token_budget: int) -> tuple[str, bool]:
        """Pack retrieved memories sorted by final_score descending."""
        if token_budget <= 0 or not memories:
            return "", False
        sorted_memories = sorted(memories, key=lambda r: r.final_score, reverse=True)
        lines: list[str] = []
        used = 0
        truncated = False
        for result in sorted_memories:
            item = result.item
            text = item.summary or item.content
            label = f"[{item.memory_type}:{result.final_score:.2f}]"
            line = f"{label} {text}"
            cost = _estimate_tokens(line)
            if used + cost > token_budget:
                truncated = True
                break
            lines.append(line)
            used += cost
        return "\n".join(lines), truncated

    def section_budgets(self) -> dict[str, int]:
        """Return per-section token budgets for diagnostics."""
        return {
            "summary": self.config.summary_token_budget,
            "bullets": self.config.bullets_token_budget,
            "memories": self.config.memories_token_budget,
            "entities": self.config.entities_token_budget,
            "unresolved": self.config.unresolved_token_budget,
            "reserve": self.config.reserve_tokens,
            "total": self.config.max_total_tokens,
        }
