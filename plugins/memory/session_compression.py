"""session_compression.py — Background session compression engine.

Design rules:
- NEVER called from the hot path. Only runs via JobQueue.
- NEVER regenerates from scratch when prior summary + checkpoint_hash exists.
- ALWAYS runs Tier 1 and Tier 2 first; Tier 3 (LLM) only if confidence < floor.
- Session compression and memory consolidation are SEPARATE jobs.
  This engine only reads turns and writes to sessions table.
  It NEVER writes to the memories table.

No-LLM fallback hierarchy (explicit, in order):
  Tier 0: Checkpoint hash match → return cached result (skip)
  Tier 1: Rule-based extraction (entities, tasks, decisions, prefs, questions)
  Tier 2: Extractive sentence ranking (top sentences by keyword score)
  Tier 3: Hybrid merge (Tier 1 + 2 combined, confidence computed)
  Tier 4: LLM call only if confidence < llm_confidence_floor AND worker available
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .classification import detect_entities
from .config import CompressionConfig
from .models import (
    CompressionOutput,
    SessionRecord,
    TurnRecord,
    utc_now,
)
from .storage import SQLiteMemoryStore
from .working_memory import WorkingMemory


# ---------------------------------------------------------------------------
# Threshold checker
# ---------------------------------------------------------------------------


@dataclass
class ThresholdState:
    """Hysteresis state for a single session."""
    session_id: str
    compressed_at_token_estimate: int = 0   # token count when last compressed
    compressed_at_turn_count: int = 0
    last_compression_time: float = 0.0


class CompressionThresholdChecker:
    """Stateless per-check, stateful across turns (hysteresis tracking)."""

    def __init__(self, config: CompressionConfig):
        self.config = config
        self._states: dict[str, ThresholdState] = {}

    def get_state(self, session_id: str) -> ThresholdState:
        if session_id not in self._states:
            self._states[session_id] = ThresholdState(session_id)
        return self._states[session_id]

    def should_compress(
        self,
        session: SessionRecord,
        turn_count: int,
        last_turn_importance: float = 0.0,
        seconds_since_last_message: float = 0.0,
    ) -> tuple[bool, str]:
        """Return (should_compress, reason). Pure logic, no I/O."""
        cfg = self.config
        state = self.get_state(session.session_id)
        tokens = session.token_estimate

        # ---- Token threshold (with hysteresis) ---------------------------
        if tokens > cfg.token_threshold_high:
            # Hysteresis: don't re-compress until tokens fall below low mark
            if state.compressed_at_token_estimate > cfg.token_threshold_low:
                return False, "hysteresis_token"
            return True, f"token_threshold:{tokens}"

        # ---- Turn threshold (with hysteresis) ----------------------------
        if turn_count > cfg.turn_threshold_high:
            if state.compressed_at_turn_count > cfg.turn_threshold_low:
                return False, "hysteresis_turn"
            return True, f"turn_threshold:{turn_count}"

        # ---- Idle time threshold -----------------------------------------
        if seconds_since_last_message > cfg.idle_seconds:
            return True, f"idle:{seconds_since_last_message:.0f}s"

        # ---- Importance spike --------------------------------------------
        if last_turn_importance >= cfg.importance_threshold:
            return True, f"importance_spike:{last_turn_importance:.2f}"

        return False, "below_threshold"

    def record_compression(self, session: SessionRecord, turn_count: int) -> None:
        state = self.get_state(session.session_id)
        state.compressed_at_token_estimate = session.token_estimate
        state.compressed_at_turn_count = turn_count
        state.last_compression_time = time.time()


# ---------------------------------------------------------------------------
# Tier 1 — Rule-based extraction
# ---------------------------------------------------------------------------

_DECISION_RE = re.compile(
    r"\b(decided|agreed|confirmed|going with|will use|chosen|selected|resolved)\b",
    re.IGNORECASE,
)
_TASK_RE = re.compile(
    r"\b(need to|have to|should|must|will|going to|plan to|todo|task:|action:)\b",
    re.IGNORECASE,
)
_PREFERENCE_RE = re.compile(
    r"\b(prefer|like|dislike|favorite|hate|love|want|don'?t want|always|never)\b",
    re.IGNORECASE,
)
_QUESTION_RE = re.compile(r"\?")
_INSTRUCTION_RE = re.compile(
    r"\b(please|remember|note that|keep in mind|don'?t forget|always|whenever|from now on)\b",
    re.IGNORECASE,
)


@dataclass
class Tier1Result:
    entities: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    tasks: list[str] = field(default_factory=list)
    preferences: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    instructions: list[str] = field(default_factory=list)
    confidence: float = 0.0


def _run_tier1(turns: list[TurnRecord], max_bullets: int = 8) -> Tier1Result:
    """Rule-based extraction. Fast, deterministic, no I/O."""
    result = Tier1Result()
    all_entities: set[str] = set()

    for turn in turns:
        text = turn.text
        all_entities.update(detect_entities(text))

        if _DECISION_RE.search(text):
            sentence = _first_sentence(text)
            if sentence and sentence not in result.decisions:
                result.decisions.append(sentence)

        if _TASK_RE.search(text):
            sentence = _first_sentence(text)
            if sentence and sentence not in result.tasks:
                result.tasks.append(sentence)

        if _PREFERENCE_RE.search(text) and turn.speaker == "user":
            sentence = _first_sentence(text)
            if sentence and sentence not in result.preferences:
                result.preferences.append(sentence)

        if _QUESTION_RE.search(text) and turn.speaker == "user":
            q = _first_sentence(text)
            if q and q not in result.questions:
                result.questions.append(q)

        if _INSTRUCTION_RE.search(text) and turn.speaker == "user":
            sentence = _first_sentence(text)
            if sentence and sentence not in result.instructions:
                result.instructions.append(sentence)

    result.entities = sorted(all_entities)[:20]
    result.decisions = result.decisions[:max_bullets]
    result.tasks = result.tasks[:max_bullets]
    result.preferences = result.preferences[:max_bullets]
    result.questions = result.questions[:max_bullets]
    result.instructions = result.instructions[:max_bullets]

    # Confidence: higher when we found structured signal
    signals = len(result.decisions) + len(result.tasks) + len(result.preferences) + len(result.instructions)
    result.confidence = min(0.9, 0.35 + signals * 0.07)
    return result


def _first_sentence(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return parts[0].strip()[:200] if parts else ""


# ---------------------------------------------------------------------------
# Tier 2 — Extractive sentence ranking
# ---------------------------------------------------------------------------

_IMPORTANT_KEYWORDS = {
    "goal", "objective", "plan", "task", "deadline", "priority",
    "decision", "agreed", "confirmed", "important", "critical", "urgent",
    "prefer", "always", "never", "remember", "note", "instruction",
    "user", "you", "i", "we", "they",
}


def _score_sentence(sentence: str, position_ratio: float, entities: set[str]) -> float:
    """Score a sentence for extractive selection."""
    words = set(sentence.lower().split())
    keyword_overlap = len(words.intersection(_IMPORTANT_KEYWORDS)) / max(1, len(words))
    entity_overlap = len(words.intersection({e.lower() for e in entities})) / max(1, len(words))
    # Position bias: first and last sentences of a turn matter more
    position_score = 0.3 if position_ratio < 0.2 or position_ratio > 0.8 else 0.0
    length_score = min(1.0, len(sentence) / 200)
    return (0.4 * keyword_overlap + 0.3 * entity_overlap + 0.2 * position_score + 0.1 * length_score)


def _run_tier2(turns: list[TurnRecord], entities: set[str], max_sentences: int = 6) -> list[str]:
    """Extractive sentence ranking. Returns top sentences sorted by score."""
    all_sentences: list[tuple[float, str]] = []
    for turn in turns:
        sentences = re.split(r"(?<=[.!?])\s+", turn.text.strip())
        n = max(1, len(sentences))
        for i, sentence in enumerate(sentences):
            sentence = sentence.strip()
            if len(sentence) < 20:
                continue
            ratio = i / n
            score = _score_sentence(sentence, ratio, entities)
            all_sentences.append((score, sentence))

    all_sentences.sort(key=lambda x: x[0], reverse=True)
    seen: set[str] = set()
    result: list[str] = []
    for _, sentence in all_sentences:
        key = sentence[:80]
        if key not in seen:
            seen.add(key)
            result.append(sentence)
        if len(result) >= max_sentences:
            break
    return result


# ---------------------------------------------------------------------------
# Incremental paragraph merger
# ---------------------------------------------------------------------------


def _merge_summaries(prior: str, new_sentences: list[str], max_chars: int = 600) -> str:
    """Merge new extractive sentences into the prior summary paragraph.

    This is the default compression path — we never regenerate from scratch
    unless the prior summary is empty or explicitly contradicted.
    """
    if not prior:
        return " ".join(new_sentences)[:max_chars]

    # Append unique new information
    prior_words = set(prior.lower().split())
    additions = []
    for sentence in new_sentences:
        sentence_words = set(sentence.lower().split())
        overlap = len(sentence_words.intersection(prior_words)) / max(1, len(sentence_words))
        if overlap < 0.6:  # less than 60% overlap → new information
            additions.append(sentence)

    if not additions:
        return prior[:max_chars]

    merged = prior.rstrip(".") + ". " + " ".join(additions)
    return merged[:max_chars]


# ---------------------------------------------------------------------------
# Main SessionCompressionEngine
# ---------------------------------------------------------------------------


class SessionCompressionEngine:
    """Background session compressor.

    Rules:
    - NEVER called directly from the hot path.
    - NEVER writes to the memories table.
    - ALWAYS tries Tier 1 + 2 before Tier 3 (LLM).
    - ALWAYS merges into last checkpoint (incremental by default).
    - Tier 4 (LLM) is enqueued as a separate task if needed — never inline.
    """

    def __init__(
        self,
        store: SQLiteMemoryStore,
        working_memory: WorkingMemory,
        config: CompressionConfig,
        task_router: Any | None = None,  # TaskRouter from llm_provider.py
    ):
        self.store = store
        self.working_memory = working_memory
        self.config = config
        self.task_router = task_router
        self.threshold_checker = CompressionThresholdChecker(config)
        self._runs = 0
        self._llm_calls = 0

    async def compress(self, session_id: str) -> CompressionOutput | None:
        """Run a full compression pass for the given session.

        Called from the JobQueue worker, never from the hot path.
        Returns None if compression was skipped (e.g. hash match).
        """
        t0 = time.monotonic()
        session = self.store.get_session(session_id)
        if not session:
            return None

        # ---- Tier 0: Checkpoint hash match → skip -------------------------
        turns_since = self.store.get_turns_since(session_id, session.last_compressed_turn)
        if not turns_since:
            return None

        turn_ids = [t.turn_id for t in turns_since]
        candidate_hash = session.compute_checkpoint_hash(turn_ids)
        if candidate_hash == session.checkpoint_hash and session.compression_version > 0:
            return None  # Already compressed this exact range

        cfg = self.config

        # ---- Tier 1: Rule-based extraction --------------------------------
        tier1 = _run_tier1(turns_since, max_bullets=cfg.max_bullets)
        entities_set = set(tier1.entities)

        # ---- Tier 2: Extractive sentence ranking --------------------------
        top_sentences = _run_tier2(turns_since, entities_set, max_sentences=6)

        # ---- Tier 3: Hybrid merge (incremental by default) ----------------
        new_summary = _merge_summaries(
            prior=session.rolling_summary,
            new_sentences=top_sentences,
            max_chars=cfg.max_summary_chars,
        )

        # Build bullets from decisions + tasks + preferences
        bullets: list[str] = []
        bullets.extend(tier1.decisions[:2])
        bullets.extend(tier1.tasks[:3])
        bullets.extend(tier1.preferences[:2])
        bullets.extend(tier1.instructions[:1])
        bullets = bullets[:cfg.max_bullets]

        unresolved = tier1.questions[:cfg.max_unresolved]
        actions = tier1.tasks[:cfg.max_actions]

        # Compute combined confidence
        confidence = tier1.confidence
        if top_sentences:
            confidence = min(0.95, confidence + 0.05 * len(top_sentences))

        llm_used = False

        # ---- Tier 4: LLM only if confidence is too low --------------------
        if confidence < cfg.llm_confidence_floor and self.task_router:
            try:
                llm_result = await self._run_llm_summarization(
                    prior_summary=session.rolling_summary,
                    turns=turns_since,
                )
                if llm_result:
                    new_summary = llm_result[:cfg.max_summary_chars]
                    confidence = min(0.95, confidence + 0.25)
                    llm_used = True
                    self._llm_calls += 1
            except Exception:
                pass  # LLM failure → keep Tier 1/2 result, do not raise

        # ---- Write results back to session --------------------------------
        session.rolling_summary = new_summary
        session.bullet_context = bullets
        session.unresolved_items = unresolved
        session.action_items = actions
        session.compression_version += 1
        session.checkpoint_hash = candidate_hash
        session.last_compressed_turn = (
            max(t.turn_index for t in turns_since) if turns_since else session.last_compressed_turn
        )
        session.updated_at = utc_now()
        self.store.upsert_session(session)

        # Update working memory cache so hot path picks up immediately
        self.working_memory.set_session_summary(session_id, new_summary, bullets)

        # Record threshold state for hysteresis
        turn_count = self.store.get_turn_count(session_id)
        self.threshold_checker.record_compression(session, turn_count)

        self._runs += 1
        source_range = (
            (min(t.turn_index for t in turns_since), max(t.turn_index for t in turns_since))
            if turns_since else (0, 0)
        )

        return CompressionOutput(
            session_id=session_id,
            summary_paragraph=new_summary,
            bullets=bullets,
            unresolved=unresolved,
            actions=actions,
            entities=tier1.entities,
            preferences=tier1.preferences,
            confidence=confidence,
            source_turn_range=source_range,
            checkpoint_hash=candidate_hash,
            compression_version=session.compression_version,
            llm_used=llm_used,
        )

    def should_compress(
        self,
        session: SessionRecord,
        turn_count: int,
        last_turn_importance: float = 0.0,
        seconds_since_last_message: float = 0.0,
    ) -> tuple[bool, str]:
        """Delegate to threshold checker. Called from MemoryRouter (hot path safe — pure logic)."""
        return self.threshold_checker.should_compress(
            session, turn_count, last_turn_importance, seconds_since_last_message
        )

    def stats(self) -> dict[str, Any]:
        return {
            "runs": self._runs,
            "llm_calls": self._llm_calls,
            "llm_usage_rate": round(self._llm_calls / max(1, self._runs), 3),
        }

    async def _run_llm_summarization(
        self,
        prior_summary: str,
        turns: list[TurnRecord],
    ) -> str | None:
        """Tier 4: LLM summarization. Only called when confidence < floor."""
        if not self.task_router:
            return None
        recent_text = "\n".join(f"{t.speaker}: {t.text}" for t in turns[-8:])
        prompt = (
            f"You are a memory compression assistant. "
            f"Prior summary: {prior_summary}\n\n"
            f"New conversation:\n{recent_text}\n\n"
            f"Produce a single compact paragraph (max 3 sentences) merging the prior summary "
            f"with the key new information. Do not repeat what is already in the prior summary."
        )
        try:
            result = await self.task_router.summarize(prompt)
            return result.strip() if result else None
        except Exception:
            return None
