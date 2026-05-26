from __future__ import annotations

import re

from .models import MemoryType

ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9_\-]{2,}\b")


def normalize_content(text: str) -> str:
    return " ".join(text.strip().lower().split())


def detect_entities(text: str) -> list[str]:
    return sorted(set(ENTITY_RE.findall(text)))[:40]


def detect_tags(text: str) -> list[str]:
    lowered = text.lower()
    tags: list[str] = []
    keywords = {
        "preference": ["prefer", "like", "dislike", "favorite", "style", "format"],
        "procedure": ["always", "workflow", "steps", "process", "tool", "habit"],
        "goal": ["goal", "plan", "todo", "finish", "build"],
        "identity": ["i am", "my name", "i work", "i live"],
        "correction": ["actually", "correction", "not anymore", "instead"],
    }
    for tag, words in keywords.items():
        if any(word in lowered for word in words):
            tags.append(tag)
    return tags


def classify_memory_type(text: str, explicit: MemoryType | str | None = None) -> MemoryType:
    if explicit:
        return explicit if isinstance(explicit, MemoryType) else MemoryType(explicit)
    lowered = text.lower()
    tags = detect_tags(text)
    if "preference" in tags or any(word in lowered for word in ["prefer", "favorite", "like it when", "i like", "communication style", "format"]):
        return MemoryType.PREFERENCE
    if any(word in lowered for word in ["workflow", "procedure", "steps", "always use", "tool sequence"]):
        return MemoryType.PROCEDURAL
    if any(word in lowered for word in ["is true", "fact:", "my name", "i am", "i live", "i work"]):
        return MemoryType.SEMANTIC
    return MemoryType.EPISODIC


def estimate_importance(text: str, memory_type: MemoryType, tags: list[str]) -> float:
    score = 0.35
    score += min(len(text) / 2000, 0.15)
    if memory_type in {MemoryType.SEMANTIC, MemoryType.PREFERENCE, MemoryType.PROCEDURAL}:
        score += 0.2
    if {"identity", "preference", "procedure", "goal"}.intersection(tags):
        score += 0.15
    if any(marker in text.lower() for marker in ["important", "remember", "critical", "never forget"]):
        score += 0.25
    return min(1.0, score)


def estimate_confidence(text: str, source_type: str, explicit_confirmed: bool = False) -> float:
    score = 0.55
    if explicit_confirmed:
        score += 0.25
    if source_type in {"system", "tool"}:
        score += 0.1
    if any(word in text.lower() for word in ["maybe", "might", "possibly", "i think"]):
        score -= 0.15
    return max(0.05, min(1.0, score))
