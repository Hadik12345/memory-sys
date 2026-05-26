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
    
    # Precedence order: identity > preference > procedural > goal > semantic/episodic > temporary > ignore
    
    # 1. Identity Check
    identity_patterns = [
        r"\bmy name is\b",
        r"\bi live in\b",
        r"\bi work (?:at|for|in)\b",
        r"\bi study (?:in|at)\b",
        r"\bi am in (?:class|grade)\b",
        r"\bi am a\s+[a-z0-9_.-]{2,30}\b",
    ]
    if any(re.search(pat, lowered) for pat in identity_patterns):
        # Prevent transient states like "i am hungry" or "i am tired"
        transients = {"hungry", "tired", "sleepy", "sad", "happy", "angry", "bored", "hot", "cold", "busy", "here", "there"}
        if not any(f"i am {t}" in lowered or f"i'm {t}" in lowered for t in transients):
            return MemoryType.IDENTITY

    # 2. Preference Check
    tags = detect_tags(text)
    if "preference" in tags or any(word in lowered for word in ["prefer", "favorite", "like it when", "i like", "communication style", "format"]):
        return MemoryType.PREFERENCE

    # 3. Procedural Check
    if any(word in lowered for word in ["workflow", "procedure", "steps", "always use", "tool sequence"]):
        return MemoryType.PROCEDURAL

    # 4. Goal Check
    if "goal" in tags or any(word in lowered for word in ["need to", "have to", "goal", "todo", "deadline", "due", "submit"]):
        return MemoryType.GOAL

    # 5. Semantic Check
    if any(word in lowered for word in ["is true", "fact:"]):
        return MemoryType.SEMANTIC

    # 6. Temporary Check
    if any(word in lowered for word in ["for now", "right now", "temporarily", "this session"]):
        return MemoryType.TEMPORARY

    # 7. Ignore Check
    if any(word in lowered for word in ["hello", "thanks", "okay", "hi", "hey"]):
        return MemoryType.IGNORE

    return MemoryType.EPISODIC


def estimate_importance(text: str, memory_type: MemoryType, tags: list[str]) -> float:
    score = 0.20
    score += min(len(text) / 2000, 0.15)
    
    # Scoring adjustments based on memory types
    if memory_type == MemoryType.IDENTITY:
        score += 0.35
    elif memory_type == MemoryType.PREFERENCE:
        score += 0.25
    elif memory_type == MemoryType.GOAL:
        score += 0.20
    elif memory_type in {MemoryType.SEMANTIC, MemoryType.PROCEDURAL}:
        score += 0.16
    elif memory_type == MemoryType.WORKING:
        score += 0.12
    elif memory_type == MemoryType.TEMPORARY:
        score += 0.08
    
    if {"identity", "preference", "procedure", "goal"}.intersection(tags):
        score += 0.10
    if any(marker in text.lower() for marker in ["important", "remember", "critical", "never forget", "always", "never", "favorite", "prefer"]):
        score += 0.15
        
    return max(0.0, min(1.0, score))


def estimate_confidence(text: str, source_type: str, explicit_confirmed: bool = False) -> float:
    # Calibration to spread naturally without fixed 0.55 baseline
    score = 0.20
    lowered = text.lower()
    if explicit_confirmed:
        score += 0.25
    if str(source_type).lower() in {"system", "tool"}:
        score += 0.10
    
    # Check identity strong rules
    if any(marker in lowered for marker in ["my name is", "i live in", "i work at", "i work for", "i study at"]):
        score += 0.35
    elif any(marker in lowered for marker in ["favorite", "always prefer", "always use"]):
        score += 0.25
    elif any(marker in lowered for marker in ["need to", "have to", "deadline"]):
        score += 0.15
        
    if any(word in lowered for word in ["maybe", "might", "possibly", "i think", "not sure", "not certain"]):
        score -= 0.20
        
    return max(0.05, min(1.0, score))
