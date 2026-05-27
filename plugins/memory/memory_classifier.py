from __future__ import annotations

import re
from collections import Counter

from .schemas import ClassificationResult, RuleResult


IGNORE_EXACT = {
    "hi",
    "hello",
    "hey",
    "thanks",
    "thank you",
    "ok",
    "okay",
    "cool",
    "nice",
    "bye",
    "goodbye",
}

REMEMBER_MARKERS = {"always", "never", "important", "remember", "prefer", "favorite"}


class RuleEngine:
    """Fast deterministic rules loaded dynamically from config/rules.json."""

    def __init__(self) -> None:
        self._strong_patterns: list[tuple[str, str, re.Pattern[str], list[str]]] = []
        self._weak_patterns: list[tuple[str, str, re.Pattern[str], list[str]]] = []
        self._load_rules()

    def _load_rules(self) -> None:
        import json
        from pathlib import Path
        
        rules_path = Path(__file__).resolve().parents[2] / "config" / "rules.json"
        if not rules_path.exists():
            rules_path = Path("config/rules.json")
            
        if rules_path.exists():
            try:
                with open(rules_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    
                for rule in data.get("strong_patterns", []):
                    self._strong_patterns.append(
                        (rule["memory_type"], rule["name"], re.compile(rule["pattern"], re.I), rule["keywords"])
                    )
                    
                for rule in data.get("weak_patterns", []):
                    self._weak_patterns.append(
                        (rule["memory_type"], rule["name"], re.compile(rule["pattern"], re.I), rule["keywords"])
                    )
                return
            except Exception as e:
                print(f"Warning: Failed to load rules.json: {e}")

        # Fallback if json fails
        self._strong_patterns = [
            # Safe name capture: 'i go by / people call me / ...' stops at conjunctions
            ("identity", "name_go_by", re.compile(
                r"\b(?:i go by|people call me|people know me as|they call me|everyone calls me)\s+"
                r"([a-z.'-]+(?:\s+[a-z.'-]+){0,2})"
                r"(?=\s+(?:and|but|or|also)|\s*[.!?,]|$)", re.I), ["name"]),
            # Safe 'i am / i'm' name capture: excludes emotion adjectives and progressive verbs
            ("identity", "name_iam", re.compile(
                r"\b(?:i'm|i am)\s+"
                r"(?!(?:a|an)\s+(?:bit|little|very|quite|sort|kind|really|pretty|already)\s)"
                r"(?!(?:a|an)\s+(?:anxious|sad|happy|worried|tired|nervous|excited|bored|fine|okay|afraid|scared|confused|upset)\b)"
                r"(?!(?:feeling|going|doing|trying|working|looking|not|still|also|currently)\s)"
                r"([a-z.'-]+(?:\s+[a-z.'-]+){0,2})"
                r"(?=\s+(?:and|but|or|also)|\s*[.!?,]|$)", re.I), ["name"]),
            # Family relation identity
            ("identity", "family_relation", re.compile(
                r"\bmy\s+(?:father|mother|dad|mom|brother|sister|son|daughter|husband|wife|grandfather|grandmother|uncle|aunt|cousin|parent|parents)\s+"
                r"(?:is|is named|is called|goes by|name is)\s+([a-z.'-]+(?:\s+[a-z.'-]+){0,3})\b", re.I), ["family", "identity"]),
            # Goal: I have an exam/test/deadline
            ("goal", "have_exam", re.compile(
                r"\bi\s+have\s+(?:an?\s+)?(?:exam|test|quiz|assignment|homework|project|interview|meeting|deadline|submission|presentation|viva|midterm|final)\b", re.I), ["goal", "deadline"]),
        ]
        self._weak_patterns = []

    def classify(self, text: str) -> RuleResult:
        normalized = " ".join(text.lower().strip().split())
        if not normalized:
            return RuleResult("ignore", 0.95, matched_rule="empty")
        if normalized in IGNORE_EXACT:
            return RuleResult("ignore", 0.95, matched_rule="ignore_exact")
        if self._is_low_value_question(normalized):
            return RuleResult("ignore", 0.82, matched_rule="low_value_question")

        for memory_type, name, pattern, keywords in self._strong_patterns:
            if pattern.search(text):
                return RuleResult(memory_type, 0.95, keywords, name)
        for memory_type, name, pattern, keywords in self._weak_patterns:
            if pattern.search(text):
                return RuleResult(memory_type, 0.70, keywords, name)
        return RuleResult("ignore", 0.0)

    @staticmethod
    def _is_low_value_question(normalized: str) -> bool:
        if len(normalized.split()) <= 2 and normalized.endswith("?"):
            return True
        question_start = normalized.startswith(("what ", "who ", "when ", "where ", "why ", "how ", "can you ", "could you "))
        self_reference = any(token in normalized for token in (" i ", " my ", " me ", " mine "))
        return question_start and not self_reference


class MemoryClassifier:
    """Rule-first classifier with a conservative heuristic fallback."""

    def __init__(self) -> None:
        self.rules = RuleEngine()
        
        # Load keywords dynamically from external file
        import json
        from pathlib import Path
        
        keyword_path = Path(__file__).resolve().parents[2] / "config" / "keywords.json"
        
        # Check relative to working directory in case it's run from another context
        if not keyword_path.exists():
            keyword_path = Path("config/keywords.json")
            
        loaded = False
        if keyword_path.exists():
            try:
                with open(keyword_path, "r", encoding="utf-8") as f:
                    raw_map = json.load(f)
                    self._keyword_map = {k: set(v) for k, v in raw_map.items()}
                    loaded = True
            except Exception:
                pass
                
        if not loaded:
            self._keyword_map = {
                "identity": {"name", "class", "grade", "school", "college", "work", "live", "from", "mentor"},
                "preference": {"prefer", "favorite", "like", "love", "hate", "dislike", "style", "short", "concise"},
                "goal": {"need", "have", "goal", "plan", "todo", "deadline", "due", "submit", "finish"},
                "procedural": {"always", "never", "workflow", "steps", "process", "procedure", "use"},
                "temporary": {"today", "now", "currently", "temporary", "session"},
            }

    def classify(self, text: str, rule_result: RuleResult | None = None) -> ClassificationResult:
        rule_result = rule_result or self.rules.classify(text)
        if rule_result.confidence >= 0.95:
            return ClassificationResult(
                rule_result.memory_type,
                rule_result.confidence,
                rule_result.keywords,
                source="rule",
            )

        lowered = text.lower()
        tokens = re.findall(r"[a-z0-9']+", lowered)
        counts: Counter[str] = Counter()
        keywords: list[str] = list(rule_result.keywords)
        for memory_type, words in self._keyword_map.items():
            hits = sorted(set(tokens).intersection(words))
            if hits:
                counts[memory_type] += len(hits)
                keywords.extend(hits)

        if rule_result.confidence > 0:
            counts[rule_result.memory_type] += 2

        if not counts:
            if self._looks_like_memory_statement(lowered):
                # Check for stable self identity facts
                if any(re.search(pat, lowered) for pat in [r"\bi am a\s+", r"\bi live in\b", r"\bi work at\b", r"\bi work for\b"]):
                    return ClassificationResult("identity", 0.72, ["identity"], source="classifier")
                return ClassificationResult("episodic", 0.58, [], source="classifier")
            if any(token in f" {lowered} " for token in (" i ", " my ", " me ", " we ", " our ")):
                # If first person self-statement contains stable work/live/identity claims
                if any(re.search(pat, lowered) for pat in [r"\bi am\b", r"\bi live\b", r"\bi work\b", r"\bi study\b"]):
                    return ClassificationResult("identity", 0.65, ["identity"], source="classifier")
                return ClassificationResult("temporary", 0.52, [], source="classifier")
            if self._looks_like_named_fact(text):
                return ClassificationResult("episodic", 0.66, ["named-fact"], source="classifier")
            return ClassificationResult("ignore", 0.78 if len(tokens) < 8 else 0.62, [], source="classifier")

        # Enforce strict precedence order: identity > preference > procedural > goal > semantic/episodic > temporary > ignore
        precedence = ["identity", "preference", "procedural", "goal", "semantic", "episodic", "temporary", "ignore"]
        memory_type = min(counts.keys(), key=lambda t: (-counts[t], precedence.index(t) if t in precedence else 99))
        score = counts[memory_type]

        # Natural calibration of confidence (not stuck at 0.55)
        confidence = min(0.95, 0.25 + (score * 0.12) + (rule_result.confidence * 0.30))
        
        if memory_type == "temporary" and any(marker in lowered for marker in REMEMBER_MARKERS):
            memory_type = "preference"
            confidence = max(confidence, 0.72)
        return ClassificationResult(memory_type, confidence, sorted(set(keywords))[:20], source="classifier")

    @staticmethod
    def _looks_like_memory_statement(lowered: str) -> bool:
        first_person = any(token in f" {lowered} " for token in (" i ", " my ", " me ", " we ", " our "))
        past_or_fact = any(token in lowered for token in (" was ", " were ", " is ", " joined ", " built ", " made "))
        return first_person and past_or_fact

    @staticmethod
    def _looks_like_named_fact(text: str) -> bool:
        proper_tokens = re.findall(r"\b[A-Z][A-Za-z0-9'&.-]{2,}\b", text)
        fact_verbs = re.search(r"\b(?:is|are|uses|use|has|have|runs|works|supports|built|made)\b", text, re.I)
        return len(proper_tokens) >= 2 and bool(fact_verbs)
