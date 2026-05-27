from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter
from typing import Iterable, Protocol

from .confidence_engine import ConfidenceEngine
from .dedup_engine import DedupEngine, MiniLMEmbeddingService, normalize_for_hash
from .nlp_engine import FastMemoryEngine
from .importance_engine import ImportanceEngine
from .qwen_fallback import QwenFallback
from .schemas import MemoryCandidate, PipelineMetricsSnapshot
from .config import MEMORY_FLAGS
from .ignore_engine import should_ignore
from .identity_merge import merge_identity
from .validation import validate_memory
from .quality_engine import QualityEngine

logger = logging.getLogger(__name__)


class ExistingMemoryStore(Protocol):
    def query(self, memory_types=None, user_id: str | None = None, limit: int = 100): ...
    def find_by_identity_key(self, identity_key: str, user_id: str): ...


class PipelineMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.messages_processed = 0
        self.rule_hits = 0
        self.qwen_calls = 0
        self.duplicates_prevented = 0
        self.latencies_ms: list[float] = []
        self.type_distribution: Counter[str] = Counter()

    def record(
        self,
        *,
        memory_type: str,
        latency_ms: float,
        rule_hit: bool,
        qwen_called: bool,
        duplicate: bool,
    ) -> None:
        with self._lock:
            self.messages_processed += 1
            self.type_distribution[memory_type] += 1
            if rule_hit:
                self.rule_hits += 1
            if qwen_called:
                self.qwen_calls += 1
            if duplicate:
                self.duplicates_prevented += 1
            self.latencies_ms.append(latency_ms)
            if len(self.latencies_ms) > 1000:
                self.latencies_ms = self.latencies_ms[-1000:]

    def snapshot(self) -> PipelineMetricsSnapshot:
        with self._lock:
            average_latency = (
                sum(self.latencies_ms) / len(self.latencies_ms)
                if self.latencies_ms
                else 0.0
            )
            qwen_percentage = (
                (self.qwen_calls / self.messages_processed) * 100.0
                if self.messages_processed
                else 0.0
            )
            return PipelineMetricsSnapshot(
                messages_processed=self.messages_processed,
                rule_hits=self.rule_hits,
                qwen_calls=self.qwen_calls,
                qwen_percentage=round(qwen_percentage, 2),
                average_latency_ms=round(average_latency, 2),
                duplicates_prevented=self.duplicates_prevented,
                memory_type_distribution=dict(self.type_distribution),
            )


class MemoryPipeline:
    """Local-first memory classification and extraction pipeline with quality gating."""

    CONFIDENCE_THRESHOLD = 0.75

    def __init__(
        self,
        *,
        store: ExistingMemoryStore | None = None,
        qwen_fallback: QwenFallback | None = None,
        embedding_service: MiniLMEmbeddingService | None = None,
        nlp_engine: FastMemoryEngine | None = None,
    ) -> None:
        self.store = store
        self.nlp_engine = nlp_engine or FastMemoryEngine()
        self.importance_engine = ImportanceEngine()
        self.confidence_engine = ConfidenceEngine()
        self.quality_engine = QualityEngine()
        self.embedding_service = embedding_service or MiniLMEmbeddingService()
        self.dedup_engine = DedupEngine(self.embedding_service)
        self.qwen_fallback = qwen_fallback or QwenFallback()
        self.metrics = PipelineMetrics()
        self.classifier = None
        self.entity_extractor = None

    def process(
        self,
        text: str,
        *,
        user_id: str = "default",
        existing_items: Iterable | None = None,
    ) -> list[MemoryCandidate]:
        started = time.monotonic()
        
        # 1. Normalize Input
        normalized = " ".join(text.lower().strip().split())

        # 2. Ignore Filter (fuzzy checks)
        ignored = False
        if MEMORY_FLAGS.get("fuzzy_ignore", True):
            if should_ignore(text):
                ignored = True

        if ignored:
            latency_ms = (time.monotonic() - started) * 1000
            self.metrics.record(
                memory_type="ignore",
                latency_ms=latency_ms,
                rule_hit=False,
                qwen_called=False,
                duplicate=False,
            )
            if self.store:
                self.store.increment_metric("ignored_messages")
            candidate = MemoryCandidate(
                content=normalized,
                memory_type="ignore",
                importance=0.0,
                confidence=0.95,
                should_store=False,
                source="local",
            )
            if MEMORY_FLAGS.get("debug_pipeline", False):
                from .memory_debug import trace_memory_pipeline
                trace_memory_pipeline(text, normalized=normalized, ignored=True, memory_type="ignore", confidence=0.95, quality=0.0, duplicate=False, action="DROP")
            return [candidate]

        # 3. Call GLiNER NLP Engine
        import os
        system = os.getenv("MEMORY_EXTRACTION_SYSTEM", "gliner").strip().lower()
        use_gliner_env = os.getenv("USE_GLINER", "").strip().lower()

        entities = []
        if system != "legacy" and use_gliner_env not in ("false", "0", "no", "off"):
            try:
                entities = self.nlp_engine.process(text)
            except Exception as e:
                logger.error("nlp_engine predict failed: %s", e)
                entities = []
            
        # Error Handling: If gliner fails, default to episodic storage mode or legacy fallback
        if not entities:
            if self.classifier is None:
                from .memory_classifier import MemoryClassifier
                self.classifier = MemoryClassifier()
            if self.entity_extractor is None:
                from .entity_extractor import SpacyEntityExtractor
                self.entity_extractor = SpacyEntityExtractor()
                
            rule_result = self.classifier.rules.classify(text)
            classification = self.classifier.classify(text)
            entity_result = self.entity_extractor.extract(text)
            
            memory_type = classification.memory_type
            if rule_result.confidence >= 0.95:
                memory_type = rule_result.memory_type
            elif classification.confidence < self.CONFIDENCE_THRESHOLD:
                if rule_result.confidence > 0:
                    memory_type = rule_result.memory_type
                    
            confidence = max(classification.confidence, rule_result.confidence)
            
            # If the legacy classifier found no strong rules and wants to IGNORE this,
            # we default to safe "episodic" candidate as requested by the modernized design.
            if memory_type == "ignore" and rule_result.confidence < 0.90:
                candidate = MemoryCandidate(
                    content=text,
                    memory_type="episodic",
                    importance=0.45,
                    confidence=0.50,
                    should_store=True,
                    source="local",
                )
                latency_ms = (time.monotonic() - started) * 1000
                self.metrics.record(
                    memory_type="episodic",
                    latency_ms=latency_ms,
                    rule_hit=False,
                    qwen_called=False,
                    duplicate=False,
                )
                return [candidate]
            
            # Quality Gate Bypass (Task 1: rule_result.confidence >= 0.90)
            bypass_quality = (rule_result.confidence >= 0.90)
            
            # 6. Quality Gate
            quality = 1.0
            if not bypass_quality and memory_type != "ignore":
                quality = self.quality_engine.evaluate(
                    confidence=confidence,
                    importance=confidence * 0.4 + 0.3,
                    text=text,
                    memory_type=memory_type,
                )
                if quality < 0.45:
                    if self.store:
                        self.store.increment_metric("quality_rejections")
                    latency_ms = (time.monotonic() - started) * 1000
                    self.metrics.record(
                        memory_type="ignore",
                        latency_ms=latency_ms,
                        rule_hit=rule_result.confidence > 0,
                        qwen_called=False,
                        duplicate=False,
                    )
                    candidate = MemoryCandidate(
                        content=normalized,
                        memory_type="ignore",
                        importance=0.0,
                        confidence=confidence,
                        should_store=False,
                        source="local",
                    )
                    return [candidate]

            # 7. Validation Checks
            valid = True
            if MEMORY_FLAGS.get("fragment_reject", True):
                valid = validate_memory(text)
                
            if not valid:
                if self.store:
                    self.store.increment_metric("fragment_rejections")
                latency_ms = (time.monotonic() - started) * 1000
                self.metrics.record(
                    memory_type="ignore",
                    latency_ms=latency_ms,
                    rule_hit=rule_result.confidence > 0,
                    qwen_called=False,
                    duplicate=False,
                )
                candidate = MemoryCandidate(
                    content=normalized,
                    memory_type="ignore",
                    importance=0.0,
                    confidence=confidence,
                    should_store=False,
                    source="local",
                )
                return [candidate]

            # Parse entities and structure
            identity_key = entity_result.identity_key
            structured_data = entity_result.structured_data
            
            # Check duplicate / Identity merge
            duplicate_of = None
            duplicate = False
            
            existing = list(existing_items) if existing_items is not None else self._load_existing(user_id)
            
            if memory_type == "identity" and identity_key and MEMORY_FLAGS.get("identity_merge", True):
                if self.store and hasattr(self.store, "find_by_identity_key"):
                    existing_identity = self.store.find_by_identity_key(identity_key, user_id)
                    if existing_identity:
                        merged_data = merge_identity(existing_identity.structured_data, structured_data)
                        content_str = json.dumps(merged_data, sort_keys=True)
                        structured_data = merged_data
                        duplicate_of = existing_identity.id
                        duplicate = True
                        if self.store:
                            self.store.increment_metric("identity_merges")
            
            content_str = text if not duplicate else content_str
            
            if not duplicate and memory_type != "ignore":
                embedding = self.embedding_service.embed(content_str)
                dedup_result = self.dedup_engine.find_duplicate(
                    content_str, existing, embedding=embedding, memory_type=memory_type
                )
                if dedup_result and dedup_result.duplicate_of:
                    duplicate_of = dedup_result.duplicate_of
                    duplicate = True
            else:
                embedding = self.embedding_service.embed(content_str)

            importance = self.importance_engine.score(
                text,
                memory_type,
                entity_count=len(entity_result.entities),
                repeated_mentions=1 if duplicate else 0,
            )

            should_store = self._should_store(memory_type, importance, confidence, rule_result.confidence)

            # Qwen escalation
            qwen_called = False
            if confidence < self.CONFIDENCE_THRESHOLD and self._should_escalate(memory_type, text, rule_result.confidence):
                qwen_called = True
                try:
                    fallback = self.qwen_fallback.classify(text)
                    memory_type = fallback["memory_type"]
                    importance = max(importance, float(fallback["importance"]))
                    should_store = bool(fallback["should_store"]) and memory_type != "ignore"
                    confidence = max(confidence, 0.76 if should_store else 0.72)
                except Exception:
                    pass

            candidate = MemoryCandidate(
                content=content_str if should_store else normalized,
                memory_type=memory_type,
                importance=importance,
                confidence=confidence,
                entities=[ent.get("text", "") if isinstance(ent, dict) else str(ent) for ent in entity_result.entities],
                keywords=classification.keywords,
                should_store=should_store,
                source="qwen" if qwen_called else "local",
                embedding=embedding,
                duplicate_of=duplicate_of,
                identity_key=identity_key,
                structured_data=structured_data,
            )

            latency_ms = (time.monotonic() - started) * 1000
            self.metrics.record(
                memory_type=candidate.memory_type,
                latency_ms=latency_ms,
                rule_hit=rule_result.confidence > 0,
                qwen_called=qwen_called,
                duplicate=duplicate,
            )
            return [candidate]

        # 4. Map entities to memory types and group them
        mapped_entities: dict[str, list[dict[str, Any]]] = {}
        for ent in entities:
            label = ent["label"]
            
            if label in {"user_name", "user_occupation", "user_school"}:
                mtype = "identity"
            elif label in {"preference_topic", "preference_value"}:
                mtype = "preference"
            elif label in {"goal_task", "goal_deadline"}:
                mtype = "goal"
            elif label in {"procedure_step"}:
                mtype = "procedural"
            else:
                mtype = "episodic"
                
            if mtype not in mapped_entities:
                mapped_entities[mtype] = []
            mapped_entities[mtype].append(ent)

        if not mapped_entities:
            candidate = MemoryCandidate(
                content=text,
                memory_type="episodic",
                importance=0.45,
                confidence=0.50,
                should_store=True,
                source="local",
            )
            latency_ms = (time.monotonic() - started) * 1000
            self.metrics.record(
                memory_type="episodic",
                latency_ms=latency_ms,
                rule_hit=False,
                qwen_called=False,
                duplicate=False,
            )
            return [candidate]

        candidates = []
        existing = list(existing_items) if existing_items is not None else self._load_existing(user_id)

        for mtype, group in mapped_entities.items():
            content_str = ""
            structured_data = {}
            identity_key = None
            ent_list = [ent["text"] for ent in group]
            score = max((ent["score"] for ent in group), default=0.75)
            
            if mtype == "identity":
                name_ent = next((ent for ent in group if ent["label"] == "user_name"), None)
                occ_ent = next((ent for ent in group if ent["label"] == "user_occupation"), None)
                sch_ent = next((ent for ent in group if ent["label"] == "user_school"), None)
                
                if name_ent:
                    name_val = name_ent["text"]
                    content_str = f"My name is {name_val}"
                    identity_key = "person.name"
                    structured_data = {"full": name_val, "first": name_val.split()[0] if name_val else "", "last": ""}
                elif occ_ent:
                    occ_val = occ_ent["text"]
                    content_str = f"I work as a {occ_val}"
                    identity_key = "person.role"
                    structured_data = {"role": occ_val, "full": occ_val}
                elif sch_ent:
                    sch_val = sch_ent["text"]
                    content_str = f"I study at {sch_val}"
                    identity_key = "person.school"
                    structured_data = {"school": sch_val, "full": sch_val}
                else:
                    content_str = text
            elif mtype == "preference":
                topic_ent = next((ent for ent in group if ent["label"] == "preference_topic"), None)
                val_ent = next((ent for ent in group if ent["label"] == "preference_value"), None)
                if topic_ent and val_ent:
                    content_str = f"I prefer {topic_ent['text']} with {val_ent['text']}"
                elif topic_ent:
                    content_str = f"I prefer {topic_ent['text']}"
                else:
                    content_str = group[0]["text"]
            elif mtype == "goal":
                task_ent = next((ent for ent in group if ent["label"] == "goal_task"), None)
                deadline_ent = next((ent for ent in group if ent["label"] == "goal_deadline"), None)
                if task_ent and deadline_ent:
                    content_str = f"Finish {task_ent['text']} by {deadline_ent['text']}"
                elif task_ent:
                    content_str = f"I need to {task_ent['text']}"
                else:
                    content_str = group[0]["text"]
            elif mtype == "procedural":
                content_str = f"Always use workflow: {group[0]['text']}"
            else:
                content_str = text
                
            if not content_str:
                content_str = text
                
            # Score importance & confidence
            importance = self.importance_engine.score(content_str, mtype, entity_count=len(group))
            confidence = max(0.75, score)
            
            # Check duplicate
            embedding = self.embedding_service.embed(content_str)
            duplicate_of = None
            duplicate = False
            
            dedup_result = self.dedup_engine.find_duplicate(
                content_str, existing, embedding=embedding, memory_type=mtype
            )
            if dedup_result and dedup_result.duplicate_of:
                duplicate_of = dedup_result.duplicate_of
                duplicate = True
                
            cand = MemoryCandidate(
                content=content_str,
                memory_type=mtype,
                importance=importance,
                confidence=confidence,
                entities=ent_list,
                keywords=[ent["label"] for ent in group],
                should_store=True,
                source="gliner",
                embedding=embedding,
                duplicate_of=duplicate_of,
                identity_key=identity_key,
                structured_data=structured_data,
            )
            candidates.append(cand)
            
            latency_ms = (time.monotonic() - started) * 1000
            self.metrics.record(
                memory_type=mtype,
                latency_ms=latency_ms,
                rule_hit=False,
                qwen_called=False,
                duplicate=duplicate,
            )

        return candidates

    def stats(self) -> dict[str, object]:
        snapshot = self.metrics.snapshot()
        return {
            "messages_processed": snapshot.messages_processed,
            "rule_hits": snapshot.rule_hits,
            "qwen_calls": snapshot.qwen_calls,
            "qwen_percentage": snapshot.qwen_percentage,
            "average_latency_ms": snapshot.average_latency_ms,
            "duplicates_prevented": snapshot.duplicates_prevented,
            "memory_type_distribution": snapshot.memory_type_distribution,
        }

    def _load_existing(self, user_id: str) -> list:
        if self.store is None:
            return []
        try:
            return self.store.query(user_id=user_id, limit=1000)
        except Exception:
            logger.exception("Failed to load existing memories for dedup")
            return []

    @staticmethod
    def _candidate_content(text: str, facts: dict) -> str:
        if facts:
            return json.dumps(facts, sort_keys=True)
        return " ".join(text.strip().split())

    @staticmethod
    def _semantic_consistency(memory_type: str, dedup_similarity: float) -> float:
        if memory_type == "ignore":
            return 0.85
        if dedup_similarity > 0:
            return max(0.65, min(1.0, dedup_similarity))
        return 0.72

    @staticmethod
    def _should_store(memory_type: str, importance: float, confidence: float, rule_confidence: float) -> bool:
        if memory_type == "ignore":
            return False
        if rule_confidence >= 0.95:
            return True
        return importance >= 0.18 or (importance >= 0.12 and confidence >= 0.55)

    @staticmethod
    def _should_escalate(memory_type: str, text: str, rule_confidence: float) -> bool:
        if rule_confidence >= 0.95:
            return False
        if memory_type == "ignore":
            return False
        lowered = text.lower()
        if len(lowered.split()) <= 3:
            return False
        if any(marker in lowered for marker in ("maybe", "might", "i think", "not sure", "remember")):
            return True
        padded = f" {lowered} "
        return memory_type in {"temporary", "episodic"} and any(token in padded for token in (" i ", " my ", " me "))
