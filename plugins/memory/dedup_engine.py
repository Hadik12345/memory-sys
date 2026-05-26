from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import threading
from difflib import SequenceMatcher
from typing import Iterable, Protocol

from .schemas import DedupResult

logger = logging.getLogger(__name__)


class MemoryLike(Protocol):
    id: str
    normalized_content: str
    content: str
    metadata: dict


def normalize_for_hash(text: str) -> str:
    return " ".join(text.strip().lower().split())


class MiniLMEmbeddingService:
    """Singleton wrapper around all-MiniLM-L6-v2 with deterministic fallback and local caching."""

    _instance: "MiniLMEmbeddingService | None" = None
    _instance_lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
        return cls._instance

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        *,
        dimension: int = 384,
        local_files_only: bool | None = None,
    ) -> None:
        if self._initialized:
            return
        self.model_name = model_name
        self.dimension = dimension
        self.local_files_only = (
            os.getenv("MEMORY_MINILM_LOCAL_ONLY", "1") == "1"
            if local_files_only is None
            else local_files_only
        )
        self._model = None
        self._load_attempted = False
        self._model_lock = threading.Lock()
        
        # Local caching of embeddings to avoid re-computing vectors for same texts
        self._embedding_cache: dict[str, list[float]] = {}
        self._cache_lock = threading.Lock()
        
        self._initialized = True

    def embed(self, text: str) -> list[float]:
        normalized = normalize_for_hash(text)
        with self._cache_lock:
            if normalized in self._embedding_cache:
                return self._embedding_cache[normalized]
                
        model = self._get_model()
        if model is None:
            vector = self._hash_embed(normalized)
        else:
            vector = model.encode([normalized], normalize_embeddings=True)[0]
            vector = [float(value) for value in vector.tolist()]
            
        with self._cache_lock:
            self._embedding_cache[normalized] = vector
        return vector

    def batch_embed(self, texts: list[str]) -> list[list[float]]:
        results: list[list[float]] = []
        to_compute: list[str] = []
        to_compute_idx: list[int] = []
        
        # Check cache first
        for idx, text in enumerate(texts):
            normalized = normalize_for_hash(text)
            with self._cache_lock:
                cached = self._embedding_cache.get(normalized)
            if cached:
                results.append(cached)
            else:
                results.append([])
                to_compute.append(normalized)
                to_compute_idx.append(idx)
                
        if to_compute:
            model = self._get_model()
            if model is None:
                computed = [self._hash_embed(t) for t in to_compute]
            else:
                vectors = model.encode(to_compute, normalize_embeddings=True)
                computed = [[float(value) for value in vector.tolist()] for vector in vectors]
                
            for idx, normalized, vector in zip(to_compute_idx, to_compute, computed):
                with self._cache_lock:
                    self._embedding_cache[normalized] = vector
                results[idx] = vector
                
        return results

    @staticmethod
    def similarity(a: list[float] | None, b: list[float] | None) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
        norm_b = math.sqrt(sum(y * y for y in b)) or 1.0
        return max(-1.0, min(1.0, dot / (norm_a * norm_b)))

    def _get_model(self):
        if self._model is not None:
            return self._model
        if self._load_attempted:
            return None
        with self._model_lock:
            if self._model is not None:
                return self._model
            if self._load_attempted:
                return None
            self._load_attempted = True
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(
                    self.model_name,
                    local_files_only=self.local_files_only,
                )
            except Exception as exc:
                logger.info("MiniLM unavailable, using hash embeddings: %s", exc)
                self._model = None
            return self._model

    def _hash_embed(self, text: str) -> list[float]:
        buckets = [0.0] * self.dimension
        tokens = re.findall(r"[a-z0-9']+", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            buckets[idx] += sign
        norm = math.sqrt(sum(value * value for value in buckets)) or 1.0
        return [value / norm for value in buckets]


class DedupEngine:
    def __init__(
        self,
        embedding_service: MiniLMEmbeddingService | None = None,
        *,
        fuzzy_threshold: float = 96.0,
        embedding_threshold: float = 0.95,
    ) -> None:
        self.embedding_service = embedding_service or MiniLMEmbeddingService()
        self.fuzzy_threshold = fuzzy_threshold
        self.embedding_threshold = embedding_threshold
        
        # Type-specific semantic thresholds (identity is stricter, episodic slightly looser)
        self.thresholds = {
            "identity": 0.98,
            "preference": 0.96,
            "procedural": 0.96,
            "goal": 0.94,
            "episodic": 0.92,
            "working": 0.92,
            "temporary": 0.92,
            "ignore": 0.92,
        }

    def find_duplicate(
        self,
        text: str,
        existing_items: Iterable[MemoryLike],
        *,
        embedding: list[float] | None = None,
        memory_type: str = "episodic",
    ) -> DedupResult:
        normalized = normalize_for_hash(text)
        exact_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        items = list(existing_items)
        
        # 1. Exact hash check
        for item in items:
            item_normalized = normalize_for_hash(item.normalized_content or item.content)
            item_hash = hashlib.sha256(item_normalized.encode("utf-8")).hexdigest()
            if item_hash == exact_hash:
                return DedupResult(item.id, 1.0, "exact_hash")

        # 2. Normalized fuzzy match
        best_fuzzy: tuple[str | None, float] = (None, 0.0)
        for item in items:
            ratio = self._fuzzy_ratio(normalized, normalize_for_hash(item.normalized_content or item.content))
            if ratio > best_fuzzy[1]:
                best_fuzzy = (item.id, ratio)
        if best_fuzzy[0] and best_fuzzy[1] >= self.fuzzy_threshold:
            return DedupResult(best_fuzzy[0], best_fuzzy[1] / 100.0, "fuzzy")

        # 3. Semantic match using cached/precomputed embeddings
        candidate_embedding = embedding or self.embedding_service.embed(normalized)
        best_semantic: tuple[str | None, float] = (None, 0.0)
        
        # Fetch type-specific threshold
        threshold = self.thresholds.get(memory_type, self.embedding_threshold)
        
        for item in items:
            # Re-use already computed embedding from memory record metadata if present
            item_embedding = None
            if hasattr(item, "metadata") and isinstance(item.metadata, dict):
                item_embedding = item.metadata.get("embedding")
                if not item_embedding:
                    item_embedding = item.metadata.get("memory_pipeline", {}).get("embedding")
            
            # If not precomputed/batch-loaded, get from singleton cache (so we do not recompute in loop)
            if not item_embedding:
                item_content = item.normalized_content or item.content
                item_embedding = self.embedding_service.embed(item_content)
                
            similarity = self.embedding_service.similarity(candidate_embedding, item_embedding)
            if similarity > best_semantic[1]:
                best_semantic = (item.id, similarity)
                
        if best_semantic[0] and best_semantic[1] > threshold:
            return DedupResult(best_semantic[0], best_semantic[1], "embedding")
            
        return DedupResult(similarity=max(best_fuzzy[1] / 100.0, best_semantic[1]))

    @staticmethod
    def _fuzzy_ratio(a: str, b: str) -> float:
        try:
            from rapidfuzz import fuzz

            return float(fuzz.ratio(a, b))
        except Exception:
            return SequenceMatcher(None, a, b).ratio() * 100.0
