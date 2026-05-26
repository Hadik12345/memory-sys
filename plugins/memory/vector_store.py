from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np


class VectorStore(Protocol):
    def add(self, vector_id: str, vector: list[float], metadata: dict | None = None) -> None: ...
    def delete(self, vector_id: str) -> None: ...
    def search(self, vector: list[float], top_k: int = 10, filter_ids: Iterable[str] | None = None) -> list[tuple[str, float]]: ...
    def save(self) -> None: ...
    def count(self) -> int: ...


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


class NumpyVectorStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.file = self.path / "vectors.json"
        self.vectors: dict[str, list[float]] = {}
        self.metadata: dict[str, dict] = {}
        if self.file.exists():
            payload = json.loads(self.file.read_text(encoding="utf-8"))
            self.vectors = payload.get("vectors", {})
            self.metadata = payload.get("metadata", {})

    def add(self, vector_id: str, vector: list[float], metadata: dict | None = None) -> None:
        self.vectors[vector_id] = [float(v) for v in vector]
        self.metadata[vector_id] = metadata or {}

    def delete(self, vector_id: str) -> None:
        self.vectors.pop(vector_id, None)
        self.metadata.pop(vector_id, None)

    def search(self, vector: list[float], top_k: int = 10, filter_ids: Iterable[str] | None = None) -> list[tuple[str, float]]:
        if not self.vectors:
            return []
        query = np.asarray(vector, dtype=np.float32)
        allowed = set(filter_ids) if filter_ids else None
        scored: list[tuple[str, float]] = []
        for vector_id, stored in self.vectors.items():
            if allowed is not None and vector_id not in allowed:
                continue
            stored_vector = np.asarray(stored, dtype=np.float32)
            if query.shape != stored_vector.shape:
                continue
            score = cosine_similarity(query, stored_vector)
            scored.append((vector_id, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def save(self) -> None:
        payload = {"vectors": self.vectors, "metadata": self.metadata}
        self.file.write_text(json.dumps(payload), encoding="utf-8")

    def count(self) -> int:
        return len(self.vectors)


class FaissVectorStore:
    def __init__(self, path: Path, dimension: int):
        import faiss  # type: ignore

        self.faiss = faiss
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.index_file = self.path / "faiss.index"
        self.meta_file = self.path / "faiss_meta.json"
        self.dimension = dimension
        self.ids: list[str] = []
        self.metadata: dict[str, dict] = {}
        if self.index_file.exists() and self.meta_file.exists():
            self.index = faiss.read_index(str(self.index_file))
            payload = json.loads(self.meta_file.read_text(encoding="utf-8"))
            self.ids = payload.get("ids", [])
            self.metadata = payload.get("metadata", {})
        else:
            self.index = faiss.IndexFlatIP(dimension)

    def add(self, vector_id: str, vector: list[float], metadata: dict | None = None) -> None:
        arr = np.asarray([vector], dtype=np.float32)
        self.faiss.normalize_L2(arr)
        if vector_id in self.ids:
            self.delete(vector_id)
        self.index.add(arr)
        self.ids.append(vector_id)
        self.metadata[vector_id] = metadata or {}

    def delete(self, vector_id: str) -> None:
        if vector_id not in self.ids:
            return
        kept = [(vid, self.metadata.get(vid, {})) for vid in self.ids if vid != vector_id]
        vectors = [self.reconstruct(vid) for vid, _ in kept]
        self.index = self.faiss.IndexFlatIP(self.dimension)
        self.ids = []
        self.metadata = {}
        for (vid, meta), vector in zip(kept, vectors):
            self.add(vid, vector, meta)

    def reconstruct(self, vector_id: str) -> list[float]:
        idx = self.ids.index(vector_id)
        return self.index.reconstruct(idx).tolist()

    def search(self, vector: list[float], top_k: int = 10, filter_ids: Iterable[str] | None = None) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        arr = np.asarray([vector], dtype=np.float32)
        self.faiss.normalize_L2(arr)
        scores, indices = self.index.search(arr, min(top_k * 4, len(self.ids)))
        allowed = set(filter_ids) if filter_ids else None
        results: list[tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            vector_id = self.ids[idx]
            if allowed is not None and vector_id not in allowed:
                continue
            results.append((vector_id, float(score)))
            if len(results) >= top_k:
                break
        return results

    def save(self) -> None:
        self.faiss.write_index(self.index, str(self.index_file))
        self.meta_file.write_text(json.dumps({"ids": self.ids, "metadata": self.metadata}), encoding="utf-8")

    def count(self) -> int:
        return len(self.ids)


def create_vector_store(path: Path, dimension: int, prefer_faiss: bool = True) -> VectorStore:
    if prefer_faiss:
        try:
            return FaissVectorStore(path, dimension)
        except Exception:
            pass
    return NumpyVectorStore(path)
