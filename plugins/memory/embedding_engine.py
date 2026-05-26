from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol

from .config import EmbeddingConfig
from .storage import SQLiteMemoryStore


class EmbeddingProvider(Protocol):
    async def embed(self, text: str) -> list[float]: ...
    async def batch_embed(self, texts: list[str]) -> list[list[float]]: ...
    async def warmup(self) -> None: ...
    async def health_check(self) -> bool: ...
    def cache_embedding(self, text: str, vector: list[float]) -> None: ...
    async def embedding_dimension(self) -> int: ...
    def metadata(self) -> dict: ...


class OllamaEmbeddingProvider:
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self._dimension: int | None = None
        self._last_health = 0.0
        self._healthy = False

    async def embed(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embed_sync, text)

    async def batch_embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.config.batch_size):
            batch = texts[start:start + self.config.batch_size]
            vectors.extend(await asyncio.gather(*(self.embed(text) for text in batch)))
        return vectors

    async def warmup(self) -> None:
        vector = await self.embed(self.config.warmup_text)
        self._dimension = len(vector)

    async def health_check(self) -> bool:
        if time.time() - self._last_health < 10:
            return self._healthy
        self._last_health = time.time()
        try:
            await asyncio.to_thread(self._request_json, "/api/tags", {})
            self._healthy = True
        except Exception:
            self._healthy = False
        return self._healthy

    def cache_embedding(self, text: str, vector: list[float]) -> None:
        self._dimension = len(vector)

    async def embedding_dimension(self) -> int:
        if self._dimension:
            return self._dimension
        try:
            await self.warmup()
        except Exception:
            self._dimension = self.config.fallback_dimension
        return self._dimension

    def metadata(self) -> dict:
        return {
            "provider": "ollama",
            "endpoint": self.config.ollama_endpoint,
            "model": self.config.model,
            "dimension": self._dimension,
            "quantized_model_support": True,
            "gpu_support": "managed_by_ollama",
            "cpu_fallback": "managed_by_ollama",
        }

    def _embed_sync(self, text: str) -> list[float]:
        payload = {"model": self.config.model, "prompt": text}
        last_error: Exception | None = None
        for attempt in range(self.config.retries + 1):
            try:
                data = self._request_json("/api/embeddings", payload)
                vector = data.get("embedding")
                if vector is None:
                    data = self._request_json("/api/embed", {"model": self.config.model, "input": text})
                    embeddings = data.get("embeddings") or []
                    vector = embeddings[0] if embeddings else None
                if not vector:
                    raise RuntimeError("Ollama returned no embedding vector")
                self._dimension = len(vector)
                return [float(v) for v in vector]
            except Exception as exc:
                last_error = exc
                time.sleep(min(2 ** attempt, 4))
        raise RuntimeError(f"Ollama embedding failed after retries: {last_error}") from last_error

    def _request_json(self, path: str, payload: dict) -> dict:
        url = self.config.ollama_endpoint.rstrip("/") + path
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        if path == "/api/tags":
            request = urllib.request.Request(url, headers={"Content-Type": "application/json"}, method="GET")
        with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))


class HashEmbeddingProvider:
    """Deterministic local fallback used for tests and degraded offline operation."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    async def embed(self, text: str) -> list[float]:
        buckets = [0.0] * self.dimension
        tokens = " ".join(text.lower().split()).split()
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            buckets[idx] += sign
        norm = math.sqrt(sum(value * value for value in buckets)) or 1.0
        return [value / norm for value in buckets]

    async def batch_embed(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]

    async def warmup(self) -> None:
        return None

    async def health_check(self) -> bool:
        return True

    def cache_embedding(self, text: str, vector: list[float]) -> None:
        return None

    async def embedding_dimension(self) -> int:
        return self.dimension

    def metadata(self) -> dict:
        return {"provider": "hash", "dimension": self.dimension, "offline": True}


@dataclass
class EmbeddingJob:
    text: str
    future: asyncio.Future
    created_at: float = field(default_factory=time.time)


class EmbeddingEngine:
    def __init__(self, provider: EmbeddingProvider, store: SQLiteMemoryStore, config: EmbeddingConfig):
        self.provider = provider
        self.store = store
        self.config = config
        self.queue: asyncio.Queue[EmbeddingJob] = asyncio.Queue()
        self._workers: list[asyncio.Task] = []
        self._running = False

    async def start(self, workers: int = 1) -> None:
        if self._running:
            return
        self._running = True
        for _ in range(max(1, workers)):
            self._workers.append(asyncio.create_task(self._worker()))

    async def stop(self) -> None:
        self._running = False
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

    async def embed(self, text: str) -> list[float]:
        key = self.cache_key(text)
        cached = self.store.get_embedding_cache(key)
        if cached:
            self.store.increment_metric("embedding_cache_hits")
            return cached
        self.store.increment_metric("embedding_cache_misses")
        vector = await self.provider.embed(text)
        self.cache_embedding(text, vector)
        return vector

    async def enqueue_embed(self, text: str) -> list[float]:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        await self.queue.put(EmbeddingJob(text, future))
        return await future

    async def batch_embed(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]

    async def warmup(self) -> None:
        await self.provider.warmup()

    async def health_check(self) -> bool:
        return await self.provider.health_check()

    def cache_embedding(self, text: str, vector: list[float]) -> None:
        key = self.cache_key(text)
        self.store.store_embedding_cache(key, self.config.model, vector)
        self.provider.cache_embedding(text, vector)

    async def embedding_dimension(self) -> int:
        return await self.provider.embedding_dimension()

    def cache_key(self, text: str) -> str:
        normalized = " ".join(text.lower().split())
        raw = f"{self.config.model}:{normalized}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    async def _worker(self) -> None:
        while self._running:
            job = await self.queue.get()
            if job.future.cancelled():
                continue
            try:
                vector = await self.embed(job.text)
                job.future.set_result(vector)
            except Exception as exc:
                job.future.set_exception(exc)
            finally:
                self.queue.task_done()

