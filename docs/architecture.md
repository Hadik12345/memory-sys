# Architecture Overview

This project implements a local-first bio-inspired memory subsystem for AI applications. It is intentionally not a chat-history table and not a thin vector RAG wrapper. The core is a layered memory engine with explicit write, retrieval, consolidation, decay, entity, cache, and plugin boundaries.

## Flow

Incoming events pass through normalization, entity/tag detection, importance and confidence scoring, memory-type classification, embedding, routing, storage, and optional background consolidation.

```mermaid
flowchart TD
  A["Incoming events"] --> B["Normalization"]
  B --> C["Classification"]
  C --> D["Importance + confidence"]
  D --> E["EmbeddingEngine"]
  E --> F["Memory router"]
  F --> G["Working memory"]
  F --> H["Episodic memory"]
  F --> I["Semantic memory"]
  F --> J["Procedural memory"]
  F --> K["Preference memory"]
  F --> L["Shared memory"]
  F --> M["Semantic cache"]
  H --> N["Retrieval engine"]
  I --> N
  J --> N
  K --> N
  N --> O["Consolidation engine"]
  O --> P["Decay engine"]
  P --> Q["SQLite + vector storage"]
```

## Local-First Behavior

Embeddings run through `EmbeddingProvider`; production defaults to Ollama at `http://localhost:11434`, while tests and degraded offline mode use a deterministic hash provider. Memory logic never calls Ollama directly. LLMs are optional and routed through `TaskRouter`; if cloud providers are absent, offline summarization and extraction continue.

## Memory Layers

- Working memory: fast TTL state, no vectors.
- Episodic memory: events, conversations, tool use, outcomes.
- Semantic memory: durable facts with provenance and versioning.
- Procedural memory: workflows, behaviors, tool sequences.
- Preference memory: confirmed and inferred user preferences.
- Shared memory: blackboard state for workers and integrations.
- Semantic cache: embedding-backed cache in front of reasoning calls.

## Storage

SQLite stores metadata, schemas, metrics, embedding cache, and cache records. Vector storage uses a swappable interface. FAISS is supported when installed and explicitly enabled; otherwise a NumPy cosine store keeps the system dependency-light and offline.

