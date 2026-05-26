# Strict Hot-Path Routing & Latency Budgets

To deliver real-time responsiveness during conversational AI interaction, the memory subsystem implements a **strict 5-step synchronous hot path**. All operations that are not strictly necessary for assembling immediate LLM prompt context are decoupled and executed asynchronously in the background.

---

## The 5-Step Hot Path

The hot path is implemented in `MemoryRouter.process_message()` and adheres strictly to a maximum execution budget of **80ms**. Under normal operating conditions (without network calls/GPU-based embeddings), it executes in under **10ms**.

```
  ┌────────────────────────────────────────────────────────────┐
  │                   Incoming User Message                    │
  └──────────────────────────────┬─────────────────────────────┘
                                 │
  ┌──────────────────────────────▼─────────────────────────────┐
  │ STEP 1: Exact Cache Lookup                                  │
  │ - Key: SHA256(normalized_text)                             │
  │ - Latency Target: < 5ms (In-memory dict / Fast SQLite index)│
  └──────────────────────────────┬─────────────────────────────┘
                                 │ [Cache Miss]
  ┌──────────────────────────────▼─────────────────────────────┐
  │ STEP 2: Working Memory Retrieval                           │
  │ - Retrieve active session summary, turn history, bullets    │
  │ - Latency Target: < 10ms (In-memory deque & fast state)    │
  └──────────────────────────────┬─────────────────────────────┘
                                 │
  ┌──────────────────────────────▼─────────────────────────────┐
  │ STEP 3: Local Text Embedding                               │
  │ - Generate text embedding vector (Ollama / local hash)     │
  │ - Latency Target: < 30ms                                   │
  └──────────────────────────────┬─────────────────────────────┘
                                 │
  ┌──────────────────────────────▼─────────────────────────────┐
  │ STEP 4: Vector Search                                      │
  │ - Cosine similarity search on Episodic + Semantic memories │
  │ - Latency Target: < 40ms                                   │
  └──────────────────────────────┬─────────────────────────────┘
                                 │
  ┌──────────────────────────────▼─────────────────────────────┐
  │ STEP 5: Prompt Budget Context Packing                      │
  │ - Pack & truncate components to fit absolute token budget   │
  │ - Latency Target: < 5ms (Pure memory & CPU computation)    │
  └──────────────────────────────┬─────────────────────────────┘
                                 │
  ┌──────────────────────────────▼─────────────────────────────┐
  │             Return Packed Context to Main LLM              │
  └────────────────────────────────────────────────────────────┘
```

---

## Detailed Step Walkthrough

### Step 1: Exact Cache Lookup
The memory router first normalizes the input query and computes a SHA-256 hash. It checks the semantic cache table for an exact response match.
* **If a match is found:** The cached response is returned immediately. Hot path completes in **< 5ms**.
* **If no match is found:** Processing proceeds to Step 2.

### Step 2: Working Memory Retrieval
The router retrieves the active session's parameters and rolling state from working memory (`plugins.memory.working_memory.WorkingMemory`). This is a zero-I/O step that pulls the in-memory rolling summary, bullet context, and the last $N$ turns (default 6).
* **Latency Target:** **< 10ms**.

### Step 3: Local Text Embedding
To search long-term memory, the text must be embedded. The `EmbeddingEngine` delegates this to the configured provider:
* **Online Mode:** Ollama (`nomic-embed-text` at `http://localhost:11434`).
* **Degraded/Offline Mode:** Fast, local, deterministic SHA-256-based string hashing.
* **Latency Target:** **< 30ms**.

### Step 4: Vector Search
Using the generated vector, a fast cosine-similarity search is executed against the local vector database (FAISS or NumPy-based store). This retrieves relevant episodic, semantic, preference, and procedural memories matching the user query.
* **Latency Target:** **< 40ms**.

### Step 5: Prompt Budget Context Packing
Finally, the `PromptBudgetController` receives all retrieved artifacts (session summary, bullets, top vector search results, unresolved questions, entity profiles). It enforces hard token budgets for each section, cuts off excess text, and merges the segments into a single cohesive markdown block (`PackedContext`) ready to inject into the main prompt.
* **Latency Target:** **< 5ms**.

---

## Strict Isolation (Excluded Operations)

To prevent latency creep, several operations are **categorically banned** from executing on the synchronous hot path. If triggered, they are packaged as jobs and pushed to the background `JobQueue` to run asynchronously in a worker pool.

| Excluded Operation | Banned Why? | Asynchronous Alternative |
|:---|:---|:---|
| **Session Compression** | LLM-dependent; variable latency up to 5s. | Background `session_compress` job. |
| **Memory Consolidation** | Scanning old turns and episodic facts takes > 100ms. | Background `consolidate` job. |
| **Contradiction/Reflection** | Requires reasoning steps and multi-item comparisons. | Background `reflect` job. |
| **Embedding Vector Backfilling**| DB updates require blocking I/O and embedding calls. | Background `embed_update` job. |
| **Decay and Archival** | Database cleanup and priority decay take > 50ms. | Background `decay` job. |
| **Persistent Write Logging** | SQLite database writes during live paths can block. | Logged via async WAL (Write-Ahead Logging) background thread. |

---

## Latency Assertions & Verification

Latency is actively monitored and verified by our automated test suite (`tests/test_hot_path.py`). The following assertions are enforced under benchmark mode (with hash embedding fallback):

1. **Exact Cache Hit:** `latency_ms < 5.0`
2. **Working Memory Retrieval:** `latency_ms < 10.0`
3. **Full 5-Step Hot Path:** `latency_ms < 80.0`
4. **Memory Write Enqueueing:** `latency_ms < 5.0`
