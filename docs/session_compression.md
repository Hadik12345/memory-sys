# Session Compression & Context Condensation

The system uses a **Session Compression Engine** (`SessionCompressionEngine`) to maintain a rolling summary and bulleted history of active conversations. This engine operates strictly in the background, triggered by configuration thresholds, to prevent slow LLM-based summarization from blocking the user interaction loop.

---

## Separation of Compression & Consolidation

The system maintains a clean boundary between short-term conversational summarization and long-term knowledge extraction:

```
                  ┌────────────────────────────────────────┐
                  │          Conversation Turns            │
                  └──────────────────┬─────────────────────┘
                                     │
                  ┌──────────────────▼─────────────────────┐
                  │           Job Queue (Priority)         │
                  └──────────┬──────────────────┬──────────┘
                             │ (P1)             │ (P2)
            ┌────────────────▼───────┐ ┌────────▼────────────────┐
            │    session_compress    │ │       consolidate       │
            ├────────────────────────┤ ├─────────────────────────┤
            │ • Rolling summary      │ │ • Scans episodic items  │
            │ • Bulleted history     │ │ • Promotes to semantic  │
            │ • Action/unresolved    │ │ • Performs deduplication│
            │ • Background only      │ │ • Graph/link validation │
            └────────────────────────┘ └─────────────────────────┘
```

* **Session Compression (`session_compress`)**: Operates on a single session's turn log. Synthesizes a compact paragraph and brief bullets. Runs frequently at P1 priority. Does *not* write to long-term memory.
* **Memory Consolidation (`consolidate`)**: Operates across all episodic memories. Promotes repeated behaviors and facts to semantic memory. Runs periodically at P2 priority.

---

## Hysteresis & Trigger Thresholds

To avoid excessive LLM calls, compression only triggers when specific thresholds are exceeded. It uses a **watermark hysteresis** model to ensure stable triggers:

```
  Tokens / Turns
       ▲
       │
  (High) ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── Trigger Point
       │                                             /
       │                                            /  [Compression Runs]
       │                                           /
  (Low)  ── ── ── ── ── ── ── ── ── ── ── ── ── ── ┼ ─ ─ Target Level
       │                                          │
       │                                          │
       └──────────────────────────────────────────┴───────────────► Time
```

* **`token_threshold_high` (1600 tokens)**: Upper ceiling. Triggers compression.
* **`token_threshold_low` (900 tokens)**: Target level post-compression.
* **`turn_threshold_high` (10 turns)**: Triggers compression if turn buffer gets too long.
* **`turn_threshold_low` (4 turns)**: Retained turns buffer target.
* **Importance Spike**: Triggered if any single turn has an `importance_score >= 0.85`.
* **Topic Shift**: Triggered if cosine distance between consecutive turn topic embeddings is `>= 0.45`.
* **Idle Time**: Triggered if the user has been inactive for `idle_seconds` (default 180s).

---

## 5-Tier Fallback Hierarchy

To ensure the system works reliably even in offline or low-compute scenarios, the summarization pipeline operates on a **5-tier progressive fallback model**:

| Tier | Name | Trigger Condition | Logic / Output |
|:---:|:---|:---|:---|
| **0** | **Exact Hash Match** | Turns unchanged since last run | Skips immediately. Returns cached compression record in **< 1ms**. |
| **1** | **Rule-Based Extraction** | Always evaluated first | Fast regex/keyword scanners pull out explicit preferences, entity labels, and action items in **< 2ms**. |
| **2** | **Sentence Ranking** | Confidence calculation | Ranks session sentences using TextRank-style centrality scoring to isolate key statements in **< 5ms**. |
| **3** | **Hybrid Merge** | Confidence metric satisfied | Combines Tier 1 & Tier 2 outputs. Computes a confidence score. If `confidence >= floor` (default 0.55), updates session record without calling the LLM. |
| **4** | **LLM Reasoning** | Confidence below floor | Enqueues a task to the LLM worker pool. Synthesizes a fresh rolling summary and unresolved items paragraph via the LLM. |

---

## Incremental Merge Design

The engine never regenerates the entire session summary from scratch unless the prior summary is contradicted or stale. Instead, it performs an **Incremental Merge**:

1. **Load Prior State**: Load the last `SessionRecord`, including the rolling summary, bullets, unresolved questions, and the `last_compressed_turn` index.
2. **Retrieve New Turns**: Fetch only the new conversation turns starting from `last_compressed_turn + 1`.
3. **Check Hash Change**: Generate `checkpoint_hash = SHA-256(new_turn_ids)`. If it matches the current session `checkpoint_hash`, skip compression.
4. **Local Condensation**: Apply Tier 1 and Tier 2 extraction on the **new turns only**.
5. **Merge**: Blend the newly extracted information directly into the existing paragraph and bullet lists.
6. **LLM Validation (If Needed)**: If confidence falls below the configured floor, request the LLM worker to merge the prior summary with the new text. This ensures minimal token consumption and maximum stability of historical summaries.

---

## Compression Output Schema

A successful compression pass produces a `CompressionOutput` record with the following structure:

```json
{
  "session_id": "session-uuid-1234",
  "summary_paragraph": "The user is configuring a local-first memory subsystem on a Windows environment. They verified 38 passing tests and are currently writing system documentation.",
  "bullets": [
    "User OS: Windows",
    "Active test count: 38 passing",
    "Current task: documentation update"
  ],
  "unresolved": [
    "Is FAISS enabled in production environment?"
  ],
  "actions": [
    "Verify FAISS support in docs/setup.md"
  ],
  "entities": ["Windows", "FAISS"],
  "preferences": ["Prefers local-first vector search when available"],
  "confidence": 0.85,
  "source_turn_range": [0, 8],
  "checkpoint_hash": "a1b2c3d4e5f67890",
  "compression_version": 2,
  "llm_used": false
}
```
