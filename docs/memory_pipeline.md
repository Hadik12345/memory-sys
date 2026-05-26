# Jarvis Memory Classification & Extraction Pipeline

To support human-like, high-precision context classification for a voice assistant called **Jarvis**, the system integrates a local, multi-stage NLP pipeline. This pipeline preprocesses, extracts, and validates memories before they are written to the database.

By implementing pre-LLM local rules, spaCy token filters, and sentence-transformers embeddings, the pipeline dramatically **reduces LLM/API compute costs** and ensures that **less than 10% of inputs escalate to local LLM models** (`qwen2.5:0.5b`).

---

## High-Level Architecture Flow

Incoming messages pass through a strict, sequential pipeline designed for maximum latency reduction and highest storage precision. Heavy LLM reasoning is bypassed for exact rule matches or high-confidence local predictions, and is only ever triggered as a last-resort fallback.

```
       Incoming User Message
                 │
                 ▼
       ┌──────────────────┐
       │   Normalize      │ (Trimming and whitespace normalization)
       └─────────┬────────┘
                 ▼
       ┌──────────────────┐
       │  Ignore Filter   │ (Fuzzy check for greetings / chatter ➔ DROP early if match)
       └─────────┬────────┘
                 ▼
       ┌──────────────────┐
       │ Entity Extractor │ (spaCy/regex ➔ structured facts & canonical 'identity_key')
       └─────────┬────────┘
                 ▼
       ┌──────────────────┐
       │  Classification  │ (Memory type classification ➔ identity override if entity found)
       └─────────┬────────┘
                 ▼
       ┌──────────────────┐
       │Confidence Engine │ (Calibrated spread based on Rule/Entity/Classifier/Semantic signals)
       └─────────┬────────┘
                 ▼
       ┌──────────────────┐
       │   Quality Gate   │ (Weighted quality evaluation ➔ DROP early if quality < 0.45)
       └─────────┬────────┘
                 ▼
       ┌──────────────────┐
       │ Validation Check │ (Validation check ➔ DROP early if fragment/incomplete ending)
       └─────────┬────────┘
                 ▼
       ┌──────────────────┐
       │  Identity Merge  │ (Merges identity structured data in-place if duplicate exists)
       └─────────┬────────┘
                 ▼
       ┌──────────────────┐
       │  Dedup Engine    │ (Exact Hash ➔ Fuzzy Ratio ➔ MiniLM Embedding Cosine Similarity)
       └─────────┬────────┘
                 ▼
       ┌──────────────────┐
       │   Store Memory   │ (Persists to SQLite & Vector layers, reinforcements in-place)
       └─────────┬────────┘
                 ▼
       ┌──────────────────┐
       │ Background Jobs  │ (Enqueues heavy consolidation, decay, and session compress jobs)
       └──────────────────┘
```

---

## 1. Pydantic / Dataclass Schema (`MemoryCandidate`)

All pipeline operations produce a structured `MemoryCandidate` representation containing normalized metadata:

```python
class MemoryCandidate:
    content: str               # The raw message or extracted structured JSON facts
    memory_type: str           # Allowed: identity, preference, episodic, procedural, working, goal, temporary, ignore
    importance: float          # Clamped importance value (0.0 to 1.0)
    confidence: float          # Cumulative confidence score (0.0 to 1.0)
    entities: list[dict]       # Named entities recognized by spaCy
    keywords: list[str]        # Important search terms extracted from the turn
    should_store: bool         # False if type is 'ignore' or importance is below floor
    source: str                # "local", "regex", or "qwen" (indicates fallback source)
    embedding: list[float]     # 384-dimensional MiniLM embedding vector
    duplicate_of: str | None   # Target Memory ID if a duplicate was merged
```

---

## 2. Pipeline Components

### Component A: Preprocessor & Rule Engine
Before running any heavy models, a deterministic regex and keyword engine classifies common statements:
* **Strong Exact Match (0.95 confidence)**:
  * *"My name is Hardik"* ➔ `identity` (name matched)
  * *"My favorite food is pizza"* ➔ `preference` (favorite preference matched)
  * *"I need to submit the assignment tomorrow"* ➔ `goal` (deadline goal matched)
* **Weak Patterns (0.70 confidence)**:
  * *"for now"* / *"right now"* ➔ `temporary`
  * *"always use"* ➔ `procedural`
* **Ignore Matches**: Chat markers (e.g. *"hello"*, *"thanks"*, *"okay"*) are categorized as `ignore` with **0.95 confidence** and never stored.

### Component B: spaCy Entity Extraction & Structured Facts
The pipeline uses spaCy (`en_core_web_sm`) to extract named entities across target labels (`PERSON`, `ORG`, `DATE`, `GPE`, `CARDINAL`, `EVENT`, `PRODUCT`).
* **Structured Fact Conversion**: If structural facts exist, the raw sentence is discarded in favor of normalized JSON representation:
  * *Input*: `"My name is Hardik Singh and I mentor Hack Club"`
  * *Output (Content)*: `{"name": "Hardik Singh", "organization": "Hack Club"}`
* **Regex Fallbacks**: If spaCy is not installed or unavailable on the local OS, the pipeline seamlessly falls back to pre-compiled patterns to guarantee service continuity.

### Component C: Importance Engine
Scores how critical a memory is to determine if it belongs in long-term storage.
$$\text{Importance} = \text{Type Weight} + 0.10 \text{ (Recency)} + \text{Entity Bonus} + \text{Persistence Markers} + \text{Frequency Adjustments}$$
* **Weights by Type**: `identity` (0.35), `preference` (0.25), `goal` (0.20), `procedural` (0.20), `episodic` (0.16).
* **Adjustments (+0.10)**: Triggers when the statement contains reinforcement markers: *"always"*, *"never"*, *"important"*, *"remember"*.
* **Cap**: Output is clamped to the range $[0.0, 1.0]$.

### Component D: Semantic Deduplication (`DedupEngine`)
To prevent the same memory from being written repeatedly, the system employs a **3-stage progressive deduplication flow**:
1. **Exact Hash Check**: Computes SHA-256 of normalized text. Identifies exact duplicates in **< 1ms**.
2. **Fuzzy String Check**: Evaluates text similarity using `RapidFuzz` (falling back to stdlib `SequenceMatcher`). If similarity exceeds **96%**, matches duplicate.
3. **Embedding Similarity**: Generates vectors using **MiniLM-L6-v2** and measures cosine similarity. If similarity is **> 0.95**, groups as duplicate.
* **Merge Rules**: If a duplicate is detected, the pipeline **increments the existing record's `access_count`**, bumps its version, updates `last_accessed`, and merges fresh metadata instead of inserting a duplicate entry.

### Component E: Confidence Engine
Combines multiple heuristic signals using a weighted formula:
$$\text{Confidence} = 0.4 \times \text{Rule Conf} + 0.2 \times \text{Entity Conf} + 0.2 \times \text{Classifier Conf} + 0.2 \times \text{Semantic Consistency}$$
* If **Confidence > 0.75**: The pipeline accepts the local classification immediately.
* If **Confidence <= 0.75**: The pipeline escalates the turn to the Qwen fallback engine.

---

## 3. Last-Resort Fallback (`qwen2.5:0.5b`)

When local confidence falls below the 0.75 threshold, the pipeline communicates with a local Ollama instance running the **`qwen2.5:0.5b`** model to resolve ambiguous cases.

### Integration Details
* **Single Message Only**: Bypasses chat history and does not use streams to keep latency low.
* **Low Temperature**: Set to `0.1` to force deterministic JSON output.
* **Prompt Contract**:
  ```
  You are a memory classifier. Return ONLY valid JSON.
  Classify: 1 type, 2 importance, 3 entities, 4 should_store
  Message: "{input}"
  ```
* **Failure Tolerance**: If Qwen fails or output is malformed, it retries once. If it still fails, the candidate defaults to type `"temporary"`.

---

## 4. Pipeline Performance & Metrics

Performance metrics are captured dynamically inside `PipelineMetrics` and are returned under the `memory_pipeline` diagnostics block:

* **`messages_processed`**: Total number of user turns sent to the pipeline.
* **`rule_hits`**: Number of matches caught early by rule expressions.
* **`qwen_calls`**: Number of turns escalated to Ollama.
* **`qwen_percentage`**: Current Ollama escalation rate (Target: **< 10%**).
* **`average_latency_ms`**: Average execution time of the entire classification flow.
* **`duplicates_prevented`**: Count of duplicate inserts blocked.
* **`memory_type_distribution`**: Counts of memories written per category.

---

## 5. Memory System Quality & Canonical Upgrades

To evolve the memory pipeline from "store everything" to a structured, high-precision long-term storage engine, the system includes:

### A. Canonical Identity Consolidation (`identity_merge.py`)
* Standardizes varying user name/location descriptions into a single SQLite row via the `identity_key` (`person.name`, `person.location`, etc.).
* Uses a robust string-length-based merge selector (`merge_identity`) where longer, more informative values automatically override shorter ones, updating `structured_data` in-place.

### B. Fuzzy Ignore Filter (`ignore_engine.py`)
* Fuzzy matches common greetings and chitchat words against a pre-compiled dataset with a similarity threshold of `90.0%`.
* Returns type `ignore` early to bypass downstream database and classification latency.

### C. Preference key Normalization & Reinforcement (`preference_normalizer.py`)
* Maps raw user preference inputs into unified keys (e.g. `taking photos` ➔ `interest.photography`).
* If the preference key is already present in SQLite under the user's profile, it increments the duplicate's reinforcement count (`metadata["reinforcement"] += 1`) in-place rather than inserting a duplicate record.

### D. Summary Guard (`summary_guard.py`)
* Prevents rolling session summaries from being written repeatedly by checking candidates against a SHA-256 hash and a `0.92` semantic similarity threshold, blocking identical or near-identical episodic summaries.

### E. Memory Fragment Rejection (`validation.py`)
* Automatically rejects incomplete fragments and non-sentence fragments, while exempting personal pronouns from all-capitalized rejections.

### F. Stalling-Resistant Background Queue (`background.py`)
* Worker processes claim specific job records atomically (`claim_specific(job_id)`), resolving race conditions and preventing tasks from getting stuck in `'running'` state. Workers report distinct `START`, `DONE`, and `FAILED` log traces.
