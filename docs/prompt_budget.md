# Prompt Budget Controller

To prevent context window explosion, uncontrolled token usage, and latency degradation, the memory subsystem includes a **Prompt Budget Controller** (`PromptBudgetController`). It enforces strict token boundaries on context injected into the main LLM.

---

## Token Allocation Design

The prompt budget manages a maximum target of **1800 tokens** (excluding system prompts). Tokens are allocated sequentially in **strict priority order**:

```
 ┌────────────────────────────────────────────────────────────────────────┐
 │                        MAX TOTAL BUDGET: 1800 Tokens                   │
 ├───────────┬─────────────┬──────────────────────────┬──────────┬────────┤
 │  Summary  │   Bullets   │    Retrieved Memories    │ Entities │ Open Q │
 │  (150T)   │   (200T)    │          (800T)          │  (150T)  │ (100T) │
 └───────────┴─────────────┴──────────────────────────┴──────────┴────────┘
  ◄─── [1] ───► ◄─── [2] ───► ◄─────────── [3] ──────────► ◄── [4] ──► ◄─ [5] ─►
                             Allocated Priority Order
```

### Allocation Breakdown

| Priority | Section | Token Budget | Purpose / Content |
|:---:|:---|:---|:---|
| **1** | **Summary** | 150 Tokens | Paragraph overview of the session's active context. |
| **2** | **Bullets** | 200 Tokens | Key points and details tracked during the conversation. |
| **3** | **Memories**| 800 Tokens | High-importance semantic & episodic records (vector search results). |
| **4** | **Entities**| 150 Tokens | Active entity profiles recognized in the session. |
| **5** | **Open Qs** | 100 Tokens | Unresolved questions and immediate action items. |
| **-** | **Reserve** | 400 Tokens | Safety headroom reserved for system prompts, history, and raw user input. |

---

## Sequential Truncation Algorithm

When the controller compiles context, it processes sections in priority order. If a section's length exceeds its specific allocation—or if the cumulative total exceeds `max_total_tokens`—the controller applies **sequential truncation**:

1. **Paragraph Truncation (`summary` and `entities`)**:
   Uses word-boundary truncation. The text is sliced at the token budget limit, and then trimmed back to the nearest complete word to avoid broken tokens.
2. **List Truncation (`bullets` and `unresolved`)**:
   Bullets are evaluated individually from head to tail. If adding a bullet would breach the segment's budget, the bullet list is truncated at that point (pruning from the tail).
3. **Memory Truncation (`memories`)**:
   Vector search results are sorted by their `final_score` in descending order. Results are packed sequentially. If a result exceeds the remaining memory budget, it is discarded, ensuring only the most relevant memories are injected.

---

## `PackedContext` Output Schema

The `pack_context()` method runs synchronously on the hot path in **< 5ms** and returns a `PackedContext` object:

```python
@dataclass
class PackedContext:
    text: str                  # The fully formatted context string ready for prompt injection
    sections_used: list[str]   # Sections successfully included (e.g., ["summary", "bullets", "memories"])
    tokens_used: int           # Total estimated token count (based on char // 4)
    tokens_budget: int         # Total allowed budget ceiling (e.g., 1400 tokens)
    truncated: bool            # True if any section was pruned to fit within boundaries

    @property
    def utilization_pct(self) -> float:
        """Returns the context space utilization percentage."""
        return round(100 * self.tokens_used / max(1, self.tokens_budget), 1)
```

---

## Example Packed Prompt Context

```markdown
[Session Summary]
The user is configuring a local-first memory subsystem on a Windows environment. They verified 38 passing tests and are currently writing system documentation.

[Context]
• User OS: Windows
• Active test count: 38 passing
• Current task: documentation update

[Relevant Memory]
[semantic:0.88] Prefers Python for coding examples.
[episodic:0.79] Initialized sqlite schema with migrations/002_session_and_tasks.sql.

[Active Entity]
Windows: OS platform. FAISS: Local vector library.

[Open Questions]
• Is FAISS enabled in production environment?
```
