# Retrieval Explanation

Retrieval embeds the query locally, searches the vector store across episodic, semantic, procedural, and preference memories, removes duplicates, and computes:

```text
final_score =
  a * similarity
+ b * recency
+ c * importance
+ d * frequency
+ e * confidence
+ f * contextual_match
```

Weights live in `RetrievalConfig`. Contextual match rewards same session/thread, tags, and entities. Results can be turned into compact prompt context with `RetrievalEngine.compact_context()`.

