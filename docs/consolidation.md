# Consolidation Explanation

The consolidation worker periodically:

- Merges exact duplicate normalized memories.
- Promotes repeated tagged patterns into semantic memories.
- Compresses older episodic clusters into summary episodes.
- Preserves provenance from source memories.

This approximates episodic-to-semantic consolidation while keeping the implementation deterministic and restartable.

