# On-Device Bio-Inspired Memory System

Production-oriented local memory subsystem for AI applications. It provides working, episodic, semantic, procedural, preference, shared, and semantic-cache memory layers backed by SQLite plus swappable vector storage.

Core memory behavior works offline. Embeddings are routed through an `EmbeddingProvider` abstraction with Ollama as the production local provider and a deterministic local fallback for tests/degraded operation. Optional cloud LLM providers only enhance reasoning tasks such as summarization, extraction, contradiction analysis, and consolidation.

See:

- `docs/architecture.md`
- `docs/api.md`
- `docs/setup.md`
- `docs/retrieval.md`
- `docs/consolidation.md`
- `docs/decay.md`
- `docs/plugin_guide.md`
- `docs/storage.md`

Run tests:

```powershell
python -m pytest -q
```

Run the Groq-backed chatbot test:

```powershell
Copy-Item .env.example .env
# edit .env and set GROQ_API_KEY and GROQ_MODEL
python examples\memory_chatbot.py --hash-embeddings
```

For local Ollama embeddings instead of hash embeddings:

```powershell
ollama pull nomic-embed-text
$env:GROQ_API_KEY="your_groq_key"
python examples\memory_chatbot.py
```

Offline memory-only benchmark:

```powershell
python examples\memory_chatbot.py --benchmark --hash-embeddings --no-llm
```
