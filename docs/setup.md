# Setup Guide

## Install

```powershell
python -m venv venv
.\venv\Scripts\pip install -e .[dev]
```

Optional FAISS:

```powershell
.\venv\Scripts\pip install -e .[faiss]
```

## Ollama Embeddings

Install Ollama and pull an embedding model:

```powershell
ollama pull nomic-embed-text
```

The default endpoint is `http://localhost:11434`. The embedding backend is swappable through `EmbeddingProvider`.

## Cloud LLMs

Cloud LLM providers are optional. Set any of:

- `GEMINI_API_KEY`
- `GROQ_API_KEY`
- `OPENROUTER_API_KEY`
- `DEEPSEEK_API_KEY`
- `TOGETHER_API_KEY`

If none are set, the system keeps working with offline extract/summarize fallbacks.

