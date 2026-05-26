# Setup & Local Operations Guide

This guide details installation, embedding engines configuration, cloud APIs, and manual testing using the primary test harness.

---

## 1. Quick Installation

Set up a local virtual environment and install the package with core development dependencies:

```powershell
# Create environment
python -m venv venv

# Activate on Windows
.\venv\Scripts\Activate.ps1

# Install in editable mode with development dependencies
pip install -e .[dev]
```

### Optional High-Performance Vector Search
If you expect to scale to thousands of memories, install the FAISS vector database extension:

```powershell
pip install -e .[faiss]
```

---

## 2. Setting Up Embeddings (Local-First)

The system default configuration runs completely locally.

### Local Ollama Embeddings (Recommended)
Download and run Ollama, then fetch the default high-performance text embedding model:

```powershell
ollama pull nomic-embed-text
```

The system will connect automatically to Ollama at `http://localhost:11434`.

### Hashing Fallback (Offline Mode)
If Ollama is not installed or the service is down, the system automatically falls back to local SHA-256 string-hash embeddings. This ensures no operations block or throw exceptions, and the test suite remains 100% functional.

---

## 3. Configuration File (`memory_config.yaml`)

You can customize the prompt budgets, compression boundaries, and agent properties by creating a `memory_config.yaml` file in the project root. Refer to `memory_config.yaml` for default keys and limits.

---

## 4. Manual Interactive Testing with Groq API

A production-ready, interactive command-line test harness is provided in `examples/groq_manual_test.py`. It uses a real Groq API client to chat while showcasing the strict 5-step hot path, session compression metrics, and agent delegation.

### Setting Up Groq
Obtain a Groq API Key and set it in your environment:

```powershell
# Set API Key in Powershell
$env:GROQ_API_KEY="gsk_your_key_here"

# Optional customizations
$env:GROQ_MAX_TOKENS="1024"
$env:GROQ_TEMPERATURE="0.2"
```

### Running the Test Script

Run the interactive chat command:
```powershell
python examples/groq_manual_test.py
```

### Script CLI Flag Options

| Flag | Default | Description |
|:---|:---:|:---|
| `--model` | `mixtral-8x7b-32768` | Specify the Groq model (e.g. `llama3-70b-8192`, `gemma2-9b-it`). |
| `--compress-at` | `5` | Trigger compression after this number of turns (for easy manual testing). |
| `--no-llm` | `False` | Run in mock offline mode (useful when no API key is available). |
| `--hash-embeddings`| `False` | Bypass Ollama and force instant SHA-256 local mock embeddings. |
| `--db-path` | `data/memory_sys.db` | Custom SQLite database file location. |

---

## 5. Interactive Chat Commands

While inside the `groq_manual_test.py` chat shell, you can type special commands to interact directly with the memory layers:

* `/stats`: Display live memory database totals, cache performance, and worker job depths.
* `/recent`: Print the last 10 turns captured in the active session database.
* `/hot`: View the detailed execution latency and context output of the last hot-path step.
* `/session`: Display the current active `SessionRecord` including rolling summary and bullets.
* `/compress`: Manually force an immediate incremental background session compression pass.
* `/consolidate`: Force the consolidation worker to promote episodic facts into semantic layers.
* `/decay`: Run the decay engine to adjust priority values of old memories.
* `/delegate <task> <input>`: Manually route an arbitrary task (e.g., `reflection`) to agent workers.
* `/clear`: Flush the terminal output.
* `/quit`: Gracefully end the session (triggers final compression) and exit.

---

## 6. Benchmarking Mode

To test latency, budget bounds, and memory recall stability without typing manually, you can run the built-in benchmark sweep:

```powershell
python examples/groq_manual_test.py --benchmark
```

This runs a pre-defined sequence of 7 prompt turns covering programming preferences, database schemas, and workflows, reporting exact per-step latencies and token allocations before summarizing performance.
