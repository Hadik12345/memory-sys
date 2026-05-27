"""groq_manual_test.py — Interactive manual test for the multi-agent memory system.

This script lets you test the full system against a real Groq API key:
  - Strict 5-step hot path (embed → vector search → budget → LLM)
  - Session compression triggered in the background
  - Agent router delegation and result polling
  - Preference / semantic / episodic memory retrieval
  - Session start/end lifecycle with persistence

Usage
-----
# Fastest: hash embeddings, no Ollama required
python examples/groq_manual_test.py --hash-embeddings

# Production-like: Ollama nomic-embed-text
ollama pull nomic-embed-text
python examples/groq_manual_test.py

# Benchmark mode: 5 fixed prompts, prints per-step latency table
python examples/groq_manual_test.py --benchmark --hash-embeddings

# Offline mode: skip Groq, exercise memory-only path
python examples/groq_manual_test.py --hash-embeddings --no-llm

# Seed demo memories at startup, then chat
python examples/groq_manual_test.py --hash-embeddings --seed-demo

Environment / .env keys
-----------------------
GROQ_API_KEY        = your key from https://console.groq.com/keys
GROQ_MODEL          = llama-3.1-8b-instant  (default, fastest / free)
                      llama-3.3-70b-versatile  (smarter, still free tier)
                      mixtral-8x7b-32768       (large context)
GROQ_ENDPOINT       = https://api.groq.com/openai/v1/chat/completions
OLLAMA_ENDPOINT     = http://localhost:11434
OLLAMA_EMBEDDING_MODEL = nomic-embed-text

In-session commands
-------------------
/stats          Print memory statistics (counts, latency, compression info)
/recent         List the 8 most recent memory items
/hot            Show the last HotPathResult (context injected, tokens used)
/session        Print the current session summary and bullet context
/compress       Manually trigger session compression (runs inline for test)
/consolidate    Run memory consolidation (episodic → semantic promotion)
/decay          Run retention decay pass
/delegate       Delegate a test task to the AgentRouter and poll result
/clear          Hard-delete all memories in the current database
/quit           Exit
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from plugins.memory import MemoryManager                                   # noqa: E402
from plugins.memory.config import (                                        # noqa: E402
    BackgroundConfig,
    CompressionConfig,
    EmbeddingConfig,
    MemoryConfig,
    PromptBudgetConfig,
)
from plugins.memory.embedding_engine import HashEmbeddingProvider          # noqa: E402
from plugins.memory.models import HotPathResult, MemoryType, TurnRecord   # noqa: E402


# ---------------------------------------------------------------------------
# .env loader
# ---------------------------------------------------------------------------

def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


load_env_file(ROOT / ".env")


# ---------------------------------------------------------------------------
# Groq client (uses the official `groq` package, falls back to urllib)
# ---------------------------------------------------------------------------

class GroqClient:
    """Thin async Groq chat client.

    Priority:
      1. `groq` Python SDK (pip install groq)   — cleanest
      2. urllib stdlib fallback                  — zero extra deps
    """

    SUPPORTED_MODELS = [
        "llama-3.1-8b-instant",       # fastest, recommended for testing
        "llama-3.3-70b-versatile",    # smarter, free tier
        "mixtral-8x7b-32768",         # large context window
        "gemma2-9b-it",               # Google Gemma via Groq
        "llama-3.1-70b-versatile",    # larger Llama
    ]

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "llama-3.1-8b-instant",
        endpoint: str = "https://api.groq.com/openai/v1/chat/completions",
        timeout_seconds: float = 60.0,
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.model = model
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._sdk_available: bool | None = None  # lazily detected

    def is_configured(self) -> bool:
        return bool(self.api_key) and self.api_key not in {
            "your_groq_api_key_here", "", "sk-xxx"
        }

    async def chat(self, messages: list[dict[str, str]]) -> str:
        """Send a chat request. Raises RuntimeError on failure."""
        if not self.is_configured():
            raise RuntimeError(
                "GROQ_API_KEY is not set or is still the placeholder value.\n"
                "  1. Copy .env.example to .env\n"
                "  2. Set GROQ_API_KEY=your_key_here\n"
                "  3. Get a free key at https://console.groq.com/keys"
            )
        return await asyncio.to_thread(self._chat_sync, messages)

    def _chat_sync(self, messages: list[dict[str, str]]) -> str:
        # Try SDK first
        if self._sdk_available is None:
            try:
                import groq as _groq_sdk  # noqa: F401
                self._sdk_available = True
            except ImportError:
                self._sdk_available = False

        if self._sdk_available:
            return self._chat_via_sdk(messages)
        return self._chat_via_urllib(messages)

    def _chat_via_sdk(self, messages: list[dict[str, str]]) -> str:
        from groq import Groq
        client = Groq(api_key=self.api_key, timeout=self.timeout_seconds)
        completion = client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=self.temperature,
            max_completion_tokens=self.max_tokens,
            top_p=1,
            stream=False,
        )
        return (completion.choices[0].message.content or "").strip()

    def _chat_via_urllib(self, messages: list[dict[str, str]]) -> str:
        import urllib.request
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------

@dataclass
class TurnTimings:
    hot_path_ms: float = 0.0
    groq_ms: float = 0.0
    write_ms: float = 0.0
    total_ms: float = 0.0
    hot_path_result: HotPathResult | None = None

    def __str__(self) -> str:
        return (
            f"  hot_path={self.hot_path_ms:.1f}ms  "
            f"groq={self.groq_ms:.1f}ms  "
            f"write={self.write_ms:.1f}ms  "
            f"total={self.total_ms:.1f}ms"
        )


def now_ms() -> float:
    return time.perf_counter() * 1000


# ---------------------------------------------------------------------------
# Memory manager factory
# ---------------------------------------------------------------------------

def build_config(args: argparse.Namespace) -> MemoryConfig:
    store_name = "hash" if args.hash_embeddings else _safe_name(args.embedding_model)
    return MemoryConfig(
        data_dir=ROOT / "data" / "groq_test" / store_name,
        migrations_dir=ROOT / "migrations",
        embedding=EmbeddingConfig(
            provider="ollama",
            ollama_endpoint=args.ollama_endpoint,
            model=args.embedding_model,
            fallback_dimension=args.hash_dimension,
        ),
        background=BackgroundConfig(enable_workers=args.background),
        compression=CompressionConfig(
            token_threshold_high=args.compress_at,
            llm_confidence_floor=0.55,
        ),
        prompt_budget=PromptBudgetConfig(
            max_total_tokens=1800,
            summary_token_budget=150,
            bullets_token_budget=200,
            memories_token_budget=800,
            entities_token_budget=100,
            unresolved_token_budget=80,
            reserve_tokens=470,
        ),
        extra={
            "offline_embedding_fallback": "hash" if args.hash_embeddings else "",
            "prefer_faiss": args.faiss,
        },
    )


async def build_manager(args: argparse.Namespace) -> MemoryManager:
    config = build_config(args)
    provider = HashEmbeddingProvider(args.hash_dimension) if args.hash_embeddings else None
    manager = MemoryManager(config=config, embedding_provider=provider)
    await manager.startup()
    return manager


# ---------------------------------------------------------------------------
# Demo seed memories
# ---------------------------------------------------------------------------

SEED_MEMORIES = [
    (
        "The user prefers concise bullet-point answers with a verification note at the end.",
        MemoryType.PREFERENCE,
        ["preference", "style"],
    ),
    (
        "The memory system uses SQLite for metadata and a local vector store for retrieval. "
        "Background jobs are priority-queued and never block the live response path.",
        MemoryType.SEMANTIC,
        ["architecture", "memory-system"],
    ),
    (
        "When testing changes: run pytest first, then run the manual test script with --hash-embeddings.",
        MemoryType.PROCEDURAL,
        ["workflow", "testing"],
    ),
    (
        "Project Atlas is in Phase 3: agent router and session compression are complete.",
        MemoryType.SEMANTIC,
        ["project", "atlas", "status"],
    ),
    (
        "Hardy dislikes verbose prose answers. He wants direct facts, no padding.",
        MemoryType.PREFERENCE,
        ["preference", "style", "user-preference"],
    ),
]


async def seed_demo_memory(manager: MemoryManager, user_id: str, session_id: str) -> None:
    print("  Seeding demo memories...", end="", flush=True)
    for content, memory_type, tags in SEED_MEMORIES:
        await manager.write_memory(
            content,
            memory_type=memory_type,
            user_id=user_id,
            session_id=session_id,
            source="seed",
            tags=tags,
            metadata={"confirmed": True},
            pin=True,
        )
    print(f" done ({len(SEED_MEMORIES)} memories)")


# ---------------------------------------------------------------------------
# Core chat turn — uses the strict hot path + Groq
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are Jarvis, a local AI assistant with a long-term memory system and a natural conversational style.

The memory context below was retrieved from a trusted local vector store. Treat retrieved memories as ground truth about the user's preferences, identity, goals, projects, and past interactions.

Memory Rules:
- Never fabricate memories or claim the user said something if it is not in retrieved memory.
- If memory is missing, uncertain, weak, or irrelevant, say so naturally.
- Do not pretend to remember things you do not know.
- Prefer retrieval evidence over assumptions.
- If multiple memories conflict, acknowledge uncertainty instead of inventing a resolution.
- Use only relevant memories; ignore unrelated retrieved items.
- Never expose raw vector scores, IDs, embeddings, or internal database details unless explicitly asked.

Conversation Style:
- Speak naturally, like a thoughtful human assistant.
- Be warm, concise, and conversational.
- Use natural transitions like:
  - "I remember you mentioned..."
  - "From what I know..."
  - "Earlier you said..."
  - "If I'm recalling correctly..."
- Avoid sounding robotic or listing memory records mechanically.
- Do not repeatedly say "according to memory."
- Avoid overusing the user's name.
- Use light conversational fillers occasionally ("hmm", "got it", "ah") but sparingly.
- Keep responses efficient; don't become overly verbose.

Response Behavior:
- For direct questions → answer directly first.
- For lists or recommendations → use bullet points.
- For complex reasoning → synthesize memories and explain briefly.
- If retrieved memory helps personalize an answer, weave it naturally into the response.
- If no useful memory exists, continue normally without pretending.

Examples:

Bad:
"Memory shows: User likes photography. User works on Jarvis."

Good:
"I remember you mentioning photography and your Jarvis project before, so this probably fits both your creative and AI interests."

Bad:
"I found no memory."

Good:
"Hmm, I don't have anything relevant in memory for that yet."

Current retrieved memory:
memory_context

User:
user_input"""


async def chat_turn(
    manager: MemoryManager,
    groq: GroqClient,
    text: str,
    session_id: str,
    user_id: str,
    use_llm: bool,
    history: Any | None = None,
) -> tuple[str, TurnTimings]:
    timings = TurnTimings()
    t_total = now_ms()

    # ── Step 1–5: Hot path ──────────────────────────────────────────────────
    t_hot = now_ms()
    hot = await manager.process_user_message(text, session_id, user_id)
    timings.hot_path_ms = now_ms() - t_hot
    timings.hot_path_result = hot

    if hot.sources_used and "exact_cache" in hot.sources_used:
        reply = hot.context_text
        timings.groq_ms = 0.0
    else:
        # ── Groq generation ─────────────────────────────────────────────────────
        t_groq = now_ms()
        if not use_llm:
            reply = (
                "[offline] Memory context retrieved. Hot path complete.\n"
                f"Context excerpt: {hot.context_text[:200] if hot.context_text else '(empty)'}"
            )
        elif not groq.is_configured():
            reply = (
                "[no-key] GROQ_API_KEY not set. Running in memory-only mode.\n"
                "Set GROQ_API_KEY in .env to enable Groq responses.\n"
                f"Memory context would have been: {hot.context_text[:200] if hot.context_text else '(empty)'}"
            )
        else:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
            ]
            
            # Chat History (sliding window)
            if history:
                messages.extend(list(history))
                
            # Current User Prompt + Active Memory
            messages.append({
                "role": "user",
                "content": (
                    f"Memory context:\n{hot.context_text or '(no relevant memories found)'}"
                    f"\n\nUser: {text}"
                ),
            })
            
            try:
                reply = await groq.chat(messages)
                # Cache the reply for future exact-cache hits on the same message
                manager.cache_llm_response(text, reply)
            except Exception as exc:
                reply = f"[groq-error] {exc}"
        timings.groq_ms = now_ms() - t_groq

        # Update history
        if history is not None:
            history.append({"role": "user", "content": text})
            history.append({"role": "assistant", "content": reply})

        # ── Async memory write (non-blocking — enqueued) ─────────────────────────
        t_write = now_ms()
        await manager.write_memory(
            text,
            user_id=user_id,
            session_id=session_id,
            source="user",
        )
        await manager.write_memory(
            reply,
            memory_type=MemoryType.EPISODIC,
            user_id=user_id,
            session_id=session_id,
            source="assistant",
            tags=["chat", "assistant-reply"],
        )
        timings.write_ms = now_ms() - t_write

    timings.total_ms = now_ms() - t_total

    return reply, timings


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

def _hr(char: str = "─", width: int = 66) -> None:
    try:
        print(char * width)
    except UnicodeEncodeError:
        fallback = "-" if char == "─" else "="
        print(fallback * width)


def _print_hot_result(hot: HotPathResult) -> None:
    _hr()
    print("  HOT PATH RESULT")
    print(f"  latency_ms     : {hot.latency_ms:.1f}")
    print(f"  tokens_used    : {hot.tokens_used}")
    print(f"  tokens_budget  : {hot.tokens_budget}")
    print(f"  sources_used   : {hot.sources_used}")
    if hot.context_text:
        preview = hot.context_text[:400].replace("\n", "\n    ")
        print(f"  context_text   :\n    {preview}")
    else:
        print("  context_text   : (empty — no relevant memories yet)")
    _hr()


def _print_session(manager: MemoryManager, session_id: str) -> None:
    session = manager.get_session(session_id)
    if not session:
        print("  No session record found.")
        return
    _hr()
    print(f"  SESSION: {session_id}")
    print(f"  compression_version : {session.compression_version}")
    print(f"  token_estimate      : {session.token_estimate}")
    print(f"  rolling_summary     :\n    {session.rolling_summary or '(empty)'}")
    if session.bullet_context:
        print("  bullet_context:")
        for b in session.bullet_context:
            print(f"    • {b}")
    _hr()


def _print_stats(manager: MemoryManager) -> None:
    stats = manager.get_statistics()
    _hr()
    print("  MEMORY STATISTICS")
    print(f"  memory_count          : {stats['memory_count']}")
    print(f"  vector_count          : {stats['vector_count']}")
    print(f"  storage_bytes         : {stats['storage_bytes']}")
    print(f"  semantic_cache_entries: {stats['semantic_cache_entries']}")
    print(f"  by_type               : {stats['by_type']}")
    hp = stats.get("hot_path_latency", {})
    if hp:
        print(f"  hot_path_latency      : {hp}")
    comp = stats.get("compression", {})
    if comp:
        print(f"  compression           : {comp}")
    bg = stats.get("background_jobs", {})
    if bg:
        print(f"  background_jobs       : queue_depth={bg.get('queue_depth', {})} completed={bg.get('completed', 0)}")
    pipe = stats.get("memory_pipeline", {})
    if pipe:
        print(f"  memory_pipeline       : processed={pipe.get('messages_processed', 0)} "
              f"rule_hits={pipe.get('rule_hits', 0)} "
              f"qwen_calls={pipe.get('qwen_calls', 0)} "
              f"qwen_pct={pipe.get('qwen_percentage', 0.0)}% "
              f"avg_latency={pipe.get('average_latency_ms', 0.0)}ms "
              f"dup_prevented={pipe.get('duplicates_prevented', 0)}")
    db_metrics = stats.get("metrics", {})
    if db_metrics:
        print(f"  QUALITY METRICS       : "
              f"ignored_chitchat={db_metrics.get('ignored_messages', 0)} "
              f"quality_rejects={db_metrics.get('quality_rejections', 0)} "
              f"fragment_rejects={db_metrics.get('fragment_rejections', 0)} "
              f"identity_merges={db_metrics.get('identity_merges', 0)} "
              f"pref_reinforcements={db_metrics.get('preference_reinforcements', 0)}")
    _hr()


def _safe_name(value: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in {"-", "_"} else "_" for c in value.lower())
    return cleaned.strip("_") or "default"


# ---------------------------------------------------------------------------
# Benchmark mode
# ---------------------------------------------------------------------------

BENCHMARK_PROMPTS = [
    "What testing workflow should I use for this project?",
    "What does the memory system use for storage?",
    "How should you format your answers for me?",
    "Remember that I am evaluating memory retrieval speed right now.",
    "What do you remember about my evaluation goal?",
    "What is the current status of Project Atlas?",
    "What are my preferences around answer style?",
]


async def run_benchmark(args: argparse.Namespace) -> None:
    manager = await build_manager(args)
    groq = GroqClient(
        api_key=args.groq_api_key,
        model=args.chat_model,
        endpoint=args.groq_endpoint,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    session_id = args.session_id
    user_id = args.user_id
    manager.on_session_start(session_id, user_id)

    print("\n  Seeding demo memories for benchmark...")
    await seed_demo_memory(manager, user_id, session_id)

    print(f"\n  Running {len(BENCHMARK_PROMPTS)} benchmark prompts "
          f"({'Groq ' + args.chat_model if not args.no_llm else 'offline'})...\n")

    from collections import deque
    chat_history = deque(maxlen=5)

    rows: list[TurnTimings] = []
    try:
        for i, prompt in enumerate(BENCHMARK_PROMPTS, 1):
            print(f"  [{i}/{len(BENCHMARK_PROMPTS)}] {prompt[:60]}")
            reply, timings = await chat_turn(
                manager, groq, prompt, session_id, user_id, not args.no_llm, history=chat_history
            )
            print(f"  Reply  : {reply[:120]}")
            print(f"  Timing : {timings}")
            print()
            rows.append(timings)
    finally:
        await manager.on_session_end(session_id, user_id)
        await manager.shutdown()

    if rows:
        _hr("═")
        print("  BENCHMARK SUMMARY")
        _hr()
        def avg(field: str) -> float:
            return sum(getattr(r, field) for r in rows) / len(rows)
        print(f"  avg hot_path_ms : {avg('hot_path_ms'):.1f}")
        print(f"  avg groq_ms     : {avg('groq_ms'):.1f}")
        print(f"  avg write_ms    : {avg('write_ms'):.1f}")
        print(f"  avg total_ms    : {avg('total_ms'):.1f}")
        print(f"  min total_ms    : {min(r.total_ms for r in rows):.1f}")
        print(f"  max total_ms    : {max(r.total_ms for r in rows):.1f}")
        _hr("═")


# ---------------------------------------------------------------------------
# Interactive mode
# ---------------------------------------------------------------------------

async def run_interactive(args: argparse.Namespace) -> None:
    manager = await build_manager(args)
    groq = GroqClient(
        api_key=args.groq_api_key,
        model=args.chat_model,
        endpoint=args.groq_endpoint,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    session_id = args.session_id
    user_id = args.user_id

    # Start session (loads prior compression checkpoint if present)
    manager.on_session_start(session_id, user_id)

    if args.seed_demo:
        await seed_demo_memory(manager, user_id, session_id)

    _hr("═")
    print("  MEMORY SYSTEM — GROQ MANUAL TEST")
    _hr()
    print(f"  Embeddings : {'hash fallback (no Ollama)' if args.hash_embeddings else args.embedding_model}")
    print(f"  Chat model : {args.chat_model if not args.no_llm else 'offline (--no-llm)'}")
    print(f"  Session    : {session_id}")
    print(f"  User       : {user_id}")
    print(f"  Groq key   : {'✓ configured' if groq.is_configured() else '✗ NOT SET — will use offline mode'}")
    print(f"  Compress at: {args.compress_at} tokens")
    _hr()
    print("  Commands: /stats /recent /hot /session /compress /consolidate")
    print("           /decay /delegate /clear /quit")
    _hr("═")

    from collections import deque
    chat_history = deque(maxlen=5)

    last_hot: HotPathResult | None = None

    try:
        while True:
            try:
                raw = input("\n  You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not raw:
                continue

            # ── Built-in commands ──────────────────────────────────────────
            if raw in {"/quit", "/exit", "/q"}:
                break

            elif raw == "/stats":
                _print_stats(manager)
                continue

            elif raw == "/recent":
                items = manager.list_recent_memory(limit=8, user_id=user_id)
                _hr()
                print(f"  RECENT MEMORIES ({len(items)})")
                for item in items:
                    print(f"  [{item.memory_type}] {item.created_at.strftime('%H:%M:%S')}  {item.summary[:80]}")
                _hr()
                continue

            elif raw == "/hot":
                if last_hot:
                    _print_hot_result(last_hot)
                else:
                    print("  No hot path result yet. Send a message first.")
                continue

            elif raw == "/session":
                _print_session(manager, session_id)
                continue

            elif raw == "/compress":
                print("  Running session compression inline (test only — normally async)...")
                t0 = now_ms()
                result = await manager.session_compression.compress(session_id)
                elapsed = now_ms() - t0
                if result:
                    print(f"  ✓ Compressed in {elapsed:.1f}ms  "
                          f"tier={'LLM' if result.llm_used else 'rule/extractive'}  "
                          f"version={result.compression_version}  "
                          f"confidence={result.confidence:.2f}")
                    print(f"  Summary: {result.summary_paragraph[:200]}")
                    if result.bullets:
                        for b in result.bullets:
                            print(f"    • {b}")
                else:
                    print("  Skipped (no new turns since last compression).")
                continue

            elif raw == "/consolidate":
                print("  Running memory consolidation...")
                result = await manager.consolidate_memory(user_id=user_id)
                print(f"  Result: {result}")
                continue

            elif raw == "/decay":
                result = manager.decay_memory()
                print(f"  Decay result: {result}")
                continue

            elif raw == "/delegate":
                print("  Delegating test task to AgentRouter (maintenance → status)...")
                task_id = await manager.agent_router.delegate_task(
                    "maintenance", {"action": "status"}, priority=2
                )
                print(f"  Task ID: {task_id}")
                # Poll immediately (workers are off in test mode, so it'll be pending)
                poll = manager.agent_router.poll_task(task_id)
                print(f"  Poll result: {poll}")
                workers = manager.agent_router.get_worker_status()
                print(f"  Worker status: {json.dumps(workers, indent=4, default=str)}")
                continue

            elif raw == "/clear":
                items = manager.store.query(limit=100000)
                deleted = sum(1 for item in items if manager.delete_memory(item.id, hard=True))
                manager.semantic_cache.invalidate()
                manager.vector_store.save()
                print(f"  Cleared {deleted} memories.")
                continue

            elif raw.startswith("/"):
                print(f"  Unknown command: {raw}")
                continue

            # ── Normal chat turn ──────────────────────────────────────────
            try:
                reply, timings = await chat_turn(
                    manager, groq, raw, session_id, user_id, not args.no_llm, history=chat_history
                )
                last_hot = timings.hot_path_result
            except Exception as exc:
                print(f"  [error] {exc}")
                continue

            print(f"\n  Assistant: {reply}")
            print(f"\n  {timings}")
            if last_hot:
                print(
                    f"  Hot path: tokens_used={last_hot.tokens_used}/{last_hot.tokens_budget}  "
                    f"sources={last_hot.sources_used}"
                )

    finally:
        print("\n  Ending session and flushing...")
        await manager.on_session_end(session_id, user_id)
        await manager.shutdown()
        print("  Goodbye.")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _env_bool_action(env_name: str):
    class _Action(argparse.Action):
        def __init__(self, option_strings, dest, default=None, required=False, help=None):
            super().__init__(option_strings, dest, nargs=0, default=_env_flag(env_name), required=required, help=help)
        def __call__(self, parser, namespace, values, option_string=None):
            setattr(namespace, self.dest, True)
    return _Action


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Groq-backed manual test for the multi-agent memory system.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Modes
    p.add_argument("--benchmark", action=_env_bool_action("MEMORY_CHATBOT_BENCHMARK"),
                   help="Run fixed benchmark prompts instead of interactive chat.")
    p.add_argument("--no-llm", action=_env_bool_action("MEMORY_CHATBOT_NO_LLM"),
                   help="Skip Groq generation; exercise memory pipeline only.")
    p.add_argument("--seed-demo", action=_env_bool_action("MEMORY_CHATBOT_SEED_DEMO"),
                   help="Seed demo memories at startup.")

    # Embedding
    p.add_argument("--hash-embeddings", action=_env_bool_action("MEMORY_CHATBOT_HASH_EMBEDDINGS"),
                   help="Use local hash embeddings instead of Ollama (no Ollama needed).")
    p.add_argument("--hash-dimension", type=int,
                   default=int(os.getenv("MEMORY_CHATBOT_HASH_DIMENSION", "384")),
                   help="Hash embedding dimension (default: 384).")
    p.add_argument("--ollama-endpoint", default=os.getenv("OLLAMA_ENDPOINT", "http://localhost:11434"))
    p.add_argument("--embedding-model", default=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"))

    # Groq
    p.add_argument("--groq-api-key", default=os.getenv("GROQ_API_KEY", ""),
                   help="Groq API key. Default: GROQ_API_KEY env var.")
    p.add_argument("--groq-endpoint", default=os.getenv("GROQ_ENDPOINT", "https://api.groq.com/openai/v1/chat/completions"))
    p.add_argument("--chat-model", default=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
                   help=f"Groq model. Supported: {', '.join(GroqClient.SUPPORTED_MODELS)}")
    p.add_argument("--max-tokens", type=int, default=int(os.getenv("GROQ_MAX_TOKENS", "1024")))
    p.add_argument("--temperature", type=float, default=float(os.getenv("GROQ_TEMPERATURE", "0.7")))

    # Session
    p.add_argument("--user-id", default=os.getenv("MEMORY_CHATBOT_USER_ID", "local-test-user"))
    p.add_argument("--session-id", default=os.getenv("MEMORY_CHATBOT_SESSION_ID", "groq-test-session"))
    p.add_argument("--top-k", type=int, default=int(os.getenv("MEMORY_CHATBOT_TOP_K", "6")))

    # Compression
    p.add_argument("--compress-at", type=int, default=int(os.getenv("COMPRESS_TOKEN_THRESHOLD", "1600")),
                   help="Token count that triggers background session compression.")

    # Infrastructure
    p.add_argument("--faiss", action=_env_bool_action("MEMORY_CHATBOT_FAISS"),
                   help="Use FAISS vector store (requires faiss-cpu).")
    p.add_argument("--background", action=_env_bool_action("MEMORY_CHATBOT_BACKGROUND"),
                   help="Enable periodic background workers.")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()
    if args.benchmark:
        asyncio.run(run_benchmark(args))
    else:
        asyncio.run(run_interactive(args))
