from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import urllib.error
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from plugins.memory import MemoryManager  # noqa: E402
from plugins.memory.config import BackgroundConfig, EmbeddingConfig, MemoryConfig  # noqa: E402
from plugins.memory.embedding_engine import HashEmbeddingProvider  # noqa: E402
from plugins.memory.models import MemoryType  # noqa: E402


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


@dataclass
class Timings:
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    write_ms: float = 0.0
    total_ms: float = 0.0


class GroqChatClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "llama-3.1-8b-instant",
        endpoint: str = "https://api.groq.com/openai/v1/chat/completions",
        timeout_seconds: float = 60.0,
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.endpoint = endpoint
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def health_check(self) -> bool:
        return bool(self.api_key) and self.api_key != "your_groq_api_key_here"

    async def generate(self, messages: list[dict[str, str]]) -> str:
        return await asyncio.to_thread(self._generate_sync, messages)

    def _generate_sync(self, messages: list[dict[str, str]]) -> str:
        try:
            from groq import Groq
        except ImportError as exc:
            raise RuntimeError("The groq package is not installed. Run: pip install -r requirements.txt") from exc

        client_kwargs = {"api_key": self.api_key, "timeout": self.timeout_seconds}
        default_endpoint = "https://api.groq.com/openai/v1/chat/completions"
        if self.endpoint and self.endpoint != default_endpoint:
            client_kwargs["base_url"] = self.endpoint.removesuffix("/chat/completions")

        client = Groq(**client_kwargs)
        completion = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=1,
            max_completion_tokens=1024,
            top_p=1,
            stream=False,
            stop=None,
        )
        return (completion.choices[0].message.content or "").strip()


def offline_reply(user_message: str, memory_context: str) -> str:
    if memory_context:
        return (
            "I found relevant local memory and would answer with that context. "
            f"Most relevant memory:\n{memory_context.splitlines()[0]}\n\n"
            f"Your message was: {user_message}"
        )
    return (
        "I am running in offline fallback mode because no Groq API key or response was available. "
        f"I stored your message and can retrieve it later. You said: {user_message}"
    )


def provider_error_reply(message: str) -> str:
    return (
        "Groq did not return a response, so I am not going to fake one. "
        f"Provider error: {message}"
    )


async def build_manager(args: argparse.Namespace) -> MemoryManager:
    embedding_store_name = safe_store_name("hash" if args.hash_embeddings else args.embedding_model)
    config = MemoryConfig(
        data_dir=ROOT / "data" / "chatbot_memory" / embedding_store_name,
        migrations_dir=ROOT / "migrations",
        embedding=EmbeddingConfig(
            provider="ollama",
            ollama_endpoint=args.ollama_endpoint,
            model=args.embedding_model,
            fallback_dimension=args.hash_dimension,
        ),
        background=BackgroundConfig(enable_workers=args.background),
        extra={
            "offline_embedding_fallback": "hash" if args.hash_embeddings else "",
            "prefer_faiss": args.faiss,
        },
    )
    provider = HashEmbeddingProvider(args.hash_dimension) if args.hash_embeddings else None
    manager = MemoryManager(config=config, embedding_provider=provider)
    await manager.startup()
    return manager


async def chat_turn(
    manager: MemoryManager,
    chat_client: GroqChatClient,
    user_message: str,
    user_id: str,
    session_id: str,
    top_k: int,
    use_llm: bool,
) -> tuple[str, Timings]:
    timings = Timings()
    total_start = time.perf_counter()

    retrieval_start = time.perf_counter()
    results = await manager.search_memory(
        user_message,
        memory_types=[MemoryType.SEMANTIC, MemoryType.PREFERENCE, MemoryType.PROCEDURAL, MemoryType.EPISODIC],
        user_id=user_id,
        session_id=session_id,
        top_k=top_k,
    )
    memory_context = manager.retrieval_engine.compact_context(results, max_chars=2400)
    timings.retrieval_ms = elapsed_ms(retrieval_start)

    generation_start = time.perf_counter()
    if not use_llm:
        reply = offline_reply(user_message, memory_context)
    elif not await chat_client.health_check():
        reply = provider_error_reply("GROQ_API_KEY is missing or still set to the placeholder value in .env.")
    else:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a local AI chatbot with access to a privacy-preserving memory engine. "
                    "Use the memory context when relevant, but do not invent memories. "
                    "Be concise and helpful."
                ),
            },
            {
                "role": "user",
                "content": f"Memory context:\n{memory_context or '(none)'}\n\nUser message:\n{user_message}",
            },
        ]
        try:
            reply = await chat_client.generate(messages)
            if not reply:
                reply = provider_error_reply("Groq returned an empty message.")
        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            reply = provider_error_reply(str(exc))
    timings.generation_ms = elapsed_ms(generation_start)

    write_start = time.perf_counter()
    await manager.write_memory(
        user_message,
        user_id=user_id,
        session_id=session_id,
        source="chatbot:user",
        tags=["chatbot", "user-message"],
    )
    await manager.write_memory(
        reply,
        memory_type=MemoryType.EPISODIC,
        user_id=user_id,
        session_id=session_id,
        source="chatbot:assistant",
        tags=["chatbot", "assistant-reply"],
        metadata={
            "retrieved_memory_ids": [result.item.id for result in results],
            "retrieval_scores": [round(result.final_score, 4) for result in results],
        },
    )
    timings.write_ms = elapsed_ms(write_start)
    timings.total_ms = elapsed_ms(total_start)
    return reply, timings


async def seed_demo_memory(manager: MemoryManager, user_id: str, session_id: str) -> None:
    seeds = [
        ("The user prefers concise answers with concrete verification notes.", MemoryType.PREFERENCE, ["preference", "style"]),
        ("The memory system uses SQLite for metadata and local vector storage for retrieval.", MemoryType.SEMANTIC, ["architecture"]),
        ("When testing changes, run pytest and a direct sample script smoke test.", MemoryType.PROCEDURAL, ["workflow", "testing"]),
    ]
    for content, memory_type, tags in seeds:
        await manager.write_memory(
            content,
            memory_type=memory_type,
            user_id=user_id,
            session_id=session_id,
            source="chatbot:seed",
            tags=tags,
            metadata={"confirmed": True},
            pin=True,
        )


def elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def safe_store_name(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value.lower())
    return cleaned.strip("_") or "default"


def print_stats(manager: MemoryManager) -> None:
    stats = manager.get_statistics()
    print("\nMemory statistics")
    print(json.dumps(stats, indent=2, default=str))


def clear_current_memory(manager: MemoryManager) -> int:
    items = manager.store.query(limit=100000)
    deleted = 0
    for item in items:
        if manager.delete_memory(item.id, hard=True):
            deleted += 1
    manager.semantic_cache.invalidate()
    manager.vector_store.save()
    return deleted


async def run_interactive(args: argparse.Namespace) -> None:
    manager = await build_manager(args)
    chat_client = GroqChatClient(api_key=args.groq_api_key, model=args.chat_model, endpoint=args.groq_endpoint)
    if args.seed_demo:
        await seed_demo_memory(manager, args.user_id, args.session_id)

    print("Local memory chatbot is ready.")
    print("Commands: /stats, /recent, /consolidate, /decay, /clear, /quit")
    print(f"Embeddings: {'hash fallback' if args.hash_embeddings else args.embedding_model}")
    print(f"Chat provider: {'Groq ' + args.chat_model if not args.no_llm else 'offline fallback'}")

    try:
        while True:
            user_message = input("\nYou: ").strip()
            if not user_message:
                continue
            if user_message in {"/quit", "/exit"}:
                break
            if user_message == "/stats":
                print_stats(manager)
                continue
            if user_message == "/recent":
                for item in manager.list_recent_memory(limit=8, user_id=args.user_id):
                    print(f"- {item.memory_type} {item.created_at.isoformat()} :: {item.summary}")
                continue
            if user_message == "/consolidate":
                print(await manager.consolidate_memory(user_id=args.user_id))
                continue
            if user_message == "/decay":
                print(manager.decay_memory())
                continue
            if user_message == "/clear":
                deleted = clear_current_memory(manager)
                print(f"Cleared {deleted} memories from the active chatbot database.")
                continue

            reply, timings = await chat_turn(
                manager,
                chat_client,
                user_message,
                args.user_id,
                args.session_id,
                args.top_k,
                not args.no_llm,
            )
            print(f"\nAssistant: {reply}")
            print(
                "\nTimings: "
                f"retrieval={timings.retrieval_ms:.1f}ms, "
                f"generation={timings.generation_ms:.1f}ms, "
                f"memory_write={timings.write_ms:.1f}ms, "
                f"total={timings.total_ms:.1f}ms"
            )
    finally:
        await manager.shutdown()


async def run_benchmark(args: argparse.Namespace) -> None:
    manager = await build_manager(args)
    chat_client = GroqChatClient(api_key=args.groq_api_key, model=args.chat_model, endpoint=args.groq_endpoint)
    await seed_demo_memory(manager, args.user_id, args.session_id)
    prompts = [
        "What testing workflow should I use for this project?",
        "What does the memory system use for storage?",
        "How should you format your answers for me?",
        "Remember that I am evaluating memory retrieval speed today.",
        "What do you remember about my evaluation goal?",
    ]
    all_timings: list[Timings] = []
    try:
        for prompt in prompts:
            reply, timings = await chat_turn(
                manager,
                chat_client,
                prompt,
                args.user_id,
                args.session_id,
                args.top_k,
                not args.no_llm,
            )
            all_timings.append(timings)
            print(f"\nPrompt: {prompt}")
            print(f"Reply: {reply[:220]}")
            print(
                f"retrieval={timings.retrieval_ms:.1f}ms "
                f"generation={timings.generation_ms:.1f}ms "
                f"write={timings.write_ms:.1f}ms "
                f"total={timings.total_ms:.1f}ms"
            )
        averages = {
            "retrieval_ms": sum(t.retrieval_ms for t in all_timings) / len(all_timings),
            "generation_ms": sum(t.generation_ms for t in all_timings) / len(all_timings),
            "write_ms": sum(t.write_ms for t in all_timings) / len(all_timings),
            "total_ms": sum(t.total_ms for t in all_timings) / len(all_timings),
        }
        print("\nAverage timings")
        print(json.dumps(averages, indent=2))
        print_stats(manager)
    finally:
        await manager.shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive LLM chatbot using the local memory system.")
    parser.add_argument("--benchmark", action=env_bool_action("MEMORY_CHATBOT_BENCHMARK"), help="Run a fixed benchmark instead of interactive chat.")
    parser.add_argument("--no-llm", action=env_bool_action("MEMORY_CHATBOT_NO_LLM"), help="Skip Groq chat generation and use offline fallback replies.")
    parser.add_argument("--hash-embeddings", action=env_bool_action("MEMORY_CHATBOT_HASH_EMBEDDINGS"), help="Use deterministic local hash embeddings instead of Ollama embeddings.")
    parser.add_argument("--faiss", action=env_bool_action("MEMORY_CHATBOT_FAISS"), help="Prefer FAISS vector storage when faiss-cpu is installed.")
    parser.add_argument("--background", action=env_bool_action("MEMORY_CHATBOT_BACKGROUND"), help="Enable periodic background consolidation/decay jobs.")
    parser.add_argument("--seed-demo", action=env_bool_action("MEMORY_CHATBOT_SEED_DEMO"), help="Insert demo memories at startup.")
    parser.add_argument("--ollama-endpoint", default=os.getenv("OLLAMA_ENDPOINT", "http://localhost:11434"))
    parser.add_argument("--embedding-model", default=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"))
    parser.add_argument("--groq-api-key", default=os.getenv("GROQ_API_KEY", ""), help="Groq API key. Defaults to GROQ_API_KEY env var.")
    parser.add_argument("--groq-endpoint", default=os.getenv("GROQ_ENDPOINT", "https://api.groq.com/openai/v1/chat/completions"))
    parser.add_argument("--chat-model", default=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"))
    parser.add_argument("--hash-dimension", type=int, default=int(os.getenv("MEMORY_CHATBOT_HASH_DIMENSION", "384")))
    parser.add_argument("--user-id", default=os.getenv("MEMORY_CHATBOT_USER_ID", "local-test-user"))
    parser.add_argument("--session-id", default=os.getenv("MEMORY_CHATBOT_SESSION_ID", "memory-chatbot-demo"))
    parser.add_argument("--top-k", type=int, default=int(os.getenv("MEMORY_CHATBOT_TOP_K", "6")))
    return parser.parse_args()


def env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def env_bool_action(env_name: str):
    class EnvBoolAction(argparse.Action):
        def __init__(self, option_strings, dest, default=None, required=False, help=None):
            super().__init__(option_strings, dest, nargs=0, default=env_flag(env_name), required=required, help=help)

        def __call__(self, parser, namespace, values, option_string=None):
            setattr(namespace, self.dest, True)

    return EnvBoolAction


if __name__ == "__main__":
    parsed = parse_args()
    if parsed.benchmark:
        asyncio.run(run_benchmark(parsed))
    else:
        asyncio.run(run_interactive(parsed))
