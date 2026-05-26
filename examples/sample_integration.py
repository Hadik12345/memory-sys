from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.memory import MemoryManager
from plugins.memory.config import BackgroundConfig, MemoryConfig


async def main() -> None:
    manager = MemoryManager(MemoryConfig(background=BackgroundConfig(enable_workers=False)))
    await manager.startup()
    try:
        await manager.write_memory(
            "Hardy prefers concise implementation summaries with verification notes.",
            user_id="hardy",
            session_id="demo",
        )
        results = await manager.search_memory("How should I report implementation work?", user_id="hardy")
        for result in results:
            print(result.final_score, result.item.summary)
    finally:
        await manager.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
