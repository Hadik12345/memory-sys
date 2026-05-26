from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable


class BackgroundJobRunner:
    def __init__(self):
        self.tasks: list[asyncio.Task] = []
        self.running = False

    async def start_periodic(self, interval_seconds: float, job: Callable[[], Awaitable[object] | object]) -> None:
        self.running = True
        self.tasks.append(asyncio.create_task(self._loop(interval_seconds, job)))

    async def stop(self) -> None:
        self.running = False
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks.clear()

    async def _loop(self, interval_seconds: float, job: Callable[[], Awaitable[object] | object]) -> None:
        while self.running:
            await asyncio.sleep(interval_seconds)
            result = job()
            if hasattr(result, "__await__"):
                await result  # type: ignore[misc]

