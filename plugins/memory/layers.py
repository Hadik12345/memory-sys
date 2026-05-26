from __future__ import annotations

from .models import MemoryItem, MemoryType
from .storage import SQLiteMemoryStore


class MemoryLayer:
    memory_type: MemoryType

    def __init__(self, store: SQLiteMemoryStore):
        self.store = store

    def list_recent(self, limit: int = 25, user_id: str | None = None) -> list[MemoryItem]:
        return self.store.list_recent(limit=limit, memory_type=self.memory_type, user_id=user_id)


class EpisodicMemory(MemoryLayer):
    memory_type = MemoryType.EPISODIC

    def timeline(self, user_id: str = "default", limit: int = 100) -> list[MemoryItem]:
        return self.store.query([self.memory_type], user_id=user_id, limit=limit)


class SemanticMemory(MemoryLayer):
    memory_type = MemoryType.SEMANTIC

    def facts_for_entity(self, entity: str, user_id: str = "default") -> list[MemoryItem]:
        return [item for item in self.store.query([self.memory_type], user_id=user_id, limit=500) if entity in item.entities]


class ProceduralMemory(MemoryLayer):
    memory_type = MemoryType.PROCEDURAL

    def procedures(self, user_id: str = "default", limit: int = 100) -> list[MemoryItem]:
        return self.store.query([self.memory_type], user_id=user_id, limit=limit)


class PreferenceMemory(MemoryLayer):
    memory_type = MemoryType.PREFERENCE

    def preferences(self, user_id: str = "default", confirmed: bool | None = None) -> list[MemoryItem]:
        items = self.store.query([self.memory_type], user_id=user_id, limit=500)
        if confirmed is None:
            return items
        return [item for item in items if bool(item.metadata.get("confirmed")) is confirmed]

