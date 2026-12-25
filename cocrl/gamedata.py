"""Static attributes from the game's tables (size, hitpoints, range, damage...).

The engine project extracts the tables from the game's package into game_database/<table>/<global_id>-<name>.json, one
row per level. Read once and kept in memory; the engine holds the same tables, this copy is only for the model's input.
"""

import json
from functools import cached_property

from . import config


class Entity:
    def __init__(self, table: str, raw: dict):
        identity = raw["identity"]
        self.table = table
        self.name = identity["name"]
        self.global_id = identity.get("global_id")
        self.rows = [row["raw_fields"] for row in raw["rows"]]

    def field(self, name: str, level_index: int = 0, default=None):
        """Raw CSV value for a zero-based level. Empty cells inherit from earlier rows."""
        for row in reversed(self.rows[: max(0, level_index) + 1]):
            value = row.get(name)
            if value not in (None, ""):
                return value
        return default

    def number(self, name: str, level_index: int = 0, default: int = 0) -> int:
        value = self.field(name, level_index)
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def size(self) -> tuple[int, int]:
        return self.number("Width", 0, 1), self.number("Height", 0, 1)

    def __repr__(self):
        return f"Entity({self.table}, {self.global_id}, {self.name!r}, levels={len(self.rows)})"


class GameData:
    def __init__(self):
        self.database = config.where("tables")

    @cached_property
    def by_id(self) -> dict[int, Entity]:
        index = {}
        for table in sorted(p for p in self.database.iterdir() if p.is_dir()):
            for path in table.glob("*.json"):
                raw = json.loads(path.read_bytes())
                if not isinstance(raw, dict) or "identity" not in raw or "rows" not in raw:
                    continue
                entity = Entity(table.name, raw)
                if entity.global_id is not None:
                    index.setdefault(int(entity.global_id), entity)
        return index

    def get(self, data_id: int) -> Entity | None:
        return self.by_id.get(int(data_id))

    def name(self, data_id: int) -> str:
        entity = self.get(data_id)
        return entity.name if entity else str(data_id)

    def size(self, data_id: int) -> tuple[int, int] | None:
        entity = self.get(data_id)
        return entity.size() if entity else None
