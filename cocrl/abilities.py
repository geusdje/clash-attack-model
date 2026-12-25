"""How often each hero's ability can be used in a battle, from the hero's equipped gear.

Most heroes use their ability once. Gear with an activated ability can allow more: Blizzard Axe (Barbarian King)
has MaxActivations 3, each lasting DeactivateAfterTime (4.5-6 s by level) with BlockActivationWhileActive, then
ActivationCooldown 2 s: at max level one press every 6 s + 2 s = 500 ticks.
"""
from __future__ import annotations

import json
from functools import lru_cache

from . import config
from .constants import TICK_MS

ITEM_BASE = 90_000_000          # character_items.csv: global id = 90000000 + record index


@lru_cache(maxsize=1)
def _items() -> dict[int, list[dict]]:
    folder = next(config.where("tables").rglob("character_items/*.json")).parent
    records = []
    for path in folder.glob("*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        records.append((doc["identity"]["record_start_csv_row"], [r.get("raw_fields") or {} for r in doc["rows"]]))
    records.sort(key=lambda r: r[0])
    return {ITEM_BASE + i: rows for i, (_, rows) in enumerate(records)}


@lru_cache(maxsize=None)
def _ability(name: str) -> list[dict]:
    for path in config.where("tables").rglob("special_abilities/*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc["identity"]["name"] == name:
            return [r.get("raw_fields") or {} for r in doc["rows"]]
    return []


def _level_value(rows: list[dict], field: str, level: int) -> str:
    """The value at a 1-based level; empty cells repeat the last value above (CSV level rows)."""
    value = ""
    for row in rows[:max(1, level)]:
        if row.get(field) not in (None, ""):
            value = row[field]
    return value


def hero_limits(attacker: dict) -> dict[int, tuple[int, int]]:
    """{hero data id: (activations allowed, minimum ticks between activations)} for the heroes with special gear;
    heroes not listed use their ability once."""
    items = _items()
    upgrades = {u["id"]: u.get("cnt", 0) for u in attacker.get("character_item_upgrades", [])}
    limits = {}
    for equipped in attacker.get("character_item_equipped_characters", []):
        rows = items.get(equipped["f"])
        if not rows:
            continue
        level = upgrades.get(equipped["f"], 0) + 1
        ability = _level_value(rows, "MainAbilities", level)
        ability_level = int(_level_value(rows, "MainAbilityLevels", level) or 1)
        if not ability:
            continue
        arows = _ability(ability)
        count = int(_level_value(arows, "MaxActivations", ability_level) or 1)
        if count <= 1:
            continue
        active = int(_level_value(arows, "DeactivateAfterTime", ability_level) or 0)
        cooldown = int(_level_value(arows, "ActivationCooldown", ability_level) or 0)
        gap = round((active + cooldown) / TICK_MS)
        hero = equipped["s"]
        if count > limits.get(hero, (1, 0))[0]:
            limits[hero] = (count, gap)
    return limits


def hero_effect_ticks(attacker: dict) -> dict[int, int]:
    """{hero data id: ticks the effect of one press lasts}: the longest DeactivateAfterTime of the abilities the
    hero's equipment starts on a press (Heroic Torch 26.5 s, Healing Tome 20 s, Blizzard Axe 6 s; passive gear such
    as the Dragon Duke's has none)."""
    items = _items()
    upgrades = {u["id"]: u.get("cnt", 0) for u in attacker.get("character_item_upgrades", [])}
    out = {}
    for equipped in attacker.get("character_item_equipped_characters", []):
        rows = items.get(equipped["f"])
        if not rows:
            continue
        level = upgrades.get(equipped["f"], 0) + 1
        ability = _level_value(rows, "MainAbilities", level)
        ability_level = int(_level_value(rows, "MainAbilityLevels", level) or 1)
        if not ability:
            continue
        arows = _ability(ability)
        if str(_level_value(arows, "ActiveAfterPlayerInput", ability_level)).upper() != "TRUE":
            continue
        ms = int(_level_value(arows, "DeactivateAfterTime", ability_level) or 0)
        if ms > 0:
            out[equipped["s"]] = max(out.get(equipped["s"], 0), round(ms / TICK_MS))
    return out
