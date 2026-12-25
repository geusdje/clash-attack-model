"""The Crafting Station's defense (seasonal defense): its stats from the type in use and its module levels.

A layout's Crafting Station (1000097) records the season, each available type with its three modules (HP, attack,
effect; 10 levels each) and the type in use per layout slot (m_currentArchetype_<slot>, a special-ability id). The
type's base ability (level 1-4 by total module level, thresholds 9;18;27) gives range, air/ground and splash; the
attack module gives DPS (or damage / attack speed); some effects add to it:
  Cake Thrower      every throw also explodes (CakeThrowerExplosion: 950 damage, 2.5-tile radius at level 10)
  Inferno Candle    the effect module's extra abilities add targets (up to 4)
  Headhunter Tower  prefers heroes, HeroDamageMultiplier 200 (double damage to heroes)
Season 4: Inferno Candle, Headhunter Tower, Cake Thrower.
"""
from __future__ import annotations

import json
from functools import lru_cache

from . import config
from .abilities import _ability, _level_value

CRAFTING_STATION = 1000097


@lru_cache(maxsize=None)
def _table(folder: str, base: int) -> dict[int, tuple[str, list[dict]]]:
    records = []
    for path in (config.where("tables") / folder).glob("*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        records.append((doc["identity"]["record_start_csv_row"], doc["identity"]["name"],
                        [r.get("raw_fields") or {} for r in doc["rows"]]))
    return {base + i: (name, rows) for i, (_, name, rows) in enumerate(sorted(records, key=lambda r: r[0]))}


@lru_cache(maxsize=None)
def _spell(name: str) -> list[dict]:
    for path in (config.where("tables") / "spells").glob("*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc["identity"]["name"] == name:
            return [r.get("raw_fields") or {} for r in doc["rows"]]
    return []


def _f(rows, field, level) -> float:
    v = _level_value(rows, field, level)
    try:
        return float(v) if v else 0.0
    except ValueError:
        return 0.0


def stats(entry: dict, slot: int = 0) -> dict | None:
    """{name, dps, range, min_range, air, ground, splash, targets, hero_mult} of the type in use, or None."""
    ability_id = entry.get(f"m_currentArchetype_{slot}")
    abilities = _table("special_abilities", 86_000_000)
    if ability_id not in abilities:
        return None
    ability = abilities[ability_id][0]
    archetypes = _table("seasonal_defense_archetypes", 103_000_000)
    found = next(((aid, name, rows) for aid, (name, rows) in archetypes.items() if rows[0].get("SpecialAbility") == ability), None)
    if not found:
        return None
    aid, name, rows = found
    modules = _table("seasonal_defense_modules", 102_000_000)
    levels = {}
    for arch in entry.get("m_archetypes", []):
        if arch.get("m_pArchetypeData") == aid:
            for m in arch.get("m_modules", []):
                slot_ = m.get("slot") or {}
                if slot_.get("id") in modules:
                    levels[modules[slot_["id"]][0]] = slot_.get("cnt", 0) + 1
    thresholds = [int(t) for t in (rows[0].get("TotalModuleLevelThresholds") or "").split(";") if t]
    base_level = 1 + sum(1 for t in thresholds if sum(levels.values()) >= t)
    base = _ability(ability)
    out = {"name": name, "range": _f(base, "AttackRange", base_level) / 100,
           "min_range": _f(base, "MinAttackRange", base_level) / 100,
           "air": _level_value(base, "AirTargets", base_level) == "TRUE",
           "ground": _level_value(base, "GroundTargets", base_level) == "TRUE",
           "splash": _f(base, "DamageRadius", base_level) / 100, "dps": 0.0, "targets": 1,
           "hero_mult": (_f(base, "HeroDamageMultiplier", base_level) or 100) / 100}
    speed = 0.0
    for module_name in (rows[0].get("Modules") or "").split(";"):
        mrows = next((r for n, r in modules.values() if n == module_name), None)
        if not mrows:
            continue
        mab = _ability(mrows[0].get("SpecialAbility", ""))
        level = levels.get(module_name, 1)
        if _level_value(mab, "DPS", level) or _level_value(mab, "Damage", level):
            speed = _f(mab, "AttackSpeed", level)
            out["dps"] = _f(mab, "DPS", level) or (_f(mab, "Damage", level) * 1000 / speed if speed else 0.0)
        for extra in (_level_value(mab, "ExtraAbilities", level) or "").split(";"):
            if extra:
                out["targets"] = max(out["targets"], int(_f(_ability(extra), "NumMultiTargets", level) or 1))
        explosion_level = int(_f(mab, "HitSpellLevelOverride", level) or 0)
        if explosion_level and speed:                        # Cake Thrower: each throw also explodes
            projectile = _level_value(base, "Projectile", base_level) or ""
            spell = _spell(f"CakeThrowerExplosion{base_level}" if base_level > 1 else "CakeThrowerExplosion") \
                if "CakeThrower" in projectile else []
            if spell:
                out["dps"] += _f(spell, "Damage", explosion_level) * 1000 / speed
                out["splash"] = max(out["splash"], _f(spell, "Radius", explosion_level) / 100)
    return out
