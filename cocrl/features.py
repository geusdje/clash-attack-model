"""Observation encoding for the learning code: spatial planes, building tokens, unit tokens and scalars.

Everything is plain numpy (float32). Maps are indexed [channel, x, y] on the 50 x 50 tile grid, the same way as
the deploy area. Ids are mapped to small integers for embeddings: buildings 1 + (id - 1000000), traps
1 + (id - 12000000) offset by 200, units by category (troops, heroes, pets, others), 0 = unknown.

Static parts (layout, traps, threat maps) are computed once per battle in `Static`; the dynamic parts are read
from a ClashEnv on every decision in `encode`.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache

import numpy as np

from . import config, crafted, documents
from .deploy import MAP_TILES, footprint_size
from .gamedata import GameData

N = MAP_TILES
WALL, HIDDEN_TESLA = 1000010, 1000019

# Building groups that get their own occupancy plane (anything else is "other").
GROUPS = {
    "wall": [1000010], "town hall": [1000001], "clan castle": [1000014], "air defense": [1000012],
    "inferno": [1000027], "x-bow": [1000021], "air sweeper": [1000028], "firespitter": [1000089],
    # one plane per defense type whose threat differs a lot (a Super Wizard Tower is not a Wizard Tower)
    "wizard tower": [1000011], "super wizard tower": [1000102], "multi archer tower": [1000084],
    "ricochet cannon": [1000085], "multi gear tower": [1000079], "spiky tower": [1000107], "mortar": [1000013],
    "bomb tower": [1000032], "builders hut": [1000015], "firecracker": [1000108], "spell tower": [1000072], "monolith": [1000077], "revenge": [1000086],
    "crafting": [1000097], "guardian": [1000105], "hidden tesla": [1000019],
}
GROUP_NAMES = list(GROUPS) + ["other"]
GROUP_OF = {d: i for i, ids in enumerate(GROUPS.values()) for d in ids}
AIR_TRAPS = {12000005, 12000006}           # air bomb, seeking air mine
SPELL_TOWER = 1000072
CLAN_CASTLE, TOWN_HALL, ARCHER_TOWN_HALL = 1000014, 1000001, 119000001
SPAWNERS = ("castle", "town hall")
GUARDIAN_BUILDING = 1000105
SPAWN_SCALARS = 2 * len(SPAWNERS) + 1      # released + alive per spawner, guardian woken
GIGA_BOMB = 12000020                       # the one trap the attacker always sees (data: Visible = TRUE)
HIDDEN_TESLA = 1000019
SPELL_GROUPS = {"freeze": [26000005], "totem": [26000120], "haste": [26000011], "poison": [26000009]}  # rest: "other"
SPELL_GROUP_NAMES = list(SPELL_GROUPS) + ["other spell"]
SPELL_GROUP_OF = {d: i for i, ids in enumerate(SPELL_GROUPS.values()) for d in ids}

STATIC_PLANES = GROUP_NAMES + ["air traps", "ground traps", "hero flags", "deploy area"]
# Defense fire, redone at every observation from the defenses still standing (a Revenge Tower by its tier): per tile,
# the damage per second to one unit, and to a packed army ("packed": every target its multi-target / chain / bounce
# attack can take at once, e.g. a Super Wizard Tower 400 -> 2800; splash not counted).
FIRE_PLANES = ["air dps", "ground dps", "air dps packed", "ground dps packed"]
DYNAMIC_PLANES = ["building hp", "wall hp", "destroyed"] + FIRE_PLANES + ["own air", "own ground", "own heroes",
                  "fallen heroes", "recent deploys", "own units on walls", "walk distance", "straight distance",
                  "enemy units", "enemy unit air fire", "enemy unit ground fire", "enemy death freeze", "enemy freeze",
                  "frozen defenses", "beam targets", "triggered traps", "enemy blasts", "death blasts",
                  "rage tower area", "invisibility tower area", "poison tower reach",
                  "enemy rage", "enemy poison", "enemy invisibility", "air push",
                  "castle trigger area", "town hall trigger area", "guardian wake area", "wall layers",
                  "own walk through walls", "own heal", "own slow enemies", "own break walls"] + SPELL_GROUP_NAMES + \
                 ["own freezes"]
# "own freezes": our Freeze casts from the cast until they end, by the share still to come. The engine shows a Freeze's
# zone for under a second and the frozen defenses only 1.2 s after the cast.
FREEZE_SHOW_TICKS = 74 + 375                     # takes hold 74 ticks after the cast, then about 6 s
# Ticks from a zone's first report to its freeze (measured in the engine): the Freeze spell's, a dying Ice Golem's.
FREEZE_DELAY, DEATH_FREEZE_DELAY = 72, 24
# A defense inside an active enemy rage zone (a Spell Tower's, a dead Smasher's) does 60% more damage (measured in the
# engine). Shown in its numbers and in the fire planes.
RAGE_BOOST = 1.6
# How long the enemy's lasting zones last (measured in the engine): their planes show the share of the time left.
ZONE_TICKS = {"enemy rage": 1085, "enemy poison": 693, "enemy invisibility": 276}
PLANES = STATIC_PLANES + DYNAMIC_PLANES

MAX_BUILDINGS, BUILDING_FEATURES = 160, 33
MAX_UNITS, UNIT_FEATURES = 128, 28


def building_vocab(data_id: int) -> int:
    if 1000000 <= data_id < 1000200:
        return 1 + data_id - 1000000
    if 12000000 <= data_id < 12000100:
        return 201 + data_id - 12000000
    return 0


def unit_vocab(data_id: int) -> int:
    for base, offset, size in ((4000000, 1, 300), (28000000, 301, 20), (73000000, 321, 40), (2000000, 361, 100)):
        if base <= data_id < base + size:
            return offset + data_id - base
    return 0


def _number(entity, name, level, default=0.0):
    value = entity.field(name, level)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _truthy(entity, name, level):
    return str(entity.field(name, level, "")).upper() == "TRUE"


def _float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def defense_stats(game_data: GameData, entry: dict):
    """(dps, range tiles, min range tiles, hits air, hits ground) of a building at its level and mode."""
    if entry["data"] == crafted.CRAFTING_STATION:             # the seasonal defense in use, from its modules
        c = crafted.stats(entry)
        return (c["dps"], c["range"], c["min_range"], c["air"], c["ground"]) if c else (0.0, 0.0, 0.0, False, False)
    e = game_data.get(entry["data"])
    if not e:
        return 0.0, 0.0, 0.0, False, False
    lvl = entry.get("lvl", 0)
    alt = bool(entry.get("attack_mode")) and e.field("AltAttackRange", lvl) not in (None, "")
    pick = (lambda k: "Alt" + k) if alt else (lambda k: k)
    dps = _number(e, pick("DPS"), lvl) or _number(e, "DPS", lvl)
    if not dps:                                 # some defenses give damage per hit and the time between hits instead
        speed = _number(e, pick("AttackSpeed"), lvl) or _number(e, "AttackSpeed", lvl)
        hit = _number(e, pick("Damage"), lvl) or _number(e, "Damage", lvl)
        dps = hit * 1000 / speed if speed and hit else 0.0
    rng = _number(e, pick("AttackRange"), lvl) / 100
    air = _truthy(e, pick("AirTargets"), lvl) if alt else _truthy(e, "AirTargets", lvl)
    ground = _truthy(e, pick("GroundTargets"), lvl) if alt else _truthy(e, "GroundTargets", lvl)
    return dps, rng, _number(e, "MinAttackRange", lvl) / 100, air, ground


@lru_cache(maxsize=None)
def _projectile(name: str) -> dict:
    """First row of a projectile (projectiles.csv), by name; {} when missing."""
    for path in config.where("tables").rglob("projectiles/*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        rows = [r.get("raw_fields") or {} for r in doc["rows"]]
        if doc["identity"]["name"] == name or (rows and rows[0].get("Name") == name):
            return rows[0] if rows else {}
    return {}


@lru_cache(maxsize=1)
def _weapons() -> dict[int, list[dict]]:
    """weapons.csv rows by global id (49000000 + record index by CSV row): Spell Tower modes, Town Hall weapons."""
    records = []
    for path in config.where("tables").rglob("weapons/*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        records.append((doc["identity"].get("record_start_csv_row", 0), [r.get("raw_fields") or {} for r in doc["rows"]]))
    return {49_000_000 + i: rows for i, (_, rows) in enumerate(sorted(records, key=lambda r: r[0]))}


ENEMY_ZONES = {"Rage": "enemy rage", "Poison": "enemy poison", "Invisibility": "enemy invisibility"}


def spell_tower(entry: dict) -> dict | None:
    """The spell a Spell Tower casts, from its weapon mode (attack_mode_weapon; slot 0 is the one battles use):
    {kind: rage | poison | invisibility | earthquake, trigger: tiles, radius: tiles, on_self: bool, boost}.
    Engine check: Rage and Invisibility are cast on the tower itself (radius 5 / 4.5; 17 s / 4.5 s), Poison on the
    attacker's units (radius 5, about 11 s); Rage and Poison go off when a unit comes within 9 tiles, Invisibility
    within 4.5. Rage: defenses inside get +60% damage."""
    from .crafted import _spell
    from .abilities import _level_value
    rows = _weapons().get(entry.get("attack_mode_weapon"))
    if not rows:
        return None
    row = rows[0]
    spell_name = _projectile(row.get("Projectile", "")).get("HitSpell", "")
    spell = _spell(spell_name) if spell_name else []
    kind = next((k.lower() for k in ("Rage", "Poison", "Invisibility", "Earthquake") if k in spell_name), None)
    if not kind:
        return None
    return {"kind": kind, "trigger": float(row.get("AttackRange") or 0) / 100,
            "radius": float(_level_value(spell, "Radius", 1) or 0) / 100,
            "on_self": str(row.get("SelfAsAoeCenter")).upper() == "TRUE",
            "boost": float(_level_value(spell, "BuildingDamageBoostPercent", 1) or 0) / 100}


ARCHER = 4000001


@lru_cache(maxsize=1)
def clan_castle_radius() -> float:
    """CLAN_CASTLE_RADIUS (globals.csv): how close an attacker pulls the castle troops (13 tiles; engine-checked)."""
    for path in config.where("tables").rglob("globals/*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc["identity"]["name"] == "CLAN_CASTLE_RADIUS":
            return float((doc["rows"][0].get("raw_fields") or {}).get("NumberValue") or 13)
    return 13.0


@lru_cache(maxsize=1)
def _guardians() -> dict[int, dict]:
    """guardians.csv first rows by global id (107000000 + record index by CSV row)."""
    records = []
    for path in config.where("tables").rglob("guardians/*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        records.append((doc["identity"].get("record_start_csv_row", 0), (doc["rows"][0].get("raw_fields") or {})))
    return {107_000_000 + i: row for i, (_, row) in enumerate(sorted(records, key=lambda r: r[0]))}


def guardian_info(game_data: GameData, guardian_id=None, character=None) -> dict | None:
    """{character: unit data id, radius: tiles it wakes at} of a guardian, by its id (107000000 Longshot,
    107000001 Smasher, 107000008 Logger) or by its unit type. Engine check: each wakes when an attacker, air or
    ground, comes within ActivationRadius of its building (Longshot 20, Smasher 12, Logger 16)."""
    names = {}
    for i in range(4_000_000, 4_000_300):
        if game_data.get(i):
            names[game_data.name(i)] = i
    for gid, row in _guardians().items():
        if str(row.get("Deprecated")).upper() == "TRUE":
            continue
        unit = names.get(row.get("CharacterDatas", ""))
        if gid == guardian_id or (character is not None and unit == character):
            return {"character": unit, "radius": float(row.get("ActivationRadius") or 0)}
    return None


def _name_index(game_data: GameData) -> dict[str, dict[str, int]]:
    """Names of characters, buildings, traps and spells -> global ids (one game data, cached on it)."""
    cached = getattr(game_data, "_cocrl_names", None)
    if cached is None:
        cached = {"character": {}, "building": {}, "trap": {}, "spell": {}}
        for kind, lo, hi in (("character", 4_000_000, 4_000_300), ("building", 1_000_000, 1_000_200),
                             ("trap", 12_000_000, 12_000_100), ("spell", 26_000_000, 26_000_300)):
            for i in range(lo, hi):
                if game_data.get(i):
                    cached[kind].setdefault(game_data.name(i), i)
        game_data._cocrl_names = cached
    return cached


@lru_cache(maxsize=None)
def _rows_by_name(folder: str) -> dict[str, list[dict]]:
    """All records of a table folder by name, read once (special_abilities, projectiles)."""
    out = {}
    for path in config.where("tables").rglob(f"{folder}/*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        rows = [r.get("raw_fields") or {} for r in doc["rows"]]
        out.setdefault(doc["identity"]["name"], rows)
        if rows and rows[0].get("Name"):
            out.setdefault(rows[0]["Name"], rows)
    return out


@lru_cache(maxsize=None)
def _rows_by_id(folder: str, base: int) -> dict[int, list[dict]]:
    """All records of a table folder by global id (base + record index by CSV row): heroes 28000000, pets 73000000."""
    records = []
    for path in config.where("tables").rglob(f"{folder}/*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        records.append((doc["identity"].get("record_start_csv_row", 0), [r.get("raw_fields") or {} for r in doc["rows"]]))
    return {base + i: rows for i, (_, rows) in enumerate(sorted(records, key=lambda r: r[0]))}


def spells_from(game_data: GameData, roots, *, abilities_from=(), depth: int = 4) -> set[int]:
    """Spell ids that the given characters / buildings / traps (ids) and abilities (names) can produce, following the
    data's references: spawned characters (squads, Action Figure), abilities (equipment), projectiles (hit spells).
    Cached by its inputs (a battle reset reuses the walk)."""
    cache = getattr(game_data, "_cocrl_spells_from", None)
    if cache is None:
        cache = game_data._cocrl_spells_from = {}
    key = (frozenset(roots), tuple(abilities_from), depth)
    if key not in cache:
        cache[key] = frozenset(_spells_from(game_data, roots, abilities_from, depth))
    return set(cache[key])


def _spells_from(game_data: GameData, roots, abilities_from, depth: int) -> set[int]:
    names = _name_index(game_data)
    ability_rows, projectile_rows = _rows_by_name("special_abilities"), _rows_by_name("projectiles")

    def _ability(name):
        return ability_rows.get(name, [])

    def _projectile(name):
        rows = projectile_rows.get(name)
        return rows[0] if rows else {}
    out, seen = set(), set()

    def values(rows):
        for r in rows:
            for v in r.values():
                if isinstance(v, str) and v and not v.isdigit():
                    for part in v.split(";"):
                        yield part.strip()

    def walk(kind, key, left):
        if (kind, key) in seen or left < 0:
            return
        seen.add((kind, key))
        if kind == "id":
            e = game_data.get(key)
            rows = e.rows if e else (_rows_by_id("heroes", 28_000_000).get(key) or _rows_by_id("pets", 73_000_000).get(key)
                                     or [])
        elif kind == "ability":
            rows = _ability(key)
        else:
            rows = [_projectile(key)] if _projectile(key) else []
        for v in values(rows):
            if v in names["spell"]:
                out.add(names["spell"][v])
            if v in names["character"]:
                walk("id", names["character"][v], left - 1)
            if _ability(v):
                walk("ability", v, left - 1)
            elif _projectile(v):
                walk("projectile", v, left - 1)

    for i in roots:
        walk("id", i, depth)
    for a in abilities_from:
        walk("ability", a, depth)
    return out


def equipment_abilities(avatar: dict) -> list[str]:
    """Ability names of the equipment the avatar's heroes wear (MainAbilities / ExtraAbilities)."""
    from .abilities import _items
    items = _items()
    out = []
    for e in avatar.get("character_item_equipped_characters") or []:
        rows = items.get(e.get("f")) or []
        for r in rows[:1]:
            for k in ("MainAbilities", "ExtraAbilities"):
                out += [x.strip() for x in str(r.get(k) or "").split(";") if x.strip()]
    return out


def spell_sides(game_data: GameData, document: dict) -> tuple[set[int], set[int]]:
    """(attacker's, defender's) spell zone ids: what each side's army, equipment, buildings and traps can produce."""
    att, dfn = document.get("attacker") or {}, document.get("defender") or {}
    level = documents.full_level(document)
    own_roots = {r["id"] for key in ("units", "spells", "sieges", "alliance_units", "friendly_alliance_units")
                 for r in att.get(key) or [] if r.get("cnt", 0) > 0}
    own_roots |= {i for i in att.get("pets") or [] if i}             # heroes and their pets, as [hero, pet, ...]
    own = spells_from(game_data, own_roots, abilities_from=equipment_abilities(att)) | own_roots
    enemy_roots = {b["data"] for b in level.get("buildings", [])} | {t["data"] for t in level.get("traps", [])} | {
        r["id"] for r in dfn.get("alliance_units") or [] if r.get("cnt", 0) > 0}
    enemy_roots |= {i for i in dfn.get("pets") or [] if i}
    enemy = spells_from(game_data, enemy_roots, abilities_from=equipment_abilities(dfn))
    return own, enemy


def castle_troop_types(game_data: GameData, document: dict) -> set[int]:
    """The defender's castle troops as they fight ("Defensive Ice Golem" for an Ice Golem), plus the plain ids."""
    names = {}
    for i in range(4_000_000, 4_000_300):
        e = game_data.get(i)
        if e:
            names[game_data.name(i)] = i
    out = set()
    for row in (document.get("defender") or {}).get("alliance_units") or []:
        if row.get("cnt", 0) > 0 and 4_000_000 <= row["id"] < 4_001_000:
            out.add(row["id"])
            twin = names.get("Defensive " + game_data.name(row["id"]))
            if twin:
                out.add(twin)
    return out


def bounce_reach(projectile: str) -> float:
    """Tiles a bounce can jump from one target to the next: MaxBounceDistance (Ricochet 3.5, Revenge 4.5)."""
    return float(_projectile(projectile).get("MaxBounceDistance") or 0) / 100 if projectile else 0.0


def bounce_cut(projectile: str) -> float:
    """Damage lost per bounce: BounceDamageReductionPercent of the projectile (Ricochet Cannon 30%, Revenge 40%)."""
    return float(_projectile(projectile).get("BounceDamageReductionPercent") or 0) / 100 if projectile else 0.0


def spread(hit: float, cut: float, star: bool) -> float:
    """Total damage of one attack on `hit` targets, in units of the first hit. A bounce chain loses `cut` at every
    jump (1, 1-cut, (1-cut)^2, ...: Revenge 100/60/36%); a star (Super Wizard Tower, chain depth 1) jumps from the
    first target to every other one, each at 1-cut (100/40/40/...%)."""
    extra = max(0.0, hit - 1)
    if star or cut <= 0:
        return 1 + extra * (1 - cut)
    keep = 1 - cut
    return (1 - keep ** (extra + 1)) / cut


def defense_area(game_data: GameData, entry: dict) -> dict:
    """How a defense spreads its damage, at its level and mode, read generically from the data:
    splash radius (tiles); targets hit at once (NumMultiTargets, or bounces + 1: Multi Archer Tower 3, multi-target
    Inferno 6, Ricochet Cannon 2); extra damage as a share of the target's max HP (Monolith 15%); damage reflected
    onto attackers as a share of their HP (Spiky Tower 9%); top DPS of a ramping single-target Inferno (3300);
    chained hits (Super Wizard Tower: ChainAttackFactor 15, each ChainAttackDamageReductionPercent 60% weaker)."""
    out = {"splash": 0.0, "targets": 1, "percent_hp": 0.0, "reflect": 0.0, "ramp": 0.0, "stages": [], "attack_s": 0.0,
           "chain_cut": 0.0, "chain_dist": 0.0,
           "chain_star": False, "hero_mult": 1.0, "cone": 0.0, "aim": 0.0,
           "behind_reach": 0.0, "behind_cone": 0.0, "behind_dps": 0.0}
    if entry["data"] == crafted.CRAFTING_STATION:
        c = crafted.stats(entry)
        if c:
            out.update(splash=c["splash"], targets=c["targets"], hero_mult=c["hero_mult"])
        return out
    e = game_data.get(entry["data"])
    if not e:
        return out
    lvl = entry.get("lvl", 0)
    # Facing defenses (Firespitter 150 deg, Air Sweeper 105 deg): they only act inside a cone around aim_angle
    # (degrees in map coordinates: 0 = +x, 90 = +y; checked in the engine). Slot 0 is the one battles use.
    out["cone"] = _number(e, "TargetingConeAngle", lvl)
    if out["cone"]:
        out["aim"] = float(entry.get("aim_angle") or 0)
    alt = bool(entry.get("attack_mode")) and e.field("AltAttackRange", lvl) not in (None, "")
    out["splash"] = ((_number(e, "AltDamageRadius", lvl) if alt else 0.0) or _number(e, "DamageRadius", lvl)) / 100
    multi = _truthy(e, "AltMultiTargets", lvl) if alt else _truthy(e, "MultiTargets", lvl)
    count = _number(e, "AltNumMultiTargets" if alt else "NumMultiTargets", lvl)
    bounces = _number(e, "ProjectileBounces", lvl)
    out["targets"] = int(count) if multi and count else int(bounces) + 1 if bounces else 1
    if bounces:                                                  # Ricochet Cannon: the bounce does 70%
        out["chain_cut"] = bounce_cut(str(e.field("Projectile", lvl, "") or ""))
        out["chain_dist"] = bounce_reach(str(e.field("Projectile", lvl, "") or ""))
    chain = _number(e, "ChainAttackFactor", lvl)                 # Super Wizard Tower: the first target plus up to
    if chain:                                                    # 15 others within 4 tiles of it, each at 40%
        out["targets"] = int(chain) + 1
        out["chain_cut"] = _number(e, "ChainAttackDamageReductionPercent", lvl) / 100
        out["chain_star"] = _number(e, "ChainAttackDepth", lvl) <= 1
        out["chain_dist"] = _number(e, "ChainAttackDistance", lvl) / 100   # 4 tiles from the first target
    out["percent_hp"] = _number(e, "DamagePermilHp", lvl) / 1000
    if _truthy(e, "ReflectsDamage", lvl):
        out["reflect"] = _number(e, "SpikeDamagePermilHp", lvl) / 1000
    out["attack_s"] = _number(e, "AttackSpeed", lvl) / 1000
    if _truthy(e, "IncreasingDamage", lvl) and not alt:
        out["ramp"] = _number(e, "DPSLv3", lvl) or _number(e, "DPSLv2", lvl)
        # Single-target Inferno: (DPS, from how many ticks on the same target). Engine check: 155 / 330 / 3300 (x1.25),
        # the second from 1.5 s, the third from 5.25 s; multi-target mode does not ramp.
        out["stages"] = [(_number(e, k, lvl), _number(e, t, lvl) / 16.0) for k, t in
                         (("DPS", ""), ("DPSLv2", "Lv2SwitchTime"), ("DPSLv3", "Lv3SwitchTime")) if _number(e, k, lvl)]
    out.update(behind_hit(str(e.field("Projectile", lvl, "") or ""), _number(e, "AttackSpeed", lvl)))
    return out


@lru_cache(maxsize=None)
def _behind_hit(projectile: str, attack_speed_ms: float) -> tuple:
    return tuple(sorted(behind_hit_uncached(projectile, attack_speed_ms).items()))


def behind_hit(projectile: str, attack_speed_ms: float) -> dict:
    return dict(_behind_hit(projectile, attack_speed_ms))


def behind_hit_uncached(projectile: str, attack_speed_ms: float) -> dict:
    """A second hit in a cone behind the target, from the projectile's HitSpell (Firecracker Tower: 90 deg, 1-5 tiles
    behind, 385 falling to 200 per shot). Engine check (Minus One): the target takes only the shot (694); units 2/3/4
    tiles behind take about 420/330/230, air too, within 45 deg of the line from the tower; none past 5 tiles.
    Gives the reach (tiles), cone (deg) and the mean damage per second on one unit in it (before the modifier)."""
    out = {"behind_reach": 0.0, "behind_cone": 0.0, "behind_dps": 0.0}
    row = _projectile(projectile) if projectile else {}
    if not row.get("HitSpell") or not attack_speed_ms:
        return out
    from .crafted import _spell
    from .abilities import _level_value
    rows = _spell(row["HitSpell"])
    level = int(row.get("HitSpellLevel") or 1)
    cone = float(_level_value(rows, "ConeAngle", level) or 0)
    if not cone:
        return out
    high = float(_level_value(rows, "Damage", level) or 0)
    low = float(_level_value(rows, "MinDamage", level) or high)
    out.update(behind_reach=float(_level_value(rows, "Radius", level) or 0) / 100, behind_cone=cone,
               behind_dps=(high + low) / 2 * 1000 / attack_speed_ms)
    return out


REVENGE_TOWER = 1000086


_MODIFIERS: dict[int, list[dict]] = {}


def _modifier_rows(modifier: int) -> list[dict]:
    """battle_modifiers.csv rows of a modifier: global id = 92000000 + record index (by CSV row)."""
    if not _MODIFIERS:
        import json
        records = []
        for path in (config.where("tables") / "battle_modifiers").glob("*.json"):
            doc = json.loads(path.read_text(encoding="utf-8"))
            records.append((doc["identity"]["record_start_csv_row"], [r.get("raw_fields") or {} for r in doc["rows"]]))
        for i, (_, rows) in enumerate(sorted(records, key=lambda r: r[0])):
            _MODIFIERS[92_000_000 + i] = rows
    return _MODIFIERS.get(modifier, [])


def building_damage_factor(game_data: GameData, modifier: int | None) -> float:
    """Battle modifier on the defender's buildings (Minus One 92000001: DamageMultiplier 125 -> 1.25). Percentage
    damage (Monolith, Spiky Tower) is not affected."""
    for row in (_modifier_rows(modifier) if modifier else []):
        if str(row.get("Defender")).upper() == "TRUE" and row.get("BuildingClass") and row.get("DamageMultiplier"):
            return float(row["DamageMultiplier"]) / 100
    return 1.0


def unit_damage_factor(modifier: int | None, kind: str) -> float:
    """Battle modifier on the defender's heroes / guardians (Minus One: damage and HP x1.25; engine check: every hit
    of the 4 defending heroes and 3 guardians is the data's damage x1.25). The defender's other troops (castle, Town
    Hall archers) have no modifier row: x1."""
    key = {"hero": "Heroes", "guardian": "Guardians"}.get(kind)
    for row in (_modifier_rows(modifier) if modifier and key else []):
        if str(row.get("Defender")).upper() == "TRUE" and str(row.get(key)).upper() == "TRUE" \
                and row.get("DamageMultiplier"):
            return float(row["DamageMultiplier"]) / 100
    return 1.0


def _guardian_characters(game_data: GameData) -> set[int]:
    names = _name_index(game_data)["character"]
    return {names[r["CharacterDatas"]] for r in _guardians().values() if r.get("CharacterDatas") in names}


_UNIT_STATS = {}


def enemy_unit_stats(game_data: GameData, data_id: int, level: int, modifier: int | None = None) -> dict | None:
    """Combat numbers of a defending unit (hero, guardian, castle troop, Town Hall archer) at its 1-based level, from
    the data, damage with the battle modifier. Engine checks: every hit of the defending King, Queen, Minion Prince,
    Dragon Duke, Longshot, Smasher and Logger is the data x1.25; defending heroes fight at their own level only: no
    equipment, no abilities (the Dragon Duke does not rage when alone, nobody heals). Guardians do use theirs: the
    Smasher's rage zone when it dies, its boost when the Town Hall falls. Death blasts are not raised by the modifier
    (Longshot: 1000)."""
    key = (id(game_data), data_id, int(level or 1), modifier)
    if key in _UNIT_STATS:
        return _UNIT_STATS[key]
    from .abilities import _level_value
    if 28_000_000 <= data_id < 28_000_100:
        rows, kind = _rows_by_id("heroes", 28_000_000).get(data_id), "hero"
    else:
        e = game_data.get(data_id)
        rows = e.rows if e else None
        kind = "guardian" if data_id in _guardian_characters(game_data) else "troop"
    if not rows:
        _UNIT_STATS[key] = None
        return None
    lvl = max(1, min(int(level or 1), len(rows)))
    value = lambda k: _level_value(rows, k, lvl)
    num = lambda k: _float(value(k))
    yes = lambda k: str(value(k)).upper() == "TRUE"
    factor = unit_damage_factor(modifier, kind)
    air, ground = yes("AirTargets"), yes("GroundTargets")
    if not air and not ground and num("DPS"):
        ground = True
    # Negative DPS is repair (Defending Builders fix buildings, -95/s): not damage to the attacker.
    out = {"kind": kind, "dps": max(0.0, num("DPS")) * factor, "range": num("AttackRange") / 100, "air": air, "ground": ground,
           "splash": num("DamageRadius") / 100, "penetrate": yes("PenetratingProjectile"),
           "pushback": num("Pushback") / 100, "death_damage": num("DieDamage"),
           "death_radius": num("DieDamageRadius") / 100, "death_delay": num("DieDamageDelay") / 16.0,
           "death_air": yes("DieDamageAffectsAir"), "death_freeze": None, "death_freeze_zone": None, "death_rage": None,
           "home_boost": 1.0}
    names = [n for n in str(value("SpecialAbilities") or "").split(";") if n]
    levels = str(value("SpecialAbilitiesLevel") or "").split(";")
    table = _rows_by_name("special_abilities")
    for k, name in enumerate(names):
        arows = table.get(name)
        if not arows:
            continue
        alvl = int(_float(levels[k] if k < len(levels) else 1, 1))
        a = lambda f: _level_value(arows, f, alvl)
        if str(a("ActivateAfterTownHallDies")).upper() == "TRUE":     # Smasher: +60% damage once the Town Hall falls
            out["home_boost"] = 1 + _float(a("BoostDamagePercentage")) / 100
        if str(a("ActiveOnDeath")).upper() == "TRUE" and a("SelfSpell"):
            sid = _name_index(game_data)["spell"].get(a("SelfSpell"))
            se = game_data.get(sid) if sid else None
            if se:
                sl = int(_float(a("SelfSpellLevel"), 1)) - 1
                radius = _number(se, "Radius", sl) / 100
                if _number(se, "FreezeTimeMS", sl) > 0:        # defending Ice Golem: freezes attackers around it
                    centre = _number(se, "FreezeTimeMS", sl) / 16.0
                    out["death_freeze"] = (radius, centre)
                    out["death_freeze_zone"] = (sid, (radius, centre, (_number(se, "FreezeOuterTimeMS", sl) or centre * 16.0) / 16.0))
                elif _number(se, "DamageBoostPercent", sl) > 0 or _number(se, "BuildingDamageBoostPercent", sl) > 0:
                    out["death_rage"] = (radius, _number(se, "NumberOfHits", sl) * _number(se, "TimeBetweenHitsMS", sl) / 16.0)
    _UNIT_STATS[key] = out
    return out


def revenge_tiers(game_data: GameData, level: int) -> list[tuple[float, int, float, float]]:
    """Revenge Tower (dps, targets, damage lost per bounce, bounce reach in tiles) by tier 1-4: the tier rises with destroyed buildings
    (5, 25, 50); the DebrisTowerTier abilities give each tier's damage, attack speed, bounces and projectile (tier 1
    does not attack; the bounces lose 40% each: 100/60/36%)."""
    from .abilities import _ability, _level_value
    out = []
    for tier in (1, 2, 3, 4):
        rows = _ability(f"DebrisTowerTier{tier}")
        if not rows or _level_value(rows, "DisableAttacking", level + 1) == "TRUE":
            out.append((0.0, 0, 0.0, 0.0))
            continue
        damage = float(_level_value(rows, "Damage", level + 1) or 0)
        speed = float(_level_value(rows, "AttackSpeed", level + 1) or 1200)
        bounces = int(_level_value(rows, "ProjectileBounces", level + 1) or 0)
        projectile = _level_value(rows, "Projectile", level + 1)
        out.append((damage * 1000 / speed, bounces + 1, bounce_cut(projectile), bounce_reach(projectile)))
    return out


def in_cone(dx, dy, aim: float, cone: float):
    """Whether offsets (dx, dy) from a facing defense lie inside its cone (always True for cone 0)."""
    if not cone:
        return np.ones(np.broadcast(dx, dy).shape, bool) if np.ndim(dx) or np.ndim(dy) else True
    diff = (np.degrees(np.arctan2(dy, dx)) - aim + 180.0) % 360.0 - 180.0
    return (np.abs(diff) <= cone / 2 + 1e-6) | ((np.asarray(dx) == 0) & (np.asarray(dy) == 0))


WALL_WALK_COST = 10.0        # extra tiles for walking through a standing wall tile (engine check of first targets:
                             # 56/60 by walking distance with walls as obstacles; costs 5, 20, 1000 gave the same)


def walk_distance(targets: np.ndarray, walls: np.ndarray) -> np.ndarray:
    """Tiles to walk from each tile to the nearest target tile (8 neighbours, diagonal 1.414; diagonal wall gaps let
    units through, as in the game), a standing wall tile costing WALL_WALK_COST more to cross."""
    inf = 1e6
    d = np.where(targets, 0.0, inf)
    pen = np.where(walls, WALL_WALK_COST, 0.0)
    steps = [(dx, dy, math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    for _ in range(400):
        e = np.pad(d + pen, 1, constant_values=inf)
        best = d
        for dx, dy, c in steps:
            best = np.minimum(best, e[1 + dx:1 + dx + N, 1 + dy:1 + dy + N] + c)
        best = np.where(targets, 0.0, best)
        if np.array_equal(best, d):
            break
        d = best
    return d


def straight_distance(rects) -> np.ndarray:
    """Straight-line tiles from each tile centre to the nearest edge of any of these footprints (x, y, w, h)."""
    xs = np.arange(N)[:, None] + 0.5
    ys = np.arange(N)[None, :] + 0.5
    out = np.full((N, N), 1e6)
    for x, y, w, h in rects:
        dx = np.maximum(np.maximum(x - xs, 0), xs - (x + w))
        dy = np.maximum(np.maximum(y - ys, 0), ys - (y + h))
        out = np.minimum(out, np.hypot(dx, dy))
    return out


def wall_layers(walls: set[tuple[int, int]]):
    """(layers, region): for every tile, how many wall tiles a ground unit must break to get there from outside the
    map, and which open region it is in. Open tiles join their 8 neighbours: walls only seal when they touch side by
    side ((3,3) + (4,4) leaves a gap; (3,3) + (3,4) + (4,4) closes it). Buildings do not count."""
    from collections import deque
    INF = 1 << 30
    layers = np.full((N, N), INF, np.int32)
    q = deque()
    for x in range(N):
        for y in range(N):
            if x in (0, N - 1) or y in (0, N - 1):
                c = int((x, y) in walls)
                if c < layers[x, y]:
                    layers[x, y] = c
                    (q.appendleft if c == 0 else q.append)((x, y))
    steps = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    while q:                                   # 0-1 BFS: entering a wall tile costs 1
        x, y = q.popleft()
        d = layers[x, y]
        for dx, dy in steps:
            nx, ny = x + dx, y + dy
            if 0 <= nx < N and 0 <= ny < N:
                c = d + int((nx, ny) in walls)
                if c < layers[nx, ny]:
                    layers[nx, ny] = c
                    (q.appendleft if c == d else q.append)((nx, ny))
    region = np.full((N, N), -1, np.int32)
    label = 0
    for x in range(N):
        for y in range(N):
            if region[x, y] >= 0 or (x, y) in walls:
                continue
            region[x, y] = label
            q = deque([(x, y)])
            while q:
                cx, cy = q.popleft()
                for dx, dy in steps:
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < N and 0 <= ny < N and region[nx, ny] < 0 and (nx, ny) not in walls:
                        region[nx, ny] = label
                        q.append((nx, ny))
            label += 1
    return layers, region


def _disc(plane, cx, cy, radius, value, aim: float = 0.0, cone: float = 0.0, stack: bool = True, inner: float = 0.0,
          soonest: bool = False):
    x0, x1 = max(0, int(cx - radius)), min(N, int(cx + radius) + 2)
    y0, y1 = max(0, int(cy - radius)), min(N, int(cy + radius) + 2)
    xs = np.arange(x0, x1)[:, None] + 0.5
    ys = np.arange(y0, y1)[None, :] + 0.5
    inside = (xs - cx) ** 2 + (ys - cy) ** 2 <= radius ** 2
    if inner:
        inside = inside & ((xs - cx) ** 2 + (ys - cy) ** 2 >= inner ** 2)
    if cone:
        inside = inside & in_cone(xs - cx, ys - cy, aim, cone)
    if soonest:                                # time left to a blast: where they overlap, the one that hits first
        part = plane[x0:x1, y0:y1]
        plane[x0:x1, y0:y1] = np.where(inside, np.where(part > 0, np.minimum(part, value), value), part)
    elif stack:
        plane[x0:x1, y0:y1] += value * inside
    else:                                      # the same spell twice does not stack: keep the larger
        plane[x0:x1, y0:y1] = np.maximum(plane[x0:x1, y0:y1], value * inside)


class Static:
    """Per-battle static encoding: occupancy, traps, hero flags, deploy area, threat maps, building tokens.

    hidden_known=False: the attacker is not told the hidden information. Traps then show only the Giga Bomb
    (always visible in game) until they trigger (the "triggered traps" plane), and hidden teslas are left out
    of every plane and token until they reveal themselves (they shoot or lose HP; see encode)."""

    def __init__(self, document: dict, deploy_area: np.ndarray, game_data: GameData, hidden_known: bool = True):
        level = documents.full_level(document)     # a ranked battle's hidden teslas and traps come in at tick 85
        self.hidden_known = hidden_known
        self.planes = np.zeros((len(STATIC_PLANES), N, N), np.float32)
        p = {name: i for i, name in enumerate(STATIC_PLANES)}
        self.buildings = []                       # non-wall buildings, token order
        self.hidden, self.revealed = set(), set() # hidden teslas not shown yet / shown after revealing
        self.game_data = game_data
        self.spell_seen = {}                      # spell zone id -> tick first seen (for the time left to a blast)
        self._blast = {}                          # spell data id -> (cast by the defense, ticks from landing to hit)
        self.fire, self.fire_tiers = {}, {}       # defense id -> {fire plane: its part} (Revenge Tower: per tier)
        self._fire_cache = {}
        factor = building_damage_factor(game_data, document.get("battleModifier"))
        for b in level["buildings"]:
            w, h = footprint_size(game_data, b["data"])
            group = GROUP_OF.get(b["data"], len(GROUPS))
            hidden = b["data"] == HIDDEN_TESLA and not hidden_known
            if not hidden:
                self.planes[group, b["x"]:b["x"] + w, b["y"]:b["y"] + h] = 1.0
            if b["data"] == WALL:
                continue
            dps, rng, min_rng, air, ground = defense_stats(game_data, b)
            hp_data = _number(game_data.get(b["data"]), "Hitpoints", b.get("lvl", 0)) if game_data.get(b["data"]) else 0.0
            area = defense_area(game_data, b)
            dps *= factor                          # battle modifier (Minus One x1.25); percentages unchanged
            cx, cy = b["x"] + w / 2, b["y"] + h / 2
            entry = {"id": b["id"], "data": b["data"], "group": group, "cx": cx, "cy": cy, "w": w, "h": h,
                     "dps": dps, "range": rng, "min_range": min_rng, "air": air, "ground": ground,
                     "splash": area["splash"], "targets": area["targets"], "percent_hp": area["percent_hp"],
                     "reflect": area["reflect"], "ramp": area["ramp"] * factor, "chain_cut": area["chain_cut"],
                     "stages": [(d * factor, t) for d, t in area.get("stages", [])],
                     # Monolith: each hit also takes 15% of the target's max HP (engine: hit = 440.6 + 0.15 x max HP
                     # for every target, the 15% not raised by Minus One; the fixed part is the data's +4%)
                     "percent_per_s": area["percent_hp"] / area["attack_s"] if area["percent_hp"] and area.get("attack_s") else 0.0,
                     "chain_star": area["chain_star"], "hero_mult": area["hero_mult"],
                     "cone": area["cone"], "aim": area["aim"], "behind_reach": area["behind_reach"],
                     "behind_cone": area["behind_cone"], "behind_dps": area["behind_dps"] * factor,
                     "chain_dist": area.get("chain_dist", 0.0),
                     "tiers": [(d * factor, t, c, r) for d, t, c, r in revenge_tiers(game_data, b.get("lvl", 0))]
                     if b["data"] == REVENGE_TOWER else None,
                     "x": b["x"], "y": b["y"], "mode": float(bool(b.get("attack_mode"))), "hp_data": hp_data,
                     # the game's own class (Air Sweeper, Spell Tower, Spiky Tower: defenses with no DPS; Builder's
                     # Hut: shoots but is a worker building, not a defense for defense-targeting troops)
                     "is_defense": float(str(game_data.get(b["data"]).field("BuildingClass", 0, "") if game_data.get(b["data"]) else "") == "Defense")}
            if entry["tiers"]:                     # Revenge Tower: its DPS field is unused, tier 1 does not attack
                entry["dps"] = entry["tiers"][0][0]
            if hidden:
                self.hidden.add(b["id"])
            else:
                self._threat(entry)
            self.buildings.append(entry)
        # Buildings that blow up when destroyed (Bomb Tower: 700 to ground units within 2.75 tiles, 1 s after; engine
        # check: not raised by Minus One, air units not hit). {id: (cx, cy, radius, damage, delay ticks, air, ground)}
        self.death = {}
        for b in self.buildings:
            e = game_data.get(b["data"])
            lvl = next((x.get("lvl", 0) for x in level["buildings"] if x["id"] == b["id"]), 0)
            damage = _number(e, "DieDamage", lvl) if e else 0.0
            if damage:
                self.death[b["id"]] = (b["cx"], b["cy"], _number(e, "DieDamageRadius", lvl) / 100, damage,
                                       _number(e, "DieDamageDelay", lvl) / 16.0, b["air"], b["ground"])
        self.destroyed_seen = {}                  # building id -> tick first seen destroyed
        # Buildings that push air units back (Air Sweeper: 105 deg cone, 1-15 tiles; engine check: about 3 tiles back
        # in 0.7 s, every 4 s, only inside the cone). {id: building entry}
        self.pushers = {}
        for b in self.buildings:
            e = game_data.get(b["data"])
            lvl = next((x.get("lvl", 0) for x in level["buildings"] if x["id"] == b["id"]), 0)
            if e and _number(e, "ShockwavePushStrength", lvl):
                b["range"], b["min_range"] = _number(e, "AttackRange", lvl) / 100, _number(e, "MinAttackRange", lvl) / 100
                self.pushers[b["id"]] = b
        # Buildings that release defenders when an attacker comes close (engine check): the Clan Castle (13 tiles,
        # CLAN_CASTLE_RADIUS; only units its troops can hit: air units do not pull Ice Golems; one troop every 0.32 s,
        # 1.2 tiles from it) and the Archer Town Hall (13 tiles, air or ground; 15 archers in 1.5 s, 2 tiles from it).
        # What the castle holds stays hidden (as in the game): its troop types are used only to recognise them when
        # they come out.
        self.spawners = {}
        self.residents, self.resident_types = set(), set()    # defenders out before the attacker's first unit
        self.residents_closed = False
        castle = next((b for b in self.buildings if b["data"] == CLAN_CASTLE), None)
        if castle:
            self.spawners["castle"] = {"id": castle["id"], "cx": castle["cx"], "cy": castle["cy"],
                                       "radius": clan_castle_radius(), "types": castle_troop_types(game_data, document),
                                       "units": set(), "alive": 0}
        th = next((b for b in level["buildings"] if b["data"] == TOWN_HALL), None)
        if th and ARCHER_TOWN_HALL in (th.get("building_variant") or {}).values():
            entry = next(e for e in self.buildings if e["id"] == th["id"])
            self.spawners["town hall"] = {"id": th["id"], "cx": entry["cx"], "cy": entry["cy"], "radius": 13.0,
                                          "types": {ARCHER}, "units": set(), "alive": 0}
        # The guardian: it stands at its building from the start (its unit type shows which one it is) and wakes when an
        # attacker comes within its radius.
        self.guardian = None
        home = next((b for b in level["buildings"] if b["data"] == GUARDIAN_BUILDING), None)
        if home:
            entry = next(e for e in self.buildings if e["id"] == home["id"])
            info = guardian_info(game_data, home.get("m_currentGuardians_0"))
            self.guardian = {"id": home["id"], "cx": entry["cx"], "cy": entry["cy"], "woken": False, "unit": None,
                             "start": None, **(info or {"character": None, "radius": 0.0})}
        # Defending units: what they leave when they die (Longshot's blast, a defending Ice Golem's freeze), kept for
        # as long as it acts; the Town Hall (the Smasher's boost when it falls).
        self.modifier = document.get("battleModifier")
        self.town_hall = th["id"] if th else None
        self.enemy_seen = {}                      # defending unit id -> (data, level, x, y) at the last look
        self.unit_blasts = []                     # (x, y, radius, damage, tick it hits, delay ticks)
        self.freezes = []                         # (x, y, radius, start tick, end tick)
        # Which side a spell zone belongs to (the engine does not say): what each side's army, equipment, pets,
        # buildings and traps can produce; "_DEF" zones are the defender's; a zone both can make goes to the side
        # with the nearest unit; one neither is known to make is the defender's.
        self.own_spells, self.enemy_spells = spell_sides(game_data, document)
        self._own_effect = {}
        att = document.get("attacker") or {}
        # What freezes defenses for us: our freezing spells at our levels and our troops whose death freezes (the Ice
        # Golem, zone IceGolemFreeze), {zone's spell id: (radius, ticks at the centre, ticks at the edge)}. A frozen
        # defense shows how much of its freeze is left (freeze_left).
        levels = {s_["id"]: s_.get("cnt", 0) for s_ in att.get("spell_upgrades") or []}
        self.freeze_spells = {}
        for row in (att.get("spells") or []) + (att.get("alliance_spells") or []):
            e = game_data.get(row.get("id"))
            lvl = levels.get(row.get("id"), row.get("lvl", 0)) or 0
            if e and _number(e, "FreezeTimeMS", lvl) > 0:
                self.freeze_spells[row["id"]] = (_number(e, "Radius", lvl) / 100, _number(e, "FreezeTimeMS", lvl) / 16.0,
                                                 (_number(e, "FreezeOuterTimeMS", lvl) or _number(e, "FreezeTimeMS", lvl)) / 16.0)
        for row in (att.get("units") or []) + (att.get("alliance_units") or []):
            upgraded = next((u.get("cnt", 0) for u in att.get("unit_upgrades") or [] if u.get("id") == row.get("id")), 0)
            stats = enemy_unit_stats(game_data, row.get("id"), 1 + int(row.get("lvl", upgraded) or 0))
            if stats and stats["death_freeze_zone"]:
                zone, spec = stats["death_freeze_zone"]
                self.freeze_spells[zone] = max(spec, self.freeze_spells.get(zone, spec))
        self.default_freeze = self.freeze_spells.get(26_000_005, (0.0, 375.0, 375.0))[1]
        self.freeze_radius = self.freeze_spells.get(26_000_005, (3.5, 375.0, 375.0))[0] or 3.5
        self.frozen_since = {}                    # defense id -> tick first seen frozen
        self.raged = self.raged_before = frozenset()   # defenses inside an active enemy rage zone, now and at the look before
        # Heroes whose gear has an aura that slows enemies (the King's Blizzard Axe): {hero id: radius at the gear's
        # level} (gear level -> ability level -> AuraSpell / SelfSpell level: a level-33 axe makes a 9-tile aura).
        from .abilities import _ability, _items, _level_value
        upgrades = {u["id"]: u.get("cnt", 0) for u in att.get("character_item_upgrades") or []}
        names = _name_index(game_data)["spell"]
        self.hero_aura = {}
        for e in att.get("character_item_equipped_characters") or []:
            rows = _items().get(e.get("f")) or []
            if not rows:
                continue
            gear_level = upgrades.get(e["f"], 0) + 1
            ability = _level_value(rows, "MainAbilities", gear_level)
            arows = _ability(ability) if ability else None
            if not arows:
                continue
            alvl = int(_level_value(rows, "MainAbilityLevels", gear_level) or 1)
            for spell_key, level_key in (("AuraSpell", "AuraSpellLevel"), ("SelfSpell", "SelfSpellLevel")):
                sid = names.get(_level_value(arows, spell_key, alvl))
                if sid and game_data.get(sid) and self.own_effect(sid)[0] == "own slow enemies":
                    slvl = int(_level_value(arows, level_key, alvl) or 1) - 1
                    self.hero_aura[e["s"]] = max(self.hero_aura.get(e["s"], 0.0),
                                                 _number(game_data.get(sid), "Radius", slvl) / 100)
        self.wall_tiles = {b["id"]: (b["x"], b["y"]) for b in level["buildings"] if b["data"] == WALL}
        self._walls_cache = {}                    # destroyed walls -> (layers, building layer, compartment size)
        self.spell_towers = {}                    # building id -> spell_tower() of the ones whose mode is known
        for b in level["buildings"]:
            if b["data"] == SPELL_TOWER:
                info = spell_tower(b)
                entry = next((e for e in self.buildings if e["id"] == b["id"]), None)
                if info and entry is not None:
                    self.spell_towers[b["id"]] = info
                    entry["range"] = info["trigger"]            # the token's range: how close sets it off
        self.trap_rects = {}
        for t in level.get("traps", []):
            w, h = footprint_size(game_data, t["data"])
            self.trap_rects[t["id"]] = (t["x"], t["y"], w, h)
            if not hidden_known and t["data"] != GIGA_BOMB:
                continue
            plane = "air traps" if t["data"] in AIR_TRAPS or (t.get("air_mode") is True) else "ground traps"
            self.planes[p[plane], t["x"]:t["x"] + w, t["y"]:t["y"] + h] = 1.0
        for f in level.get("heroFlags", []):
            w, h = footprint_size(game_data, f["data"])
            self.planes[p["hero flags"], f["x"]:f["x"] + w, f["y"]:f["y"] + h] = 1.0
        self.planes[p["deploy area"]] = deploy_area.astype(np.float32)
        self.buildings = self.buildings[:MAX_BUILDINGS]
        self.index = {b["id"]: i for i, b in enumerate(self.buildings)}
        self.footprints = {b["id"]: (b["x"], b["y"], *footprint_size(game_data, b["data"])) for b in level["buildings"]}
        self.walls = {b["id"] for b in level["buildings"] if b["data"] == WALL}   # never shown as frozen

    def _threat(self, b):
        """Keep this defense's part of the fire planes (summed over the ones standing in fire_planes)."""
        if b["tiers"]:
            self.fire_tiers[b["id"]] = [self.threat_discs(b, dps, targets, cut) for dps, targets, cut, _ in b["tiers"]]
        else:
            self.fire[b["id"]] = self.threat_discs(b, b["dps"], b["targets"], b["chain_cut"])
        self._fire_cache.clear()

    def threat_discs(self, b, dps, targets, cut) -> dict:
        """{fire plane: this defense's damage per second (/1000) on each tile} for one unit and for a packed army."""
        out = {}
        if not (dps and b["range"]):
            return out
        packed = dps * spread(targets, cut, b["chain_star"])
        for hits, one, many in ((b["air"], "air dps", "air dps packed"), (b["ground"], "ground dps", "ground dps packed")):
            if not hits:
                continue
            for name, value in ((one, dps), (many, packed)):
                plane = np.zeros((N, N), np.float32)
                _disc(plane, b["cx"], b["cy"], b["range"], value / 1000.0, b["aim"], b["cone"])
                if b["min_range"]:
                    _disc(plane, b["cx"], b["cy"], b["min_range"], -value / 1000.0, b["aim"], b["cone"])
                if b["behind_reach"]:              # Firecracker: up to 5 tiles past its range, behind a target
                    far = b["range"] + b["behind_reach"]
                    _disc(plane, b["cx"], b["cy"], far, b["behind_dps"] / 1000.0, b["aim"], b["cone"])
                    _disc(plane, b["cx"], b["cy"], b["range"], -b["behind_dps"] / 1000.0, b["aim"], b["cone"])
                out[name] = plane
        return out

    def freeze_ticks(self, zone, d) -> float:
        """How long one of our freezes holds a defense d tiles from its centre (measured in the engine): the centre's time less
        half the difference to the edge's x (d / radius)^2."""
        radius, centre, edge = self.freeze_spells[zone]
        return centre - (centre - edge) * min(1.0, d / radius) ** 2 / 2

    def held_at(self, x, y, env, reach=0.0):
        """(last tick, length) of the freeze of ours that holds the spot (x, y) longest, one still on its way
        included, or None. A freeze takes a building whose centre is inside its radius (engine; the edge does not
        count); reach: that much more, for a unit."""
        best = None
        for data, zx, zy, radius, first in getattr(env, "spell_log", {}).values():
            spec = self.freeze_spells.get(data)
            if spec is None:
                continue
            d = math.hypot(zx - x, zy - y)
            if d <= (radius or spec[0]) + reach:
                length = self.freeze_ticks(data, d)
                end = first + (FREEZE_DELAY if data == 26_000_005 else DEATH_FREEZE_DELAY) + length
                if end > env.tick and (best is None or end > best[0]):
                    best = (end, length)
        return best

    def freeze_left(self, identity, env) -> float:
        """Share of a frozen defense's freeze still to come (1 when it froze; at least 0.05 while still frozen), by the
        freeze of ours that holds it longest; one frozen by something else is timed like the Freeze spell."""
        since, fp = self.frozen_since.get(identity), self.footprints.get(identity)
        if since is None:
            return 0.0
        held = self.held_at(fp[0] + fp[2] / 2, fp[1] + fp[3] / 2, env) if fp else None
        if held:
            return min(1.0, max(0.05, (held[0] - env.tick) / held[1]))
        return max(0.05, 1.0 - (env.tick - since) / self.default_freeze) if self.default_freeze else 1.0

    def aura_dps(self, env, hero) -> float:
        """Damage per second (/1000) of the standing defenses inside a hero's enemy-slowing aura (the King's axe):
        what his next press would slow down. 0 for a hero without one, or not on the field."""
        radius = self.hero_aura.get(hero)
        if not radius:
            return 0.0
        visuals = getattr(env, "visuals", {})
        me = next((a for a in env._actors if a["data"] == hero and (a["hp"] or 0) > 0
                   and visuals.get(a["id"], {}).get("team", 0) == 0), None)
        if me is None:
            return 0.0
        total = 0.0
        for b in self.buildings:
            if not (b["dps"] or b["tiers"]) or b["id"] in self.hidden:
                continue
            row = env._buildings.get(b["id"]) or {}
            if row.get("maxHp") and (row.get("hp") or 0) <= 0:
                continue
            if math.hypot(b["cx"] - me["x"], b["cy"] - me["y"]) <= radius:
                total += self.dps_on(b, env, me["id"], me["max_hp"] or 0.0)
        return total / 1000

    def dps_on(self, b, env, target_id, max_hp) -> float:
        """A defense's damage per second on one unit right now: its tier (Revenge Tower), how long it has been on that
        unit (single-target Inferno), the unit's max HP (Monolith)."""
        dps = b["dps"]
        if b["tiers"]:
            tier = int((env.defense_states.get(b["id"]) or {}).get("tier") or 1)
            dps = b["tiers"][min(max(tier, 1), 4) - 1][0]
        if b["stages"]:
            since = getattr(env, "beam_since", {}).get((b["id"], target_id))
            if since is not None:
                held = env.tick - since
                dps = next(d for d, t in reversed(b["stages"]) if held >= t)
        if b["percent_per_s"] and max_hp:
            dps += b["percent_per_s"] * max_hp
        return dps * self.rage(b["id"])

    def note_rage(self, env):
        """Which defenses stand inside an active enemy rage zone right now (called with every observation)."""
        zones = [(s["x"], s["y"], s["radius"] or 5.0) for s in getattr(env, "_spells", ())
                 if self.enemy_zone(s["data"]) == "enemy rage" and self.is_enemy(s, env)]
        self.raged_before = self.raged
        self.raged = frozenset(b["id"] for b in self.buildings if b["range"]
                               and any(math.hypot(b["cx"] - x, b["cy"] - y) <= r for x, y, r in zones)) if zones else frozenset()

    def rage(self, identity) -> float:
        return RAGE_BOOST if identity in self.raged else 1.0

    def fire_planes(self, hp: dict, defense_states: dict) -> dict:
        """The fire planes from the defenses still standing (hidden teslas once revealed; Revenge Tower by its tier)."""
        dead = frozenset(i for i in (*self.fire, *self.fire_tiers) if hp.get(i, 1.0) == 0 or i in self.hidden)
        tiers = tuple((i, min(max(int((defense_states.get(i) or {}).get("tier") or 1), 1), 4)) for i in self.fire_tiers)
        key = (dead, tiers)
        if key not in self._fire_cache:
            out = {name: np.zeros((N, N), np.float32) for name in FIRE_PLANES}
            parts = [d for i, d in self.fire.items() if i not in dead]
            parts += [self.fire_tiers[i][t - 1] for i, t in tiers if i not in dead]
            for discs in parts:
                for name, plane in discs.items():
                    out[name] += plane
            if len(self._fire_cache) > 64:
                self._fire_cache.clear()
            self._fire_cache[key] = out
        return self._fire_cache[key]

    def blast(self, data_id):
        """(cast by the defense side, ticks from landing to hit) of a spell zone. The defense's are the effects of
        its buildings and troops: Cake Thrower explosions (hit 2 s after landing), Debris Explosions (0.8 s), tower hit
        effects, Spell Tower spells, *_DEF effects."""
        if data_id not in self._blast:
            name = self.game_data.name(data_id)
            enemy = any(k in name for k in ("_DEF", "Spell Tower", "Hit Spell", "CakeThrower", "Debris Explosion",
                                            "Seasonal_Defense")) and not name.startswith("Fireball")
            e = self.game_data.get(data_id)
            delay = _number(e, "DeployTimeMS", 0) if e else 0.0
            self._blast[data_id] = (enemy, delay / 16.0)
        return self._blast[data_id]

    def note_hp(self, env):
        """Keep each unit's HP at each observation for its net HP loss rate."""
        tick = getattr(env, "tick", 0)
        if getattr(self, "_hp_tick", None) == tick:
            return
        self._hp_tick = tick
        hist = self.__dict__.setdefault("_hp_hist", {})
        alive = set()
        for a in env._actors:
            if a["hp"] is None or a["hp"] <= 0:
                continue
            alive.add(a["id"])
            rows = hist.setdefault(a["id"], [])
            rows.append((tick, a["hp"]))
            while rows and rows[0][0] < tick - 250:
                rows.pop(0)
        for ident in list(hist):
            if ident not in alive:
                del hist[ident]

    def hp_rate(self, ident, tick, hp, max_hp) -> float:
        """Net HP lost per second over about the last second, as a share of max HP (healing counts against it):
        against the latest sample at least half a second old, else the oldest one kept."""
        rows = getattr(self, "_hp_hist", {}).get(ident) or []
        old = [r for r in rows if r[0] <= tick - 31]
        then = old[-1] if old else (rows[0] if rows and rows[0][0] < tick else None)
        if then is None or not max_hp:
            return 0.0
        return (then[1] - hp) / max_hp / ((tick - then[0]) / 62.5)

    def note_units(self, env):
        """Mark the defenders that came out of the castle / Town Hall (call every observation). A known type goes to the nearest
        spawner that releases it; an unknown one to the castle when it first shows within 2.5 tiles of it."""
        self.note_guardian(env)
        if not self.spawners:
            return
        visuals = getattr(env, "visuals", {})
        defenders = [a for a in env._actors
                     if visuals.get(a["id"], {}).get("team") == 1 and 4_000_000 <= a["data"] < 4_001_000]
        if not self.residents_closed:          # before the attacker's first unit: builders, guardians come out alone
            self.residents |= {a["id"] for a in defenders}
            self.resident_types |= {a["data"] for a in defenders}
            if any(visuals.get(a["id"], {}).get("team") == 0 for a in env._actors):
                self.residents_closed = True
            return
        seen = set()
        for a in defenders:
            if a["id"] in self.residents:
                continue
            seen.add(a["id"])
            if any(a["id"] in sp["units"] for sp in self.spawners.values()):
                continue
            near = sorted(self.spawners.values(), key=lambda sp: math.hypot(a["x"] - sp["cx"], a["y"] - sp["cy"]))
            pick = next((sp for sp in near if a["data"] in sp["types"]), None)
            castle = self.spawners.get("castle")
            if pick is None and castle and a["data"] not in self.resident_types \
                    and math.hypot(a["x"] - castle["cx"], a["y"] - castle["cy"]) <= 2.5:
                pick = castle
                castle["types"].add(a["data"])
            if pick is not None:
                pick["units"].add(a["id"])
        for sp in self.spawners.values():
            sp["alive"] = len(sp["units"] & seen)

    def distance_planes(self, hp: dict) -> tuple:
        """(walking distance with walls as obstacles, straight-line distance) from each tile to the nearest standing
        building (not walls; hidden teslas once revealed), in tiles. Ground troops that hit any building go for the
        nearest one by walking (engine check, 56/60 first targets); in a Heroic Torch aura walls do not stop them,
        so the straight line is what counts there (the "own walk through walls" plane shows where)."""
        gone = frozenset(i for i, f in hp.items() if f == 0)
        key = (gone, frozenset(self.hidden))
        cache = self.__dict__.setdefault("_dist_cache", {})
        if key not in cache:
            targets = np.zeros((N, N), bool)
            rects = []
            for b in self.buildings:
                if b["id"] in gone or b["id"] in self.hidden:
                    continue
                x, y, w, h = self.footprints[b["id"]]
                targets[x:x + w, y:y + h] = True
                rects.append((x, y, w, h))
            walls = np.zeros((N, N), bool)
            for i, (x, y) in self.wall_tiles.items():
                if i not in gone:
                    walls[x, y] = True
            if len(cache) > 64:
                cache.clear()
            cache[key] = (walk_distance(targets, walls), straight_distance(rects))
        return cache[key]

    def wall_state(self, destroyed: frozenset):
        """(layers plane, {building id: (wall layers to it, buildings in its compartment)}) with these walls gone."""
        if destroyed not in self._walls_cache:
            standing = {xy for i, xy in self.wall_tiles.items() if i not in destroyed}
            layers, region = wall_layers(standing)
            centre = {b["id"]: (min(N - 1, int(b["cx"])), min(N - 1, int(b["cy"]))) for b in self.buildings}
            count = {}
            for xy in centre.values():
                count[region[xy]] = count.get(region[xy], 0) + 1
            per = {i: (int(layers[xy]), count[region[xy]]) for i, xy in centre.items()}
            if len(self._walls_cache) > 64:
                self._walls_cache.clear()
            self._walls_cache[destroyed] = (np.minimum(layers, 8).astype(np.float32), per)
        return self._walls_cache[destroyed]

    def note_guardian(self, env):
        """Find the guardian unit (and, unknown choice, its type) and mark it woken: an attacker came within its
        radius, or it left its spot."""
        g = self.guardian
        if g is None or g["woken"]:
            return
        visuals = getattr(env, "visuals", {})
        if g["unit"] is None:
            for a in env._actors:
                if visuals.get(a["id"], {}).get("team") == 1 and math.hypot(a["x"] - g["cx"], a["y"] - g["cy"]) <= 2.0:
                    info = guardian_info(self.game_data, character=a["data"])
                    if info and (g["character"] in (None, info["character"])):
                        g.update(info, unit=a["id"], start=(a["x"], a["y"]))
                        break
        for a in env._actors:
            team = visuals.get(a["id"], {}).get("team")
            if team == 0 and g["radius"] and math.hypot(a["x"] - g["cx"], a["y"] - g["cy"]) <= g["radius"]:
                g["woken"] = True
            elif a["id"] == g["unit"] and g["start"] and math.hypot(a["x"] - g["start"][0], a["y"] - g["start"][1]) > 0.5:
                g["woken"] = True

    def spawn_scalars(self) -> list[float]:
        """Per spawner (castle, Town Hall): released yet, how many of its defenders are still alive (in tens)."""
        out = []
        for name in SPAWNERS:
            sp = self.spawners.get(name)
            out += [float(bool(sp and sp["units"])), sp["alive"] / 10 if sp else 0.0]
        out.append(float(bool(self.guardian and self.guardian["woken"])))
        return out

    def is_enemy(self, zone, env) -> bool:
        data = zone["data"]
        if "_DEF" in self.game_data.name(data):
            return True
        own, enemy = data in self.own_spells, data in self.enemy_spells
        if own != enemy:
            return enemy
        if own and enemy:                      # both can make it (a King's Blizzard Axe on either side)
            visuals = getattr(env, "visuals", {})
            near = min(((math.hypot(a["x"] - zone["x"], a["y"] - zone["y"]), visuals.get(a["id"], {}).get("team"))
                        for a in env._actors if visuals.get(a["id"], {}).get("team") in (0, 1)), default=None)
            return near is not None and near[1] == 1
        return True

    def own_effect(self, data_id):
        """(plane, ticks it lasts) for the attacker's zones that act like hero gear (from the spell data):
        NoClipping -> walk through walls (Heroic Torch), healing (Healing Tome), freezing / slowing enemies
        (Blizzard Axe), DestroyWalls (Earthquake Boots); None for the rest."""
        if data_id not in self._own_effect:
            e = self.game_data.get(data_id)
            plane = None
            if e:
                f = lambda k: str(e.field(k, 0, "") or "")
                if f("NoClipping").upper() == "TRUE":
                    plane = "own walk through walls"
                elif f("DestroyWalls").upper() == "TRUE":
                    plane = "own break walls"
                elif _number(e, "FreezePercent", 0) > 0:
                    plane = "own slow enemies"
                elif _number(e, "Damage", 0) < 0:
                    plane = "own heal"
            hits, every = (_number(e, "NumberOfHits", 0), _number(e, "TimeBetweenHitsMS", 0)) if e else (0, 0)
            self._own_effect[data_id] = (plane, hits * every / 16.0)
        return self._own_effect[data_id]

    def enemy_zone(self, data_id):
        """The dynamic plane of a defense zone that lasts: Spell Tower Rage / Poison / Invisibility; other rages (the
        Smasher's when it dies: defenders +60% damage, 5-6 tiles, about 17 s) and freezes (a defending Ice Golem's);
        None for the rest (blasts)."""
        name = self.game_data.name(data_id)
        if "Spell Tower" in name:
            return next((plane for key, plane in ENEMY_ZONES.items() if key in name), None)
        e = self.game_data.get(data_id)
        if e and (_number(e, "DamageBoostPercent", 0) > 0 or _number(e, "BuildingDamageBoostPercent", 0) > 0):
            return "enemy rage"
        if e and _number(e, "FreezeTimeMS", 0) > 0:
            return "enemy freeze"
        return None

    def note_enemy_deaths(self, env, alive: dict):
        """alive: {id: (data, level, x, y)} of the defending units now. The ones gone since the last look died:
        keep their death blast until it hits and their death freeze while it lasts."""
        for ident, (data, level, x, y) in self.enemy_seen.items():
            if ident in alive:
                continue
            st = enemy_unit_stats(self.game_data, data, level, self.modifier)
            if not st:
                continue
            if st["death_damage"] and st["death_radius"]:
                self.unit_blasts.append((x, y, st["death_radius"], st["death_damage"], env.tick + st["death_delay"],
                                         st["death_delay"]))
            if st["death_freeze"]:
                radius, ticks = st["death_freeze"]
                self.freezes.append((x, y, radius, env.tick, env.tick + ticks))
        self.enemy_seen = alive
        self.unit_blasts = [b for b in self.unit_blasts if b[4] >= env.tick]
        self.freezes = [f for f in self.freezes if f[4] > env.tick]

    def reveal(self, identity):
        """A hidden tesla showed itself: add it to the occupancy and threat planes and the building tokens."""
        if identity not in self.hidden:
            return
        self.hidden.discard(identity)
        self.revealed.add(identity)
        b = self.buildings[self.index[identity]] if identity in self.index else None
        if b is not None:
            self.planes[b["group"], b["x"]:b["x"] + b["w"], b["y"]:b["y"] + b["h"]] = 1.0
            self._threat(b)


def target_offset(static, where: dict, x: float, y: float, target) -> tuple:
    """(dx, dy, distance) / 10 from a unit to its target: a building's centre (distance to its edge) or a unit's
    spot; zeros without a target."""
    fp = static.footprints.get(target)
    if fp:
        bx, by, w, h = fp
        dist = math.hypot(max(bx - x, 0.0, x - (bx + w)), max(by - y, 0.0, y - (by + h)))
        return ((bx + w / 2 - x) / 10, (by + h / 2 - y) / 10, dist / 10)
    if target in where:
        tx, ty = where[target]
        return ((tx - x) / 10, (ty - y) / 10, math.hypot(tx - x, ty - y) / 10)
    return (0.0, 0.0, 0.0)


def encode(env, static: Static, scalars: np.ndarray) -> dict:
    """Observation dict from a ClashEnv (observe_combat=True recommended) and the battle's Static."""
    dyn = np.zeros((len(DYNAMIC_PLANES), N, N), np.float32)
    d = {name: i for i, name in enumerate(DYNAMIC_PLANES)}
    if static.hidden:                          # a hidden tesla reveals itself by shooting or by losing HP
        shooting = {beam.get("source") for beam in env.beams}
        for identity in list(static.hidden):
            row = env._buildings.get(identity) or {}
            if identity in shooting or (row.get("maxHp") and (row.get("hp") or 0) < row["maxHp"]):
                static.reveal(identity)
    hp, full_hp = {}, {}
    for identity, row in env._buildings.items():
        fp = static.footprints.get(identity)
        if not fp or not row.get("maxHp") or identity in static.hidden:
            continue
        x, y, w, h = fp
        frac = (row["hp"] or 0) / row["maxHp"]
        hp[identity], full_hp[identity] = frac, row["maxHp"]
        dyn[d["building hp"], x:x + w, y:y + h] = frac
        if identity in static.walls:           # walls have no token: their HP left (it differs by level) on the map
            dyn[d["wall hp"], x:x + w, y:y + h] = (row["hp"] or 0) / 10000
        if frac == 0:
            dyn[d["destroyed"], x:x + w, y:y + h] = 1.0
    for name, plane in static.fire_planes(hp, env.defense_states).items():
        dyn[d[name]] = plane
    static.note_rage(env)
    for i in static.raged:                     # an enraged defense's share of the fire planes: +60%
        if hp.get(i, 1.0) > 0 and i not in static.hidden:
            tier = min(max(int((env.defense_states.get(i) or {}).get("tier") or 1), 1), 4)
            for name, plane in (static.fire_tiers[i][tier - 1] if i in static.fire_tiers else static.fire.get(i, {})).items():
                dyn[d[name]] += (RAGE_BOOST - 1.0) * plane
    walk, straight = static.distance_planes(hp)
    dyn[d["walk distance"]] = np.minimum(walk, 40.0) / 10       # tiles / 10, at most 40 tiles
    dyn[d["straight distance"]] = np.minimum(straight, 40.0) / 10
    # Death blasts: where a building still standing (or destroyed a moment ago) will hit when it goes; one that is
    # about to go off also shows in "enemy blasts" with the time left (1 when destroyed, near 0 just before).
    for identity, (cx, cy, radius, damage, delay, _air, _ground) in static.death.items():
        if identity in static.hidden:
            continue
        gone = hp.get(identity, 1.0) == 0
        if gone:
            first = static.destroyed_seen.setdefault(identity, env.tick)
            if env.tick - first > delay:
                continue
            _disc(dyn[d["enemy blasts"]], cx, cy, radius, max(1.0 - (env.tick - first) / delay if delay else 1.0, 0.05),
                  soonest=True)
        _disc(dyn[d["death blasts"]], cx, cy, radius, damage / 1000)
    for identity, state in env.defense_states.items():
        if state["frozen"]:
            static.frozen_since.setdefault(identity, env.tick)
        else:
            static.frozen_since.pop(identity, None)
        fp = static.footprints.get(identity)
        if fp and state["frozen"] and identity not in static.hidden and identity not in static.walls:
            x, y, w, h = fp                    # how much of the freeze is left (re-freeze just as it ends)
            dyn[d["frozen defenses"], x:x + w, y:y + h] = static.freeze_left(identity, env)
        rect = static.trap_rects.get(identity)
        if rect and state.get("spent"):
            x, y, w, h = rect
            dyn[d["triggered traps"], x:x + w, y:y + h] = 1.0
    beam_count = {}
    for beam in env.beams:
        beam_count[beam["target"]] = beam_count.get(beam["target"], 0) + 1
        tx, ty = int(beam["x"]), int(beam["y"])
        if 0 <= tx < N and 0 <= ty < N:
            dyn[d["beam targets"], tx, ty] += 1.0
    units = np.zeros((MAX_UNITS, UNIT_FEATURES), np.float32)
    count = 0
    own = []                                   # (x, y, airborne, hp) of the attacker's live units: who each defense threatens
    live = []                                  # (token row, team, x, y, airborne) of live units, for their threat inputs
    enemies = []                               # (x, y, stats, dps now) of the defending units that fight
    alive_enemy = {}
    th_down = static.town_hall is not None and hp.get(static.town_hall, 1.0) == 0
    static.note_hp(env)
    where = {a["id"]: (a["x"], a["y"]) for a in env._actors}
    for a in env._actors:
        if a["hp"] is not None and a["hp"] <= 0:
            continue
        visual = env.visuals.get(a["id"], {})
        team = visual.get("team", 0 if a["id"] >= 501000010 else 1)
        airborne = visual.get("airborne", False)
        tx, ty = int(a["x"]), int(a["y"])
        if team == 0:
            own.append((a["x"], a["y"], bool(airborne), a["hp"] or 0.0))
        if 0 <= tx < N and 0 <= ty < N:
            if team == 0:
                plane = "own heroes" if 28000000 <= a["data"] < 28000020 else "own air" if airborne else "own ground"
            else:
                plane = "enemy units"
            dyn[d[plane], tx, ty] += 1.0
        if count < MAX_UNITS:
            frac = a["hp"] / a["max_hp"] if a["hp"] is not None and a["max_hp"] else 1.0
            target = visual.get("target", -1)
            units[count, :8] = (unit_vocab(a["data"]), team, a["x"] / N, a["y"] / N, frac, float(airborne),
                                float(target in static.index), float(beam_count.get(a["id"], 0)))
            live.append((count, team, a["x"], a["y"], bool(airborne), a["id"], a["max_hp"] or 0.0))
            on_wall = team == 0 and target in static.walls          # stuck on a wall (Heroic Torch / Earthquake Boots)
            units[count, 23:25] = (float(on_wall), static.hp_rate(a["id"], getattr(env, "tick", 0), a["hp"] or 0.0,
                                                                 a["max_hp"]))
            if team == 0:                      # where its target is (building, wall or enemy unit) and how far
                units[count, 25:28] = target_offset(static, where, a["x"], a["y"], target)
            if on_wall and 0 <= tx < N and 0 <= ty < N:
                dyn[d["own units on walls"], tx, ty] += 1.0
        if team == 1:
            level = visual.get("level") or 1
            st = enemy_unit_stats(static.game_data, a["data"], level, static.modifier)
            alive_enemy[a["id"]] = (a["data"], level, a["x"], a["y"])
            if st:
                boosted = th_down and st["home_boost"] > 1
                dps = st["dps"] * (st["home_boost"] if boosted else 1.0)
                enemies.append((a["x"], a["y"], st, dps))
                if count < MAX_UNITS:
                    freeze, rage = st["death_freeze"], st["death_rage"]
                    units[count, 11:23] = (dps / 1000, st["range"] / 10, float(st["air"]), float(st["ground"]),
                                         st["splash"] / 5, float(st["penetrate"]), st["pushback"], float(boosted),
                                         st["death_damage"] / 1000, st["death_radius"] / 5,
                                         freeze[0] / 10 if freeze else 0.0, rage[0] / 10 if rage else 0.0)
        if count < MAX_UNITS:
            count += 1
    # Defending units: their reach (air / ground, moving with them), what they leave when they die.
    static.note_enemy_deaths(env, alive_enemy)
    for x, y, st, dps in enemies:
        if dps and st["range"]:
            if st["air"]:
                _disc(dyn[d["enemy unit air fire"]], x, y, st["range"], dps / 1000)
            if st["ground"]:
                _disc(dyn[d["enemy unit ground fire"]], x, y, st["range"], dps / 1000)
        if st["death_damage"] and st["death_radius"]:
            _disc(dyn[d["death blasts"]], x, y, st["death_radius"], st["death_damage"] / 1000)
        if st["death_freeze"]:
            _disc(dyn[d["enemy death freeze"]], x, y, st["death_freeze"][0], 1.0, stack=False)
    for x, y, radius, damage, hit, delay in static.unit_blasts:
        _disc(dyn[d["death blasts"]], x, y, radius, damage / 1000)
        _disc(dyn[d["enemy blasts"]], x, y, radius, max((hit - env.tick) / delay if delay else 1.0, 0.05), soonest=True)
    for x, y, radius, start, end in static.freezes:   # attackers caught in it stay frozen: the time left
        _disc(dyn[d["enemy freeze"]], x, y, radius, max((end - env.tick) / (end - start), 0.05), stack=False)
    # Threat around each live unit (when to use an ability, e.g. the King's): for the attacker's units, the defenses
    # and defending units whose range covers it and their total damage; for every unit, the other side's units
    # within 4 tiles.
    if live:
        rows, teams, ux, uy, uair = (np.array(c) for c in list(zip(*live))[:5])
        for k, (row, team, x, y, air, ident, max_hp) in enumerate(live):
            near = int(((teams != team) & (np.hypot(ux - x, uy - y) <= 4.0)).sum())
            n_cover = dps_cover = 0.0
            if team == 0:
                for b in static.buildings:
                    if (b["dps"] or b["tiers"]) and b["id"] not in static.hidden and hp.get(b["id"], 1.0) > 0 \
                            and (b["air"] if air else b["ground"]) \
                            and b["min_range"] <= math.hypot(b["cx"] - x, b["cy"] - y) <= b["range"] \
                            and (not b["cone"] or in_cone(x - b["cx"], y - b["cy"], b["aim"], b["cone"])):
                        dps = static.dps_on(b, env, ident, max_hp)
                        if dps:
                            n_cover += 1
                            dps_cover += dps
                for ex, ey, st, dps in enemies:
                    if dps and (st["air"] if air else st["ground"]) and math.hypot(ex - x, ey - y) <= st["range"]:
                        n_cover += 1
                        dps_cover += dps
            units[row, 8:11] = (n_cover / 10, dps_cover / 1000, near / 10)
    # Where the attacker deployed last (the most recent 1.0, then 1/2, 1/3 ...).
    for k, (x, y) in enumerate(reversed(getattr(env, "recent_deploys", [])[-8:])):
        tx, ty = int(x), int(y)
        if 0 <= tx < N and 0 <= ty < N:
            dyn[d["recent deploys"], tx, ty] = max(dyn[d["recent deploys"], tx, ty], 1.0 / (k + 1))
    # The attacker's fallen heroes, where they fell: Revive is cast there. The engine drops them from the unit list and
    # ClashEnv keeps their last spot.
    fallen = env.fallen_heroes() if hasattr(env, "fallen_heroes") else {}
    for identity, (data, x, y) in fallen.items():
        tx, ty = int(x), int(y)
        if 0 <= tx < N and 0 <= ty < N:
            dyn[d["fallen heroes"], tx, ty] = 1.0
        if count < MAX_UNITS:
            units[count, :8] = (unit_vocab(data), 0, x / N, y / N, 0.0, 0.0, 0.0, 0.0)    # 0 HP: fallen
            count += 1
    # Spell Towers still standing: where their spell would land (Rage: defenses inside +60%; Invisibility: buildings
    # inside hidden; Poison: cast on units that come this close).
    for identity, info in static.spell_towers.items():
        if hp.get(identity, 1.0) == 0 or identity in static.hidden:
            continue
        b = static.buildings[static.index[identity]] if identity in static.index else None
        if b is None:
            continue
        if info["kind"] == "rage":
            _disc(dyn[d["rage tower area"]], b["cx"], b["cy"], info["radius"], info["boost"] or 1.0, stack=False)
        elif info["kind"] == "invisibility":
            _disc(dyn[d["invisibility tower area"]], b["cx"], b["cy"], info["radius"], 1.0, stack=False)
        elif info["kind"] == "poison":
            _disc(dyn[d["poison tower reach"]], b["cx"], b["cy"], info["trigger"], 1.0, stack=False)
    for name in SPAWNERS:                      # where an attacker pulls the castle troops / Town Hall archers
        sp = static.spawners.get(name)
        if sp and not sp["units"] and hp.get(sp["id"], 1.0) > 0:
            _disc(dyn[d[f"{name} trigger area"]], sp["cx"], sp["cy"], sp["radius"], 1.0)
    # Walls: how many wall tiles a ground unit must break to reach each tile (recomputed as walls fall).
    gone = frozenset(i for i in static.wall_tiles if hp.get(i, 1.0) == 0)
    wall_plane, wall_per = static.wall_state(gone)
    dyn[d["wall layers"]] = wall_plane / 4
    g = static.guardian                        # where an attacker wakes the guardian (until it is woken)
    if g and not g["woken"] and g["radius"]:
        _disc(dyn[d["guardian wake area"]], g["cx"], g["cy"], g["radius"], 1.0)
    for identity, b in static.pushers.items():    # Air Sweepers still standing: where air units get pushed back
        if hp.get(identity, 1.0) == 0 or identity in static.hidden:
            continue
        _disc(dyn[d["air push"]], b["cx"], b["cy"], b["range"], 1.0, b["aim"], b["cone"], stack=False, inner=b["min_range"])
    for spell in env._spells:
        delay = static.blast(spell["data"])[1]
        if not static.is_enemy(spell, env):    # the attacker's own spells, by group
            group = SPELL_GROUP_OF.get(spell["data"], len(SPELL_GROUPS))
            effect = static.own_effect(spell["data"])[0] if group == len(SPELL_GROUPS) else None
            if effect:                         # hero gear zones while they last (time left: the hero's scalars;
                # the zone's level, and so its length, is not in the spell frames)
                _disc(dyn[d[effect]], spell["x"], spell["y"], spell["radius"] or 3.0, 1.0, stack=False)
            else:
                _disc(dyn[d[SPELL_GROUP_NAMES[group]]], spell["x"], spell["y"], spell["radius"] or 3.0, 1.0)
            continue
        zone = static.enemy_zone(spell["data"])
        if zone:                               # a Spell Tower's Rage / Poison / Invisibility: the share of its time left
            seen = getattr(env, "spell_log", {}).get(spell["id"])
            left = max(0.05, 1.0 - (env.tick - seen[4]) / ZONE_TICKS[zone]) if seen and zone in ZONE_TICKS else 1.0
            _disc(dyn[d[zone]], spell["x"], spell["y"], spell["radius"] or 3.0, left, stack=False)
            continue
        # The defense's blasts and how much of the wait before they hit is left (1 on landing, near 0 just before):
        # reacting to a landed Cake (a Totem, a hero ability) is very time sensitive.
        first = static.spell_seen.setdefault(spell["id"], env.tick)
        left = max(0.0, 1.0 - (env.tick - first) / delay) if delay else 1.0
        _disc(dyn[d["enemy blasts"]], spell["x"], spell["y"], spell["radius"] or 1.0, max(left, 0.05), soonest=True)
    for t0, fx, fy in getattr(env, "own_freezes", ()):     # our Freezes until they end (see FREEZE_SHOW_TICKS)
        left = 1.0 - (env.tick - t0) / FREEZE_SHOW_TICKS
        if left > 0:
            _disc(dyn[d["own freezes"]], fx, fy, static.freeze_radius, left, stack=False)
    buildings = np.zeros((MAX_BUILDINGS, BUILDING_FEATURES), np.float32)
    buildings_mask = np.zeros(MAX_BUILDINGS, np.int8)
    ox, oy, oair, ohp = (np.array(c, np.float32) for c in zip(*own)) if own else (np.zeros(0, np.float32),) * 4
    for i, b in enumerate(static.buildings):
        if b["id"] in static.hidden:
            continue                           # unknown hidden tesla: no token until it reveals itself
        buildings_mask[i] = 1
        state = env.defense_states.get(b["id"], {})
        frac = hp.get(b["id"], 1.0)
        # Revenge Tower: damage by tier (it rises with destroyed buildings); the engine reports the tier.
        dps, targets, cut = b["dps"], b["targets"], b["chain_cut"]
        if b["tiers"]:
            tier = int(state.get("tier") or 1)
            dps, targets, cut, reach = b["tiers"][min(max(tier, 1), 4) - 1]
        else:
            reach = b["chain_dist"]
        rage = static.rage(b["id"])
        dps *= rage
        # What this defense can hit right now: the attacker's units inside its range (air/ground as it targets).
        n_in = hp_in = 0.0
        if dps and frac > 0 and len(ox):
            dist = np.hypot(ox - b["cx"], oy - b["cy"])
            can = np.where(oair > 0, b["air"], b["ground"]).astype(bool)
            inside = can & (dist <= b["range"]) & (dist >= b["min_range"])
            if b["cone"]:
                inside &= in_cone(ox - b["cx"], oy - b["cy"], b["aim"], b["cone"])
            n_in, hp_in = float(inside.sum()), float(ohp[inside].sum())
        hit = min(targets, max(1.0, n_in))                                    # targets it can hit right now
        if reach and n_in and targets > 1:     # a chain / bounce jumps only within `reach` of its first target: the
            # nearest unit it can hit (as defenses pick), and how many it can hit within reach of that one
            k = int(np.argmin(np.where(inside, dist, np.inf)))
            near = can & (np.hypot(ox - ox[k], oy - oy[k]) <= reach)
            hit = min(targets, float(near.sum()))
        effective = dps * spread(hit, cut, b["chain_star"]) if n_in else dps   # bounced or chained hits are weaker
        if b["stages"]:                        # single-target Inferno: how far it has ramped on its current target
            held = [env.tick - t for (src, _), t in getattr(env, "beam_since", {}).items() if src == b["id"]]
            if held:
                effective = rage * next(d for d, t in reversed(b["stages"]) if max(held) >= t)
        buildings[i] = (building_vocab(b["data"]), b["group"], b["cx"] / N, b["cy"] / N, b["w"] / 4, b["h"] / 4,
                        frac, float(frac == 0), dps / 1000 * b["air"], dps / 1000 * b["ground"],
                        b["range"] / 20, b["mode"], float(state.get("frozen", False)),
                        b["splash"] / 3, targets / 6, n_in / 20, hp_in / 100000,
                        b["percent_hp"], b["reflect"] * 10, effective / 1000, cut,
                        b["hero_mult"] - 1,
                        # facing defenses: the direction they face and the cone they cover (0 for all-round)
                        math.cos(math.radians(b["aim"])) if b["cone"] else 0.0,
                        math.sin(math.radians(b["aim"])) if b["cone"] else 0.0, b["cone"] / 360,
                        # a second hit in a cone behind the target (Firecracker): reach, cone, damage per second
                        b["behind_reach"] / 5, b["behind_cone"] / 360, b["behind_dps"] * rage / 1000,
                        # walls: layers to break to reach it, buildings sharing its compartment
                        min(wall_per.get(b["id"], (0, 1))[0], 8) / 4, wall_per.get(b["id"], (0, 1))[1] / 20,
                        # Inferno single target: its damage per second once fully ramped up
                        b["ramp"] * rage / 1000,
                        # its full HP (with the share left, how much there still is to break: levels differ)
                        (full_hp.get(b["id"]) or b["hp_data"]) / 10000,   # data until the engine has it (hidden teslas: tick 85)
                        b["is_defense"])
    return {
        "planes": np.concatenate([static.planes, dyn]),
        "buildings": buildings, "buildings_mask": buildings_mask,
        "units": units, "units_mask": (np.arange(MAX_UNITS) < count).astype(np.int8),
        "scalars": scalars.astype(np.float32),
    }
