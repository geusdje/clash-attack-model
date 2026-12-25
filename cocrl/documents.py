"""Build and inspect native battle documents, the only input the engine reads.

A native document is the game's own JSON for a battle:

    level      defending village: buildings / traps / heroFlags ... (each with data, id, lvl, x, y)
    attacker   attacking player: units, unit_upgrades, spells, heroes ...
    defender   defending player: town hall level, hero levels ...
    calendar   active events          (required by the engine)
    globals    global game parameters (required by the engine)
    end_tick   last tick to simulate
    timestamp  the battle's random seed (see with_seed)
    cmd        the attacker's commands: {"ct": type, "c": {"base": {"t": tick}, "d": id, "x": .., "y": ..}}

Everything else (a layout, an army) is grafted onto a base document that supplies calendar, globals and the players'
skeletons.
"""

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

from .constants import (ACTION_TYPES, CASTLE_DATA, SETUP_TYPES, CHARACTER, HERO, MAX_DOCUMENT_TICKS, MAX_TICKS, SPELL, TOWN_HALL, category)

REQUIRED = ("level", "attacker", "defender", "calendar", "globals", "end_tick", "cmd")


def load(path, *, strip_modifier: bool = False) -> dict:
    """Read a document. Accepts UTF-8 with or without BOM. strip_modifier=True removes its battleModifier."""
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return strip_battle_modifier(doc) if strip_modifier else doc


def strip_battle_modifier(doc: dict) -> dict:
    """Remove battleModifier from doc (in place) and return doc.

    92000001 is "Minus One" (Legend League I): defending buildings x1.25 damage, defending heroes and guardians x1.25
    damage and HP, attacking heroes x0.8.
"""
    doc.pop("battleModifier", None)
    return doc


def problems(doc: dict) -> list[str]:
    """Reasons the engine would refuse this document, or [] if it looks complete."""
    found = [f"missing '{key}'" for key in REQUIRED if key not in doc]
    if not found:
        if not isinstance(doc["cmd"], list):
            found.append("'cmd' must be a list")
        if type(doc["end_tick"]) is not int or not 0 <= doc["end_tick"] <= MAX_DOCUMENT_TICKS:
            found.append(f"'end_tick' must be an integer in 0..{MAX_DOCUMENT_TICKS}")
        globals_ = doc["globals"]
        for key in ("Village1", "Village2", "RegionalRules", "MinVersion", "KillSwitches", "Globals"):
            if key not in globals_:
                found.append(f"globals.{key} missing")
        buildings = doc["level"].get("buildings", [])
        missing_level = [b.get("id") for b in buildings if type(b.get("lvl")) is not int]
        if missing_level:
            found.append(f"{len(missing_level)} buildings have no integer 'lvl'")
        if sum(1 for b in buildings if b.get("data") == TOWN_HALL) != 1:
            found.append("the village needs exactly one Town Hall")
    return found


def actions(doc: dict) -> list[dict]:
    """The attacker's decisions in tick order (deployments, spells, heroes, abilities)."""
    rows = [c for c in doc.get("cmd", []) if c.get("ct") in ACTION_TYPES]
    return sorted(rows, key=command_tick)


def command_tick(command: dict) -> int:
    payload = command.get("c", {})
    base = payload.get("base")
    return int(base["t"]) if isinstance(base, dict) else int(payload.get("t", 0))


@dataclass
class Army:
    """Attacking army. Levels are zero-based native indices, like 'lvl' in the JSON.

    units / spells / sieges: {data_id: (level_index, count)}       the attacker's own army
    heroes: {data_id: level_index}
    castle_units / castle_spells / castle_sieges: {data_id: (level_index, count)}   Clan Castle contents
        (attacker.friendly_alliance_units, else alliance_units). Castle troops ride inside a castle siege machine.
    castle: True if the Clan Castle card is available: castle troops and no castle siege machine.

    Only one siege machine can be used per battle, own or from the castle (see ClashEnv.deploy).
"""

    units: dict[int, tuple[int, int]] = field(default_factory=dict)
    spells: dict[int, tuple[int, int]] = field(default_factory=dict)
    sieges: dict[int, tuple[int, int]] = field(default_factory=dict)
    heroes: dict[int, int] = field(default_factory=dict)
    castle: bool = False
    castle_units: dict[int, tuple[int, int]] = field(default_factory=dict)
    castle_spells: dict[int, tuple[int, int]] = field(default_factory=dict)
    castle_sieges: dict[int, tuple[int, int]] = field(default_factory=dict)

    def counts(self) -> dict[int, int]:
        """Own inventory at the start of the battle: data_id -> number available."""
        inventory = {i: n for group in (self.units, self.spells, self.sieges) for i, (_, n) in group.items() if n > 0}
        inventory.update({hero: 1 for hero in self.heroes})
        if self.castle:
            inventory[CASTLE_DATA] = 1
        return inventory

    def castle_counts(self) -> dict[int, int]:
        """Clan Castle items deployed one by one: castle spells and castle siege machines."""
        return {i: n for group in (self.castle_spells, self.castle_sieges) for i, (_, n) in group.items() if n > 0}

    def siege_ids(self) -> set[int]:
        return set(self.sieges) | set(self.castle_sieges)

    @classmethod
    def from_attacker(cls, avatar: dict) -> "Army":
        """Read the army the attacker part of a document carries."""
        def levels(key):
            return {row["id"]: row.get("cnt", 0) for row in avatar.get(key) or []}

        def group(key, upgrades):
            level = levels(upgrades)
            return {row["id"]: (level.get(row["id"], 0), row["cnt"])
                    for row in avatar.get(key) or [] if row.get("cnt", 0) > 0}

        siege_types = {row["id"] for row in avatar.get("sieges") or []} | {
            row["id"] for row in avatar.get("sieges_upgrades") or []}
        castle_units, castle_spells, castle_sieges = {}, {}, {}
        # The engine fights with friendly_alliance_units when present; alliance_units is the fallback.
        for row in avatar.get("friendly_alliance_units") or avatar.get("alliance_units") or []:
            if row.get("cnt", 0) <= 0:
                continue
            target = (castle_sieges if row["id"] in siege_types else
                      castle_spells if category(row["id"]) == SPELL else castle_units)
            target[row["id"]] = (row.get("lvl", 0), row["cnt"])
        hero_levels = levels("hero_upgrade")
        # The line-up may be empty while every owned hero is listed in hero_states: fall back to all of them. A hero that was
        # not brought is refused by the engine (deploy reason "rejected").
        line_up = avatar.get("home_village_hero_line_up") or [row["id"] for row in avatar.get("hero_states") or []]
        return cls(
            units=group("units", "unit_upgrades"),
            spells=group("spells", "spell_upgrades"),
            sieges=group("sieges", "sieges_upgrades"),
            heroes={hero: hero_levels.get(hero, 0) for hero in line_up},
            castle=bool(castle_units) and not castle_sieges,
            castle_units=castle_units, castle_spells=castle_spells, castle_sieges=castle_sieges,
        )


def set_army(doc: dict, army: Army) -> dict:
    """Replace the attacker's camp, spells, sieges and heroes. Returns a copy.

    Hero equipment and pets are cleared. For full fidelity (equipment, pets, castle troops) keep the document's own
    attacker instead.
"""
    doc = copy.deepcopy(doc)
    avatar = doc["attacker"]

    def entries(group, index):
        return [{"id": i, "cnt": values[index]} for i, values in group.items()]

    avatar["units"], avatar["unit_upgrades"] = entries(army.units, 1), entries(army.units, 0)
    avatar["spells"], avatar["spell_upgrades"] = entries(army.spells, 1), entries(army.spells, 0)
    avatar["sieges"], avatar["sieges_upgrades"] = entries(army.sieges, 1), entries(army.sieges, 0)
    avatar.update(hero_upgrade=[], hero_states=[], home_village_hero_line_up=[], pets=[], pet_upgrades=[],
                  character_item_claimed=[], character_item_upgrades=[],
                  character_item_equipped_characters=[], character_item_equipped_slots=[])
    for hero, level in army.heroes.items():
        if category(hero) != HERO:
            raise ValueError(f"{hero} is not a hero id")
        avatar["hero_upgrade"].append({"id": hero, "cnt": level})
        avatar["hero_states"].append({"id": hero, "cnt": 2})
        avatar["home_village_hero_line_up"].append(hero)
    for group, expected in ((army.units, CHARACTER), (army.sieges, CHARACTER), (army.spells, SPELL)):
        wrong = [i for i in group if category(i) != expected]
        if wrong:
            raise ValueError(f"Unexpected ids {wrong} for category {expected}")
    castle = [{"id": i, "cnt": n, "lvl": lvl} for group in (army.castle_units, army.castle_spells, army.castle_sieges)
              for i, (lvl, n) in group.items()]
    if castle:
        avatar["alliance_units"] = castle
        avatar["friendly_alliance_units"] = copy.deepcopy(castle)
    elif not army.castle:
        avatar["alliance_units"] = []
        avatar["friendly_alliance_units"] = []
    return doc


FULL_VILLAGE_KEYS = {"wave_num", "npc_maps_seen", "matchType"}


def with_layout(doc: dict, village: dict) -> dict:
    """Put a defending layout into the document. Returns a copy.

    village can be:
    - a full village object: it replaces doc['level'] entirely;
    - a dict with at least 'buildings' (and optionally 'traps', 'heroFlags'): only those lists are replaced.
    Every building needs an integer 'lvl' (zero-based level).
"""
    doc = copy.deepcopy(doc)
    village = village.get("level", village) if "cmd" in village else village
    missing = [b.get("id") for b in village.get("buildings", []) if type(b.get("lvl")) is not int]
    if missing:
        raise ValueError(f"{len(missing)} buildings have no 'lvl'. Export layouts with building levels "
                         f"(first ids: {missing[:5]}).")
    if FULL_VILLAGE_KEYS & village.keys():
        doc["level"] = copy.deepcopy(village)
    else:
        level = doc["level"]
        level["buildings"] = copy.deepcopy(village["buildings"])
        level["traps"] = copy.deepcopy(village.get("traps", []))
        level["heroFlags"] = copy.deepcopy(village.get("heroFlags", []))
    halls = [b["lvl"] for b in doc["level"]["buildings"] if b.get("data") == TOWN_HALL]
    if len(halls) != 1:
        raise ValueError("The layout needs exactly one Town Hall (data 1000001).")
    doc["defender"]["town_hall_lvl"] = halls[0]
    return doc


def with_seed(doc: dict, seed: int) -> dict:
    """Set the battle's random seed, which the engine reads from doc['timestamp'] at load: the same value and the same
    commands always give the same battle."""
    doc = copy.deepcopy(doc)
    doc["timestamp"] = int(seed)
    return doc


RESTORE_DEFENSES = 7080


def full_level(document: dict) -> dict:
    """The level with what a ranked battle's set-up command adds at tick 85 (7080: hidden teslas "bu", traps "tr"). The
    document's own level lacks them; the engine runs 7080, so the model's input must include them too."""
    level = document["level"]
    extra_b, extra_t = [], []
    for c in document.get("cmd", []):
        if c.get("ct") == RESTORE_DEFENSES:
            extra_b += c["c"].get("bu") or []
            extra_t += c["c"].get("tr") or []
    if not extra_b and not extra_t:
        return level
    have_b = {b["id"] for b in level["buildings"]}
    have_t = {t["id"] for t in level.get("traps", [])}
    return dict(level, buildings=list(level["buildings"]) + [b for b in extra_b if b["id"] not in have_b],
                traps=list(level.get("traps", [])) + [t for t in extra_t if t["id"] not in have_t])


def build(base: dict, *, layout: dict | None = None, army: Army | None = None, seed: int | None = None,
          end_tick: int | None = MAX_TICKS, keep_commands: bool = False,
          strip_modifier: bool = False) -> dict:
    """Base document + optional layout / army / seed, ready for the engine.

    The base's battleModifier is kept; strip_modifier=True removes it.
"""
    doc = copy.deepcopy(base)
    if strip_modifier:
        strip_battle_modifier(doc)
    if layout is not None:
        doc = with_layout(doc, layout)
    if army is not None:
        doc = set_army(doc, army)
    if seed is not None:
        doc = with_seed(doc, seed)
    if not keep_commands:                       # drop player commands, keep the battle's set-up commands
        doc["cmd"] = [c for c in doc["cmd"] if c.get("ct") in SETUP_TYPES]
    if end_tick is not None:
        doc["end_tick"] = int(end_tick)
    found = problems(doc)
    if found:
        raise ValueError("Incomplete native document: " + "; ".join(found))
    return doc
