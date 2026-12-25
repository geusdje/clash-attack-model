"""Where troops, heroes and the castle can be deployed.

- every building and every wall blocks its footprint plus a 1-tile border;
- hero flags (2x2, from hero_flags.csv) block the same way;
- traps never block; hidden teslas are left out of the mask (the attacker cannot see them; the engine itself
  only refuses a 0.5 x 0.5 tile patch at the tesla's centre, which the game would refuse too);
- everything else on the 50 x 50 map is deployable, including the 3-tile edge;
- the area is fixed for the whole battle: destroyed buildings keep blocking.
Spells are not limited by this area.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache

import numpy as np

from .gamedata import GameData

MAP_TILES = 50
HIDDEN_TESLA = 1000019
HERO_FLAG_BASE = 94000000


@lru_cache(maxsize=None)
def _hero_flag_size(database: str) -> tuple[int, int]:
    from pathlib import Path
    for path in (Path(database) / "hero_flags").glob("*.json"):
        raw = json.loads(path.read_bytes())
        if isinstance(raw, dict) and raw.get("rows"):
            f = raw["rows"][0]["raw_fields"]
            return int(f.get("Width") or 2), int(f.get("Height") or 2)
    return 2, 2


def footprint_size(game_data: GameData, data_id: int) -> tuple[int, int]:
    """Width and height in tiles of a building, wall, trap or hero flag."""
    if data_id // 1000000 == HERO_FLAG_BASE // 1000000:
        return _hero_flag_size(str(game_data.database))
    return game_data.size(data_id) or (1, 1)


def area(level: dict, game_data: GameData | None = None, *, include_hidden: bool = False) -> np.ndarray:
    """Deployable tiles as a bool array indexed [x][y] (True = can deploy), from a native 'level'.

    include_hidden=True also marks each hidden tesla's anchor tile (x, y) as blocked: its tile centre falls in the
    patch the engine refuses. Leave it off for what the attacker may know.
    """
    game_data = game_data or GameData()
    ok = np.ones((MAP_TILES, MAP_TILES), bool)
    for item in list(level.get("buildings", [])) + list(level.get("heroFlags", [])):
        if item["data"] == HIDDEN_TESLA:
            if include_hidden and 0 <= item["x"] < MAP_TILES and 0 <= item["y"] < MAP_TILES:
                ok[item["x"], item["y"]] = False
            continue
        w, h = footprint_size(game_data, item["data"])
        ok[max(0, item["x"] - 1):item["x"] + w + 1, max(0, item["y"] - 1):item["y"] + h + 1] = False
    return ok


def allowed(deploy_area: np.ndarray, x: float, y: float) -> bool:
    """Can a troop be deployed at tile position (x, y)? Positions are continuous; the tile is floor(x), floor(y)."""
    tx, ty = math.floor(x), math.floor(y)
    return 0 <= tx < MAP_TILES and 0 <= ty < MAP_TILES and bool(deploy_area[tx, ty])


def nearest_allowed(deploy_area: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """(x, y) if a troop can be deployed there, else the centre of the nearest deployable tile (evenly spread drops may
    cross a corner of the village)."""
    if allowed(deploy_area, x, y):
        return x, y
    tiles = np.argwhere(deploy_area)
    if not len(tiles):
        return x, y
    d = (tiles[:, 0] + 0.5 - x) ** 2 + (tiles[:, 1] + 0.5 - y) ** 2
    tx, ty = tiles[int(np.argmin(d))]
    return float(tx) + 0.5, float(ty) + 0.5


def swipe_points(deploy_area, start: tuple[float, float], end: tuple[float, float], count: int) -> list[tuple[float, float]]:
    """A swipe: count drops spread evenly from start to end, each moved into the deploy area if it falls outside."""
    if count <= 1:
        return [nearest_allowed(deploy_area, *start)]
    return [nearest_allowed(deploy_area, start[0] + (end[0] - start[0]) * k / (count - 1),
                            start[1] + (end[1] - start[1]) * k / (count - 1)) for k in range(count)]
