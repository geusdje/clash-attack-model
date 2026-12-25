"""The attack's opening as three actions, each with a direction chosen from the whole base.

The pattern: the Dragon Duke on one side, the Archer Queen with the Air Troop Launcher on another, the PEKKA squads as
a line in between, the Barbarian King, the Grand Warden and the Apprentice Warden behind the line, a Ruin Witch with
the Queen and one with the line.

A direction becomes a spot at the base's outer edge: from the map border along the direction, inwards to the first tile
a building blocks, then back out to a fixed distance from that edge (EDGE, in tiles).
"""
from __future__ import annotations

import math
import statistics as st

import numpy as np

from . import deploy as deploy_rules
from .gym_env import SWIPE_GAP_TICKS

DUKE, QUEEN, KING, WARDEN = 28000007, 28000001, 28000000, 28000002
EDGE = {"duke": 1.0, "queen": 2.3, "line": 1.7, "golem": 1.3}
FOLLOW_AT, FOLLOW_OUT = 0.47, 0.4
ATL_FROM_QUEEN = 1.9                      # tiles from the Queen outwards to the Air Troop Launcher


def ids(game_data) -> dict:
    name = {"PEKKA Etitan Squad": "squad", "Air Troop Launcher": "atl", "Ice Golem": "golem", "Ruin Witch": "witch",
            "Apprentice Warden": "apprentice"}
    return {v: next(i for i in range(4000000, 4000300) if game_data.name(i) == k) for k, v in name.items()}


def centre(doc) -> tuple[float, float]:
    b = [x for x in doc["level"]["buildings"] if x["data"] != 1000010]
    return st.mean(x["x"] for x in b) + 1.5, st.mean(x["y"] for x in b) + 1.5


def edge_distance(blocked: np.ndarray, x: float, y: float) -> float:
    return float(np.min(np.hypot(blocked[:, 0] + 0.5 - x, blocked[:, 1] + 0.5 - y))) if len(blocked) else 99.0


def spot(area: np.ndarray, c: tuple[float, float], angle: float, edge: float) -> tuple[float, float]:
    """The base's outer edge in this direction, then out to `edge` tiles from the nearest blocked tile."""
    blocked = np.argwhere(~area)
    u = (math.cos(angle), math.sin(angle))
    t_max = min(((49.9 - c[k]) / u[k] if u[k] > 1e-9 else (0.1 - c[k]) / u[k] if u[k] < -1e-9 else 1e9) for k in (0, 1))
    t = t_max
    while t > 0 and deploy_rules.allowed(area, c[0] + t * u[0], c[1] + t * u[1]):
        t -= 0.25                                         # inwards to the first blocked tile
    while t < t_max:
        x, y = c[0] + t * u[0], c[1] + t * u[1]
        if deploy_rules.allowed(area, x, y) and edge_distance(blocked, x, y) >= edge:
            return x, y
        t += 0.25
    return deploy_rules.nearest_allowed(area, c[0] + t_max * u[0], c[1] + t_max * u[1])


# The opening as three stage actions of the step-by-step policy. Each is chosen when the model thinks it is time, with a
# direction around the base centre picked from the whole base (36 bins of 10 degrees). Single placements stay available.
STAGES = ("duke", "queen", "line")
N_DIRS = 36


def bin_angle(b: int) -> float:
    return (b + 0.5) * 2 * math.pi / N_DIRS


def stage_actions(stage: str, d1: int, d2: int, area, c, inventory: dict, game_data, siege_used: bool,
                  duke_xy=None) -> list:
    """[(delay ticks, action)] for a stage with direction bins d1 (and d2: the line's end), using what is in stock.

    The line: the squads from d1 to d2, then the King, the Warden and the Apprentice Warden behind its middle and the
    second Ruin Witch at its end on the Duke's side (at its start when the Duke is not down). The Ice Golem is not part
    of a stage: the model places it itself."""
    i = ids(game_data)
    left = dict(inventory)

    def take(data, n=1):
        k = min(n, left.get(data, 0))
        left[data] = left.get(data, 0) - k
        return k

    out = []
    if stage == "duke" and take(DUKE):
        out.append((0, ("deploy", DUKE, *spot(area, c, bin_angle(d1), EDGE["duke"]))))
    elif stage == "queen" and take(QUEEN):
        q = spot(area, c, bin_angle(d1), EDGE["queen"])
        u = (math.cos(bin_angle(d1)), math.sin(bin_angle(d1)))
        out.append((0, ("deploy", QUEEN, *q)))
        if not siege_used and take(i["atl"]):
            out.append((10, ("deploy", i["atl"], *deploy_rules.nearest_allowed(area, q[0] + ATL_FROM_QUEEN * u[0],
                                                                                q[1] + ATL_FROM_QUEEN * u[1]))))
        if take(i["witch"]):
            out.append((20, ("deploy", i["witch"], *deploy_rules.nearest_allowed(area, q[0] + 2 * u[0], q[1] + 2 * u[1]))))
    elif stage == "line":
        a = spot(area, c, bin_angle(d1), EDGE["line"])
        b = spot(area, c, bin_angle(d2), EDGE["line"])
        t = 0
        n = take(i["squad"], 99)
        for k, p in enumerate(deploy_rules.swipe_points(area, a, b, n)):
            out.append((t + k * SWIPE_GAP_TICKS, ("deploy", i["squad"], *p)))
        t += n * SWIPE_GAP_TICKS + 30
        mid = (a[0] + (b[0] - a[0]) * FOLLOW_AT, a[1] + (b[1] - a[1]) * FOLLOW_AT)
        m = np.array(mid) - np.array(c)
        m = m / (np.linalg.norm(m) or 1.0)
        follow = deploy_rules.nearest_allowed(area, mid[0] + FOLLOW_OUT * m[0], mid[1] + FOLLOW_OUT * m[1])
        for data in (KING, WARDEN):
            if take(data):
                out.append((t, ("deploy", data, *follow)))
        if take(i["apprentice"]):
            out.append((t + 30, ("deploy", i["apprentice"], *follow)))
        if take(i["witch"]):
            end = a
            if duke_xy is not None:
                aD = math.atan2(duke_xy[1] - c[1], duke_xy[0] - c[0])
                gap = lambda p: abs((math.atan2(p[1] - c[1], p[0] - c[0]) - aD + math.pi) % (2 * math.pi) - math.pi)  # noqa: E731
                end = a if gap(a) <= gap(b) else b
            out.append((t + 60, ("deploy", i["witch"], *deploy_rules.nearest_allowed(area, *end))))
    return out


def stage_ready(stage: str, inventory: dict, game_data) -> bool:
    """Is what the stage needs in stock (its key unit)?"""
    i = ids(game_data)
    return {"duke": inventory.get(DUKE, 0) > 0, "queen": inventory.get(QUEEN, 0) > 0,
            "line": inventory.get(i["squad"], 0) >= 2}.get(stage, False)

