"""Interface to one native battle.

    env = ClashEnv(pool)
    obs = env.reset(base_document, layout=village, army=army, seed=7)
    result = env.deploy(4000000, 25.5, 1.5)      # tile coordinates
    step = env.step(60)                          # advance 60 ticks (~1 s)
    final = env.run_to_end()

One env leases one worker of the pool for its whole life. Run several envs
(one per worker) from threads or processes to play many battles in parallel.

Timing rules come from the engine:
- a deployment is queued at the current tick and the engine needs one tick to
  apply it, so every deploy() advances the battle by exactly one tick;
- step(n) stops early when the engine ends the battle.
Damage and destroyed buildings are counted continuously; each step() /
run_to_end() reports everything since the previous step() or reset(),
including the ticks consumed by deploy() calls in between.
"""

import math
from contextlib import ExitStack
from dataclasses import dataclass, field

from . import deploy as deploy_rules, documents
from .reward import three_star_bonus
from .constants import (SETUP_TYPES, HERO_TRACK_TICKS, REVIVE, REVIVE_RADIUS, REVIVE_TICKS, CASTLE_DATA, CASTLE_PORTAL, CAST_SPELL, CHARACTER, HERO, HERO_ABILITY, MAP_UNITS,
                        MAX_TICKS, PLACE_ATTACKER, PLACE_HERO, SPELL, TICK_MS, TILE, WALL, battle_end, category, tile_to_native)

FREEZE_SPELL = 26000005
# A hero's ability pressed in the first 3 ticks after the hero is put down does nothing in the engine, while the press
# is counted as spent.
HERO_READY_TICKS = 4
DEPLOY_REASONS = ("ok", "no_troops", "out_of_bounds", "invalid_position", "battle_over", "siege_used", "rejected",
                  "unconfirmed")


@dataclass
class DeployResult:
    ok: bool
    reason: str      # one of DEPLOY_REASONS
    tick: int        # tick after the deployment was processed


@dataclass
class StepResult:
    observation: dict
    damage: float = 0.0            # HP removed from non-wall buildings
    damage_walls: float = 0.0      # HP removed from walls
    damage_fraction: float = 0.0   # damage / total non-wall max HP of the village
    destroyed: list[int] = field(default_factory=list)  # building ids destroyed in this interval
    done: bool = False
    stars: int = 0
    destruction: int = 0
    tick: int = 0


def make_command(data_id: int, tick: int, x: int, y: int, *, castle: bool = False, level: int = 0) -> dict:
    """Native command that places data_id at native coordinates (x, y) on tick.

    castle=True takes it from the Clan Castle: troops and siege machines carry "a": true, castle spells carry their
    level as "dl" (the engine ignores a castle spell without it).
"""
    base = {"base": {"t": tick}, "d": data_id, "x": x, "y": y}
    if data_id == CASTLE_DATA:
        return {"ct": CASTLE_PORTAL, "c": base}
    kind = category(data_id)
    if kind == CHARACTER:
        return {"ct": PLACE_ATTACKER, "c": {**base, "a": bool(castle), "s": 0}}
    if kind == SPELL:
        return {"ct": CAST_SPELL, "c": {**base, "dl": int(level)} if castle else base}
    if kind == HERO:
        return {"ct": PLACE_HERO, "c": base}
    raise ValueError(f"Cannot deploy data id {data_id}")


class ClashEnv:
    def __init__(self, pool, *, game_data=None, observe_actors: bool = False, deploy_mask=None,
                 end_tick: int = MAX_TICKS, hidden_known: bool = False, observe_combat: bool = False):
        """game_data: GameData; with it the observation has building sizes and the deploy area (deploy.py),
        and deploy() refuses positions outside that area without spending a tick.
        deploy_mask: optional callable (tile_x, tile_y, env) -> bool that replaces the built-in area check.
        hidden_known: the attacker knows the hidden teslas: the deploy area then also blocks each tesla's anchor
        tile, exactly as the engine does.
        observe_combat: also read who targets whom (actor visuals), defense states (frozen, aim angle, triggered
        traps, revenge tier) and inferno/tesla beams on every step (implies observe_actors)."""
        self.pool = pool
        self.game_data = game_data
        self.observe_actors = observe_actors
        self.deploy_mask = deploy_mask
        self.end_tick = end_tick
        self.hidden_known = hidden_known
        self.observe_combat = observe_combat
        self.observe_actors = observe_actors or observe_combat
        self._stack = None
        self._session = None
        self._document = None
        self.deploy_area = None

    # ------------------------------------------------------------------ control

    def reset(self, base: dict, *, layout: dict | None = None, army: documents.Army | None = None,
              seed: int | None = None) -> dict:
        """Load a battle and return the first observation.

        base: a native document (documents.py).
        layout / army / seed: optional replacements, see documents.build.
        The base's own commands are dropped; the caller gives every order.
"""
        document = documents.build(base, layout=layout, army=army, seed=seed, end_tick=self.end_tick)
        if self._session is not None and document == self._document:
            state = self._session.reset()          # same battle: rebuild the world, keep the worker
        else:
            self.close()
            self._stack = ExitStack()
            self._session = self._stack.enter_context(self.pool.session(document))
            state = self._session.initial
        self._begin(document, army)
        self._pending = StepResult(observation={})
        self._absorb(state)
        self._pending = StepResult(observation={})
        # Ranked battles: their set-up commands (7070 at tick 0, 7080 about a second later, which puts the hidden teslas and
        # traps back) must run before the engine takes any deploy; until then every deploy is refused. Start just after them.
        setup = [c.get("c", {}).get("t", 0) for c in document.get("cmd", []) if c.get("ct") in SETUP_TYPES]
        if setup and max(setup) >= self.tick:
            self._absorb(self._live(max(setup) + 1))
            self._pending = StepResult(observation={})
        self._max_hp = sum(row["maxHp"] for row in self._buildings.values()
                           if row["maxHp"] and row["dataId"] != WALL) or 1.0
        return self.observation()

    def _begin(self, document: dict, army: documents.Army | None = None):
        """What is kept about a battle, as it is before its first tick."""
        self._document = document
        self.army = army or documents.Army.from_attacker(document["attacker"])
        # One inventory: own army and Clan Castle together. Own stock is used first.
        self._own, self._castle = self.army.counts(), self.army.castle_counts()
        self.inventory = {i: self._own.get(i, 0) + self._castle.get(i, 0) for i in self._own.keys() | self._castle.keys()}
        self._castle_levels = {i: lvl for group in (self.army.castle_spells, self.army.castle_sieges)
                               for i, (lvl, _) in group.items()}
        self._siege_ids = self.army.siege_ids() | {row["id"] for row in document["attacker"].get("sieges") or []}
        self.siege_used = False
        self._spells = []
        self._spell_ids = set()
        self.visuals, self.defense_states, self.beams = {}, {}, []
        self.beam_since = {}                 # (source building, target actor) -> tick the beam locked on (Inferno ramp)
        self.command_log = []                # (tick, [(index in act's list, native command)]): the whole battle
        self.spell_log = {}                  # spell zone id -> (data, x, y, radius, first tick): zones are brief
        self._heroes_on_field = set()
        self.hero_deployed_at = {}           # hero data id -> tick its deploy was confirmed (its ability waits HERO_READY_TICKS)
        self.own_freezes = []                # (tick, x, y) of our Freezes the engine took (features: "own freezes")
        self.first_deploy_tick = None        # starts the 180 s battle clock (constants.battle_end)
        self._layout = {b["id"]: b for b in document["level"].get("buildings", [])}
        self.deploy_area = (deploy_rules.area(documents.full_level(document), self.game_data, include_hidden=self.hidden_known)
                            if self.game_data else None)
        self._buildings = {}
        self._actors = []
        self._hero_spots = {}      # attacker hero actor id -> (data id, x, y) where it was last seen alive
        self._revive_cast = {}     # attacker hero actor id -> tick of the last Revive the engine took for it
        self.recent_deploys = []   # (x, y) of the attacker's confirmed troop / hero / siege deploys, oldest first

    def _attacker_actor(self, actor_id) -> bool:
        team = self.visuals.get(actor_id, {}).get("team")
        return team == 0 if team is not None else actor_id >= 501000010      # attacker ids start there

    def deploy(self, data_id: int, x: float, y: float) -> DeployResult:
        """Place one troop, siege machine, spell, hero or the castle card (CASTLE_DATA) at tile (x, y).

        The inventory is one pool: own army and Clan Castle items are used the same way (own stock first).
        Only one siege machine per battle, own or castle: after it, every siege returns "siege_used".
        """
        return self.act([("deploy", data_id, x, y)])[0]

    def ability(self, hero_id: int) -> DeployResult:
        """Activate the ability of a hero already on the field."""
        return self.act([("ability", hero_id)])[0]

    def act(self, actions) -> list[DeployResult]:
        """Several actions on the current tick, spending one tick in total.

        actions: ("deploy", data_id, x, y) or ("ability", hero_id), applied in order.
        With one action the engine's receipt decides. With several the engine gives no per-command receipt,
        so an action counts as done when it passes the checks made here (stock, deploy area, one siege machine,
        hero on the field). Heroes and Clan Castle items are always confirmed by what appears (a new actor or
        spell). Hero abilities have no receipt at all: a single ability returns "unconfirmed".
"""
        results = [None] * len(actions)
        plans, spent, siege_planned, heroes = [], {}, False, set(self._heroes_on_field)
        for k, action in enumerate(actions):
            reason, plan = self._plan(action, spent, siege_planned, heroes)
            if reason:
                results[k] = DeployResult(False, reason, self.tick)
                continue
            if plan["siege"]:
                siege_planned = True
            if plan["hero"]:
                heroes.add(plan["data"])
            if plan["data"] is not None and plan["kind"] == "deploy":
                spent[(plan["source"], plan["data"])] = spent.get((plan["source"], plan["data"]), 0) + 1
            plans.append((k, plan))
        if not plans:
            return results
        known_spells = set(self._spell_ids)
        known_actors = {a["id"] for a in self._actors}
        need_actors = any(plan["confirm"] == "actor" for _, plan in plans)
        self.command_log.append((self.tick, [(k, plan["command"]) for k, plan in plans]))
        state = self._live(self.tick + 1, [plan["command"] for _, plan in plans], actors=need_actors)
        self._absorb(state)
        receipts = state.get("commandApplied") or []
        rows = (state.get("actorFrame") or [None, []])[1] if need_actors else []
        new_spells = {}
        for spell in self._spells:
            if spell["id"] not in known_spells:
                new_spells[spell["data"]] = new_spells.get(spell["data"], 0) + 1
        for k, plan in plans:
            if plan["confirm"] == "trust":
                ok = True
            elif plan["confirm"] == "actor":                 # a new actor of ours: the defender has the same heroes
                ok = any(r[1] == plan["data"] and r[0] not in known_actors and self._attacker_actor(r[0]) for r in rows)
            elif plan["confirm"] == "spell":
                ok = new_spells.get(plan["data"], 0) > 0
                if ok:
                    new_spells[plan["data"]] -= 1
            elif len(plans) == 1:
                ok = receipts[0] if receipts else None
            else:
                ok = True
            if ok is True:
                self._spend(plan)
            if ok is not False and plan["data"] == REVIVE and plan["kind"] == "deploy":
                self._revive_cast[plan["command"]["c"]["t"]] = self.tick
            if ok is not False and plan["data"] == FREEZE_SPELL and plan["kind"] == "deploy":
                self.own_freezes.append((self.tick, float(actions[k][2]), float(actions[k][3])))
            results[k] = DeployResult(ok is True, "ok" if ok is True else "rejected" if ok is False else "unconfirmed",
                                      self.tick)
        return results

    def _plan(self, action, spent, siege_planned, heroes):
        """Check one action against the rules; returns (failure reason, None) or (None, plan)."""
        if self.done or self.tick + 1 > self.end:
            return "battle_over", None
        if action[0] == "ability":
            hero_id = action[1]
            if hero_id not in heroes:
                return "no_troops", None
            return None, {"kind": "ability", "data": hero_id, "source": None, "siege": False, "hero": False,
                          "confirm": None, "command": {"ct": HERO_ABILITY, "c": {"base": {"t": self.tick}, "d": hero_id}}}
        _, data_id, x, y = action
        siege = data_id in self._siege_ids
        if siege and (self.siege_used or siege_planned):
            return "siege_used", None
        own = self._own.get(data_id, 0) - spent.get(("own", data_id), 0)
        castle = self._castle.get(data_id, 0) - spent.get(("castle", data_id), 0)
        if own <= 0 and castle <= 0:
            return "no_troops", None
        nx, ny = tile_to_native(x), tile_to_native(y)
        if not (0 <= nx < MAP_UNITS and 0 <= ny < MAP_UNITS):
            return "out_of_bounds", None
        if category(data_id) != SPELL:
            if self.deploy_mask is not None:
                if not self.deploy_mask(int(x), int(y), self):
                    return "invalid_position", None
            elif self.deploy_area is not None and not deploy_rules.allowed(self.deploy_area, x, y):
                return "invalid_position", None
        source = "own" if own > 0 else "castle"
        command = make_command(data_id, self.tick, nx, ny, castle=source == "castle",
                               level=self._castle_levels.get(data_id, 0))
        if data_id == REVIVE:
            target = self._revive_target(x, y)
            if target is None:
                return "no_target", None
            command["c"]["t"] = target         # the hero it guards: the engine needs it
        # Confirm by what appears: the engine's receipt only sees the attacker's own stock (not castle items), and its
        # hero receipt checks the exact position, which the engine moves for heroes dropped at the map edge.
        confirm = ("spell" if category(data_id) == SPELL else "actor") if source == "castle" else None
        if category(data_id) == HERO:
            confirm = "actor"
        if data_id == REVIVE and source == "castle":
            confirm = "trust"          # no area (radius 0) to see appear; its target was checked above
        return None, {"kind": "deploy", "data": data_id, "source": source, "siege": siege,
                      "hero": category(data_id) == HERO, "confirm": confirm, "command": command}

    def _own_hero(self, a):
        if not (28000000 <= a["data"] < 28000020) or a["data"] not in self._heroes_on_field:
            return False
        return self.visuals.get(a["id"], {}).get("team", 0 if a["id"] >= 501000010 else 1) == 0

    def fallen_heroes(self):
        """The attacker's heroes that died: {actor id: (data id, x, y)} at the spot they were last seen alive."""
        alive = {a["id"] for a in self._actors if a["hp"] is None or a["hp"] > 0}
        return {i: spot for i, spot in self._hero_spots.items() if i not in alive}

    def reviving(self, identity) -> bool:
        """A Revive for this fallen hero is on its way: he stands up REVIVE_TICKS after the engine took it."""
        return self.tick - self._revive_cast.get(identity, -REVIVE_TICKS) < REVIVE_TICKS

    def hero_health(self) -> dict[int, float]:
        """The attacker's heroes alive in the last actor frame: {data id: HP share} (needs actors observed)."""
        out = {}
        for a in self._actors:
            if self._own_hero(a) and a["max_hp"] and (a["hp"] or 0) > 0:
                out[a["data"]] = max(out.get(a["data"], 0.0), a["hp"] / a["max_hp"])
        return out

    def three_star_bonus(self) -> float:
        """The score's bonus (reward.py) if the battle has 3 stars: heroes alive, Revives left."""
        if self.stars < 3:
            return 0.0
        return three_star_bonus(self.hero_health(), self.inventory.get(REVIVE, 0), self.battle_seconds())

    def battle_seconds(self) -> float | None:
        """Time since the first deployment (the 180 s battle clock), in seconds."""
        return None if self.first_deploy_tick is None else (self.tick - self.first_deploy_tick) * TICK_MS / 1000

    def _revive_target(self, x, y):
        """Revive brings back a fallen hero (60% HP): the attacker's dead hero nearest to where it is cast, within its
        targeting radius (data: TargetingRadius 800 = 8 tiles)."""
        best = None
        for i, (_, hx, hy) in self.fallen_heroes().items():
            d = math.hypot(hx - x, hy - y)
            if d <= REVIVE_RADIUS and (best is None or d < best[0]):
                best = (d, i)
        return best[1] if best else None

    def _spend(self, plan):
        if plan["kind"] != "deploy":
            return
        if self.first_deploy_tick is None:
            self.first_deploy_tick = self.tick
            self.end = min(self.end, battle_end(self.tick))
        if category(plan["data"]) != SPELL:
            c = plan["command"]["c"]
            self.recent_deploys.append((c["x"] / TILE, c["y"] / TILE))
        data_id = plan["data"]
        stock = self._own if plan["source"] == "own" else self._castle
        stock[data_id] -= 1
        self.inventory[data_id] -= 1
        if plan["siege"]:                          # one siege machine per battle: the rest are gone
            self.siege_used = True
            for i in self._siege_ids:
                for pool in (self._own, self._castle, self.inventory):
                    if i in pool:
                        pool[i] = 0
        if plan["hero"]:
            self._heroes_on_field.add(data_id)
            self.hero_deployed_at.setdefault(data_id, self.tick)

    def step(self, n: int = 1, report: bool = True) -> StepResult | None:
        """Advance n ticks (or until the battle ends). report=False: without the summary (it costs as much as two engine calls)."""
        target = min(self.tick + max(0, int(n)), self.end)
        while target > self.tick and not self.done:
            # With Revive in stock, follow the heroes closely: it is cast on the spot where a hero fell.
            tracking = bool(self._heroes_on_field) and self.inventory.get(REVIVE, 0) > 0
            self._absorb(self._live(min(target, self.tick + HERO_TRACK_TICKS) if tracking else target))
        return self._report() if report else None

    def run_to_end(self) -> StepResult:
        """Fast-forward to the end of the battle (all troops spent or time over)."""
        return self.step(self.end - self.tick)

    def close(self):
        if self._stack is not None:
            self._stack.close()
        self._stack = self._session = self._document = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # -------------------------------------------------------------- observation

    @property
    def done(self) -> bool:
        return self.finished or self.tick >= self.end

    def observation(self) -> dict:
        buildings = []
        for identity in sorted(self._buildings):
            row = self._buildings[identity]
            placed = self._layout.get(identity, {})
            size = self.game_data.size(row["dataId"]) if self.game_data else None
            buildings.append({
                "id": identity, "data": row["dataId"], "lvl": row["levelIndex"],
                "x": placed.get("x"), "y": placed.get("y"),
                "w": size[0] if size else None, "h": size[1] if size else None,
                "hp": row["hp"], "max_hp": row["maxHp"],
                "destroyed": row["hp"] == 0 and bool(row["maxHp"]),
            })
        observation = {
            "tick": self.tick, "end_tick": self.end, "remaining_ticks": self.end - self.tick,
            "remaining_seconds": (self.end - self.tick) * TICK_MS / 1000,
            "buildings": buildings, "inventory": dict(self.inventory),
            "siege_used": self.siege_used,
            "spells": list(self._spells),
            "stars": self.stars, "destruction": self.destruction, "done": self.done,
        }
        if self.deploy_area is not None:
            observation["deploy_area"] = self.deploy_area      # bool [x][y], fixed for the whole battle
        if self.observe_actors:
            observation["actors"] = self._actors
        return observation

    # ----------------------------------------------------------------- internals

    def _live(self, target: int, commands=(), *, actors: bool = False):
        combat = self.observe_combat
        heroes = bool(self._heroes_on_field) and self.inventory.get(REVIVE, 0) > 0   # Revive needs the fallen heroes
        return self._session.live_step(target, commands, buildings=True, actors=self.observe_actors or actors or heroes,
                                       actor_health=True, spells=True, defenses=combat, projectiles=combat,
                                       actor_visuals=combat)

    def _absorb(self, state: dict):
        self.tick = state["finalTick"]
        self.end = min(state["endTick"], battle_end(getattr(self, "first_deploy_tick", None)))   # the game's clock
        self.finished = bool(state.get("contextFinished"))
        self.stars = state.get("stars", 0)
        self.destruction = state.get("destruction", 0)
        frame = state.get("frame")
        if frame is not None:
            pending = self._pending
            for row in frame["buildings"]:
                previous = self._buildings.get(row["id"])
                hp = row["hp"]
                if previous is not None and previous["hp"] is not None and hp is not None and hp < previous["hp"]:
                    loss = previous["hp"] - hp
                    if row["dataId"] == WALL:
                        pending.damage_walls += loss
                    else:
                        pending.damage += loss
                    if hp == 0 and row["maxHp"]:
                        pending.destroyed.append(row["id"])
                self._buildings[row["id"]] = row
        spell_frames = state.get("spellFrames")
        if spell_frames:
            self._spells = [{"id": r[0], "data": r[1], "x": r[2] / TILE, "y": r[3] / TILE,
                             "radius": r[4] / TILE if len(r) > 4 else None} for r in spell_frames[-1][1]]
            self._spell_ids |= {s["id"] for s in self._spells}
            for frame_tick, rows in spell_frames:    # every frame of the step: a Freeze zone lasts only ~1 s
                for r in rows:
                    self.spell_log.setdefault(r[0], (r[1], r[2] / TILE, r[3] / TILE,
                                                     r[4] / TILE if len(r) > 4 else None, frame_tick))
        visual = state.get("actorVisualFrame")
        if visual:     # [id, team, level, elevation, angle, target id, flags (bit 0 airborne)]
            self.visuals = {r[0]: {"team": r[1], "level": r[2], "target": r[5], "airborne": bool(r[6] & 1)}
                            for r in visual[1]}
        defense = state.get("defenseFrames")
        if defense:    # last frame is the full current list: [id, frozen, trap spent, aim angle, revenge tier]
            self.defense_states = {r[0]: {"frozen": bool(r[1]), "spent": bool(r[2]), "angle": r[3], "tier": r[4]}
                                   for r in defense[-1][1]}
        beams = state.get("beamFrames")
        if beams:      # [source building, target actor, target x, target y, source x, source y, source type]
            self.beams = [{"source": r[0], "target": r[1], "x": r[2] / TILE, "y": r[3] / TILE} for r in beams[-1][1]]
            for frame_tick, rows in beams:     # every frame of the step (an empty one ends a lock): when each began
                now = {(r[0], r[1]) for r in rows}
                self.beam_since = {k: t for k, t in self.beam_since.items() if k in now}
                for k in now:
                    self.beam_since.setdefault(k, frame_tick)
        actor_frame = state.get("actorFrame")
        if actor_frame is not None:
            self._actors = [
                {"id": r[0], "data": r[1], "x": r[2] / TILE, "y": r[3] / TILE,
                 "hp": r[4] / 100 if len(r) > 4 and r[4] >= 0 else None,
                 "max_hp": r[5] / 100 if len(r) > 5 and r[5] >= 0 else None}
                for r in actor_frame[1]
            ]
            for a in self._actors:
                if self._own_hero(a) and (a["hp"] is None or a["hp"] > 0):
                    self._hero_spots[a["id"]] = (a["data"], a["x"], a["y"])

    def _report(self) -> StepResult:
        report = self._pending
        report.observation = self.observation()
        report.damage_fraction = report.damage / self._max_hp
        report.done, report.stars, report.destruction, report.tick = self.done, self.stars, self.destruction, self.tick
        self._pending = StepResult(observation={})
        return report
