"""gymnasium environment: one battle per episode on a Town Hall 19 base with a fixed army.

    env = ClashGymEnv(layouts=[...native documents...], pool=pool)
    obs, info = env.reset(seed=3)
    masks = env.action_masks()
    obs, reward, terminated, truncated, info = env.step({"type": t, "tile": i, "sub": j, "wait": k})

Action (all heads always given; unused ones are ignored):
    type  0 = wait; 1..K = deploy item k (troop, siege machine, hero, spell; own and Clan Castle are one pool);
          K+1..K+H = ability of hero h; K+H+1..K+H+S = swipe of item s (troops put down as a line);
          then the opening stages (opening.py: Duke, Queen, main line), each once
    dir   stage only: the direction around the base centre (36 bins of 10 degrees); dir2: the line's end
    tile  x * 50 + y           position: tile + sub-tile offset, 0.1-tile resolution
    sub   sx * 10 + sy         (x = tile_x + (sx + 0.5) / 10)
    wait  index into WAIT_TICKS: ticks to let pass after this action. 0 = the next action happens on the same
          tick; for type 0 (wait) a 0 counts as 1.
    end   swipe only: the tile the line ends on (start = tile + sub)
    count swipe only: how many to drop, count + 2 (2..12), spread evenly from start to end, SWIPE_GAP_TICKS apart;
          a drop outside the deploy area moves to the nearest deployable tile.
Masks (action_masks()): "type" bool[1+K+H+S+stages]; "tile" bool[2500] deploy area for troops/heroes/siege (spells may
use any tile, see TYPE_KIND); a hero ability is allowed after the hero is on the field, while it lives, within its uses.
Reward: the battle's score (reward.py) at its end, 0 before.
"""
from __future__ import annotations

import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import abilities, documents, features
from . import deploy as deploy_rules
from .constants import BATTLE_TICKS, REVIVE, SPELL, TICK_MS, category
from .env import HERO_READY_TICKS, ClashEnv
from .gamedata import GameData
from .reward import score

WAIT_TICKS = (0, 1, 2, 4, 8, 16, 31, 62, 125, 250)
WAKE_STEP = 31                            # while waiting, look every 31 ticks (0.5 s) and wake early
MAX_BATCH = 8                             # at most this many actions on one tick
ITEM_SCALE = 10.0                         # item counts in the scalars are divided by this
WAIT, DEPLOY, SPELL_KIND, ABILITY, REVIVE_KIND, SWIPE_KIND = 0, 1, 2, 3, 4, 5
# Swipe: a line of one troop, evenly spread drops between the line's ends.
MIN_SWIPE, N_COUNT = 2, 11                # a swipe drops 2..12
STAGE_KIND, STAGE2_KIND = 6, 7            # an opening stage (opening.py): one direction / two (the line)
SWIPE_GAP_TICKS = 9                       # ticks between two drops of a swipe
# Spells can be aimed at a target (a building or an enemy unit token) plus an offset on a 41 x 41 grid of 0.2 tiles
# (+-4 tiles); Revive is aimed at a fallen hero's token. Troops, heroes and the siege use tile + 0.1-tile sub.
OFFSET_SIDE, OFFSET_STEP = 41, 0.2
N_TARGETS = features.MAX_BUILDINGS + features.MAX_UNITS
AIM_TILE, AIM_TARGET = 0, 1
# Revive never brings back these heroes (data ids): the Grand Warden. Which of the others is the policy's choice.
REVIVE_NEVER = frozenset({28000002})


def scalar_count(items, heroes) -> int:
    """Length of the scalar input: time (3); per item start / left / queued; per hero on the field, abilities used,
    alive, gear effect active and its time left; misc 5; castle / Town Hall / guardian; per hero the defenses in
    its aura."""
    return 3 + 3 * len(items) + 5 * len(heroes) + 5 + features.SPAWN_SCALARS + len(heroes)


class ClashGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, layouts: list[dict], pool, *, game_data: GameData | None = None,
                 items: list[int] | None = None, heroes: list[int] | None = None, traps_known: float = 1.0,
                 swipes: list[int] | None = None, stages: list[str] | None = None):
        """traps_known: chance per battle that the attacker is told the traps and hidden teslas (the Giga Bomb and triggered traps
        are always shown). reset(options={"traps_known": bool}) fixes it for one battle."""
        if not layouts:
            raise ValueError("no layouts")
        self.layouts = layouts
        self.game_data = game_data or GameData()
        self.engine = ClashEnv(pool, game_data=self.game_data, hidden_known=True, observe_combat=True)
        self.traps_known = traps_known
        self.known = True
        army = documents.Army.from_attacker(layouts[0]["attacker"])
        stock = {**army.counts(), **{i: n for i, n in army.castle_counts().items()}}
        # The action vocabulary: by default the first layout's army; pass items/heroes to share one across armies.
        self.items = list(items) if items is not None else sorted(i for i in stock if i != documents.CASTLE_DATA)
        self.heroes = list(heroes) if heroes is not None else sorted(army.heroes)
        self.swipes = list(swipes or [])        # opt in (the model's vocabulary)
        self.stages = list(stages or [])        # opt in too (opening.STAGES)
        self.type_kind = np.array([WAIT] + [REVIVE_KIND if i == REVIVE else SPELL_KIND if category(i) == SPELL else DEPLOY
                                            for i in self.items] + [ABILITY] * len(self.heroes)
                                  + [SWIPE_KIND] * len(self.swipes)
                                  + [STAGE2_KIND if s == "line" else STAGE_KIND for s in self.stages], np.int8)
        self.token_xy = np.zeros((N_TARGETS, 2), np.float32)        # token positions of the last observation
        n_types = 1 + len(self.items) + len(self.heroes) + len(self.swipes) + len(self.stages)
        self.action_space = spaces.Dict({"type": spaces.Discrete(n_types), "tile": spaces.Discrete(features.N ** 2),
                                         "sub": spaces.Discrete(100), "aim": spaces.Discrete(2),
                                         "target": spaces.Discrete(N_TARGETS),
                                         "offset": spaces.Discrete(OFFSET_SIDE ** 2),
                                         "wait": spaces.Discrete(len(WAIT_TICKS)),
                                         "end": spaces.Discrete(features.N ** 2), "count": spaces.Discrete(N_COUNT),
                                         "dir": spaces.Discrete(36), "dir2": spaces.Discrete(36)})
        n_scalar = scalar_count(self.items, self.heroes)
        self.observation_space = spaces.Dict({
            "planes": spaces.Box(-np.inf, np.inf, (len(features.PLANES), features.N, features.N), np.float32),
            "buildings": spaces.Box(-np.inf, np.inf, (features.MAX_BUILDINGS, features.BUILDING_FEATURES), np.float32),
            "buildings_mask": spaces.MultiBinary(features.MAX_BUILDINGS),
            "units": spaces.Box(-np.inf, np.inf, (features.MAX_UNITS, features.UNIT_FEATURES), np.float32),
            "units_mask": spaces.MultiBinary(features.MAX_UNITS),
            "scalars": spaces.Box(-np.inf, np.inf, (n_scalar,), np.float32),
        })
        self._rng = random.Random()

    # ---------------------------------------------------------------------------------------------- episode
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng.seed(seed)
        options = options or {}
        index = options.get("layout", self._rng.randrange(len(self.layouts)))
        self.layout_index = index
        battle_seed = options.get("battle_seed", self._rng.randrange(1, 2 ** 31))
        self.known = bool(options["traps_known"]) if "traps_known" in options else self._rng.random() < self.traps_known
        self.engine.hidden_known = self.known          # unknown: the deploy area does not reveal hidden teslas
        self.engine.reset(self.layouts[index], seed=battle_seed)
        self._begin()
        return self._observation(), self._info()

    def _begin(self):
        """What is kept about a battle, once the engine has loaded it."""
        self.static = features.Static(self.engine._document, self.engine.deploy_area, self.game_data,
                                      hidden_known=self.known)
        self.start_inventory = {i: self.engine.inventory.get(i, 0) for i in self.items}
        # Each hero's ability: once, or more with gear that allows it (Blizzard Axe: 3, 500 ticks apart).
        limits = abilities.hero_limits(self.layouts[self.layout_index]["attacker"])
        self.ability_limit = {h: limits.get(h, (1, 0)) if h in self.engine.army.heroes else (0, 0) for h in self.heroes}
        self.ability_count = {h: 0 for h in self.heroes}
        self.stage_done = set()
        if self.stages:
            from . import opening
            self.base_centre = opening.centre(self.layouts[self.layout_index])
        self.ability_last = {h: None for h in self.heroes}
        self.ability_ticks = abilities.hero_effect_ticks(self.layouts[self.layout_index]["attacker"])   # how long one press keeps working
        self.buffer = []
        self.last_action_tick = self.engine.tick
        self.refused = 0
        self.duke_xy = None

    def step(self, action):
        t, w = int(action["type"]), WAIT_TICKS[int(action["wait"])]
        masks = self.action_masks() if t != 0 else None
        decoded = self._decode(t, action, masks) if t != 0 and masks["type"][t] else None
        if decoded is not None and decoded[0] == "swipe":
            self._swipe(decoded[1], decoded[2])
            w = max(0, w - 1)                  # its last drop spent a tick
        elif decoded is not None and decoded[0] == "stage":
            self._stage(decoded[1], decoded[2], decoded[3])
            w = max(0, w - 1)
        elif decoded is not None:
            self.buffer.append(decoded)
            if self.type_kind[t] == ABILITY:
                self.use_ability(self.heroes[t - 1 - len(self.items)])
        elif t != 0:
            self.refused += 1                  # masked action: count it and let at least one tick pass
            w = max(1, w)
        if decoded is not None and decoded[0] in ("swipe", "stage"):
            pass
        elif self.buffer and (w > 0 or t == 0 or len(self.buffer) >= MAX_BATCH):
            self._flush()
            w = max(0, w - 1)                  # the flush itself spends one tick
        elif t == 0:
            w = max(1, w)
        if w and not self.engine.done:
            self.advance(w)
        if not self.buffer and not self.engine.done and not self._anything_left():
            self.engine.run_to_end()           # nothing left to decide: fast-forward
        terminated = self.engine.done
        reward = score(self.engine.stars, self.engine.destruction, self.engine.three_star_bonus()) if terminated else 0.0
        return self._observation(), reward, terminated, False, self._info()

    # ---------------------------------------------------------------------------------------------- masks
    def action_masks(self) -> dict:
        pending = {}
        for kind, data, *_ in self.buffer:
            if kind == "deploy":
                pending[data] = pending.get(data, 0) + 1
        sieges = self.engine._siege_ids
        siege_pending = any(kind == "deploy" and data in sieges for kind, data, *_ in self.buffer)
        alive = self._own_heroes_alive()
        types = [not self.engine.done]
        for i in self.items:
            ok = self.engine.inventory.get(i, 0) - pending.get(i, 0) > 0
            if i in sieges and (self.engine.siege_used or siege_pending):
                ok = False
            if i == REVIVE and not self.target_revive.any():
                ok = False                          # Revive needs a fallen hero to bring back
            types.append(ok and not self.engine.done)
        for h in self.heroes:                  # after the hero is confirmed on the field, while it lives, within its limit
            landed = self.engine.tick - self.engine.hero_deployed_at.get(h, -HERO_READY_TICKS) >= HERO_READY_TICKS
            types.append(h in self.engine._heroes_on_field and h in alive and self.ability_ready(h) and landed
                         and not self.engine.done)
        count = np.zeros((len(types) + len(self.swipes) + len(self.stages), N_COUNT), bool)
        count[:, 0] = True                     # rows of other types: a dummy choice, never used
        for k, i in enumerate(self.swipes):
            left = self.engine.inventory.get(i, 0) - pending.get(i, 0)
            row = len(types)
            types.append(left >= MIN_SWIPE and not self.engine.done)
            count[row] = [MIN_SWIPE + c <= left for c in range(N_COUNT)]
            count[row, 0] = True
        from .opening import stage_ready
        for st_name in self.stages:            # each once, while what it needs is in stock
            types.append(st_name not in self.stage_done and stage_ready(st_name, self.engine.inventory, self.game_data)
                         and not self.engine.done)
        return {"type": np.array(types, bool), "tile": self.engine.deploy_area.reshape(-1).copy(),
                "type_kind": self.type_kind, "target_spell": self.target_spell.copy(),
                "target_revive": self.target_revive.copy(), "count": count}

    # ---------------------------------------------------------------------------------------------- internals
    def _decode(self, t, action, masks):
        """The engine action for a chosen type, or None when its aim is not allowed (counted as refused)."""
        if self.type_kind[t] in (STAGE_KIND, STAGE2_KIND):
            return ("stage", self.stages[t - 1 - len(self.items) - len(self.heroes) - len(self.swipes)],
                    int(action.get("dir", 0)), int(action.get("dir2", 0)))
        if self.type_kind[t] == SWIPE_KIND:
            tile, sub, end = int(action["tile"]), int(action["sub"]), int(action.get("end", action["tile"]))
            item = self.swipes[t - 1 - len(self.items) - len(self.heroes)]
            row = masks["count"][t]
            count = MIN_SWIPE + min(int(action.get("count", 0)), int(np.flatnonzero(row).max()))
            start = (tile // features.N + (sub // 10 + 0.5) / 10, tile % features.N + (sub % 10 + 0.5) / 10)
            stop = (end // features.N + 0.5, end % features.N + 0.5)
            return ("swipe", item, deploy_rules.swipe_points(self.engine.deploy_area, start, stop, count))
        if self.type_kind[t] == ABILITY:
            return ("ability", self.heroes[t - 1 - len(self.items)])
        kind = self.type_kind[t]
        aim = int(action.get("aim", AIM_TILE)) if kind in (SPELL_KIND, REVIVE_KIND) else AIM_TILE
        if kind == REVIVE_KIND:
            aim = AIM_TARGET
        if aim == AIM_TARGET:
            target = int(action.get("target", 0))
            allowed = masks["target_revive"] if kind == REVIVE_KIND else masks["target_spell"]
            if not allowed[target]:
                return None
            x, y = self.token_xy[target]
            if kind == SPELL_KIND:
                o = int(action.get("offset", OFFSET_SIDE ** 2 // 2))
                x += (o // OFFSET_SIDE - OFFSET_SIDE // 2) * OFFSET_STEP
                y += (o % OFFSET_SIDE - OFFSET_SIDE // 2) * OFFSET_STEP
            return ("deploy", self.items[t - 1], float(x), float(y))
        tile, sub = int(action["tile"]), int(action["sub"])
        x = tile // features.N + (sub // 10 + 0.5) / 10
        y = tile % features.N + (sub % 10 + 0.5) / 10
        return ("deploy", self.items[t - 1], x, y)

    def _stage(self, name, d1, d2):
        """An opening stage (opening.stage_actions): its drops at their delays."""
        from .opening import stage_actions
        if self.buffer:
            self._flush()
        self.stage_done.add(name)
        plan = stage_actions(name, d1, d2, self.engine.deploy_area, self.base_centre, self.engine.inventory,
                             self.game_data, self.engine.siege_used, duke_xy=self.duke_xy)
        start = self.engine.tick
        self.last_stage = [(start + delay, action) for delay, action in plan]
        for delay, action in plan:
            if self.engine.done:
                break
            if start + delay > self.engine.tick:
                self.engine.step(start + delay - self.engine.tick)
            self.buffer.append(action)
            self._flush()

    def _swipe(self, item, points):
        """Drop item at each point, SWIPE_GAP_TICKS apart."""
        if self.buffer:
            self._flush()
        for k, (x, y) in enumerate(points):
            if self.engine.done:
                break
            self.buffer.append(("deploy", item, x, y))
            self._flush()                      # one tick
            if k < len(points) - 1 and not self.engine.done:
                self.engine.step(SWIPE_GAP_TICKS - 1)

    def _flush(self):
        """Send the queued actions to the engine, all on one tick."""
        if self.duke_xy is None:
            from .opening import DUKE
            self.duke_xy = next(((a[2], a[3]) for a in self.buffer if a[0] == "deploy" and a[1] == DUKE), None)
        results = self.engine.act(self.buffer)
        self.refused += sum(not r.ok and r.reason != "unconfirmed" for r in results)
        self.buffer = []
        self.last_action_tick = self.engine.tick

    def advance(self, ticks: int):
        """Let up to `ticks` pass, looking every WAKE_STEP ticks, and stop early when something happens that calls for a new
        decision (_woken)."""
        e = self.engine
        if ticks <= WAKE_STEP:
            e.step(ticks, report=False)
            return
        start = self._wake_state()
        passed = 0
        while passed < ticks and not e.done:
            n = min(WAKE_STEP, ticks - passed)
            e.step(n, report=False)
            passed += n
            if self._woken(start):
                break

    def _wake_state(self) -> dict:
        e, st = self.engine, self.static
        vis = e.visuals
        own = [a for a in e._actors if vis.get(a["id"], {}).get("team") == 0 and (a["hp"] is None or a["hp"] > 0)]
        return {"heroes": {a["id"] for a in own if 28_000_000 <= a["data"] < 28_000_020},
                "zones": set(e.spell_log), "walls": sum(1 for a in own if vis[a["id"]].get("target") in st.walls)}

    def _woken(self, start: dict) -> bool:
        """Something worth a new decision since the wait began: an enemy blast still to come landed, e.g. a Cake; more of our
        troops turned on walls; one of our heroes fell."""
        e, st = self.engine, self.static
        vis = e.visuals
        alive = {a["id"] for a in e._actors if (a["hp"] is None or a["hp"] > 0)}
        if start["heroes"] - alive:
            return True
        for ident in set(e.spell_log) - start["zones"]:
            data, x, y, *_ = e.spell_log[ident]
            if st.blast(data)[1] >= 30 and st.is_enemy({"data": data, "x": x, "y": y}, e):
                return True
        walls = sum(1 for a in e._actors if a["id"] in alive and vis.get(a["id"], {}).get("team") == 0
                    and vis[a["id"]].get("target") in st.walls)
        return walls >= start["walls"] + 2

    def _revive_hero(self, x, y):
        """The kind of hero a Revive at (x, y) brings back (data id), or None."""
        target = self.engine._revive_target(x, y)
        return self.engine._hero_spots.get(target, (None,))[0] if target is not None else None

    def ability_ready(self, h) -> bool:
        count, gap = self.ability_limit[h]
        last = self.ability_last[h]
        return self.ability_count[h] < count and (last is None or self.engine.tick - last >= gap)

    def use_ability(self, h):
        self.ability_count[h] += 1
        self.ability_last[h] = self.engine.tick

    def _own_heroes_alive(self) -> set:
        """Kinds of our heroes alive now. Only our side (visuals team 0): the defender's Queen has the same id as ours."""
        vis = self.engine.visuals
        return {a["data"] for a in self.engine._actors if 28000000 <= a["data"] < 28000020 and (a["hp"] or 0) > 0
                and vis.get(a["id"], {}).get("team", 0 if a["id"] >= 501000010 else 1) == 0}

    def _anything_left(self):
        return any(self.engine.inventory.get(i, 0) > 0 and not (i in self.engine._siege_ids and self.engine.siege_used)
                   for i in self.items) or any(self.ability_count[h] < self.ability_limit[h][0] for h in self.heroes)

    def _scalars(self):
        e = self.engine
        inv = [e.inventory.get(i, 0) for i in self.items]
        pending = [sum(1 for k, d, *_ in self.buffer if k == "deploy" and d == i) for i in self.items]
        alive = self._own_heroes_alive()
        # Time left against the fixed 180 s limit, never the battle's own end, which would tell in advance how it goes.
        values = [e.tick / 11250, min(BATTLE_TICKS, max(0, e.end - e.tick)) / BATTLE_TICKS,   # battle time left: 1 while scouting
                  (e.tick - self.last_action_tick) / 250]
        # Per item, in tens: how many at the start, how many left, how many queued this tick. Start and left apart,
        # so "never had one" (castle without it) and "used them all" look different.
        values += [self.start_inventory.get(i, 0) / ITEM_SCALE for i in self.items]
        values += [n / ITEM_SCALE for n in inv]
        values += [p / ITEM_SCALE for p in pending]
        values += [float(h in e._heroes_on_field) for h in self.heroes]
        values += [self.ability_count[h] / self.ability_limit[h][0] if self.ability_limit[h][0] else 1.0
                   for h in self.heroes]                        # share of the hero's activations used
        values += [float(h in alive) for h in self.heroes]
        # What the last press is still doing: active, and the share of its time left (Heroic Torch 26.5 s ...).
        for h in self.heroes:
            lasts, last = self.ability_ticks.get(h, 0), self.ability_last[h]
            left = max(0.0, 1.0 - (e.tick - last) / lasts) if lasts and last is not None else 0.0
            values += [float(left > 0), left]
        values += [float(e.siege_used), e.stars / 3, e.destruction / 100, len(self.buffer) / MAX_BATCH, float(self.known)]
        self.static.note_units(e)
        values += self.static.spawn_scalars()        # castle / Town Hall: released, still alive; guardian woken
        values += [self.static.aura_dps(e, h) for h in self.heroes]   # defenses inside the King's axe aura
        return np.array(values, np.float32)

    def _observation(self):
        obs = features.encode(self.engine, self.static, self._scalars())
        # Token positions and which tokens can be aimed at: spells at a live building or an enemy unit, Revive at a
        # fallen hero (an attacker unit token with 0 HP).
        nb = features.MAX_BUILDINGS
        self.token_xy[:nb] = obs["buildings"][:, 2:4] * features.N
        self.token_xy[nb:] = obs["units"][:, 2:4] * features.N
        b, u = obs["buildings"], obs["units"]
        self.target_spell = np.concatenate([(obs["buildings_mask"] > 0) & (b[:, 6] > 0),
                                            (obs["units_mask"] > 0) & (u[:, 1] == 1)])
        self.target_revive = np.concatenate([np.zeros(nb, bool),
                                             (obs["units_mask"] > 0) & (u[:, 1] == 0) & (u[:, 4] == 0)])
        # A fallen hero's token carries his unit vocabulary id (column 0). Not a target: REVIVE_NEVER, and a hero whose Revive is
        # already on its way, sent or in this tick's buffer - a second one does nothing.
        coming = {spot[0] for i, spot in self.engine.fallen_heroes().items() if self.engine.reviving(i)}
        coming |= {self._revive_hero(a[2], a[3]) for a in self.buffer if a[0] == "deploy" and a[1] == REVIVE} - {None}
        if REVIVE_NEVER or coming:
            self.target_revive[nb:] &= ~np.isin(u[:, 0], [features.unit_vocab(d) for d in REVIVE_NEVER | coming])
        return obs

    def _info(self):
        e = self.engine
        return {"tick": e.tick, "seconds": e.tick * TICK_MS / 1000, "stars": e.stars, "destruction": e.destruction,
                "refused": self.refused, "layout": self.layout_index, "buffered": len(self.buffer),
                "bonus": e.three_star_bonus() if e.done else 0.0}

    def close(self):
        self.engine.close()
