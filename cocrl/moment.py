"""One moment of a battle as plain JSON data, and the model's input made from it without the engine.

    moment = take(env)                                      # a ClashGymEnv in the middle of a battle
    obs, masks = observe(document, moment, policy.vocab)    # the input the model gets at that moment

document is the battle's document (documents.py): the base with its levels and the attacker's army. A moment holds what
changes during the battle. Ticks are 16 ms, positions are in tiles, "type" is the game's data id. How far a defense
reaches or how hard it hits is not in there: observe() looks it up in the game's tables (config.py) by type and level.

What the game shows at that tick:
    tick, stars, destruction, traps_known (is the attacker told the traps and hidden teslas)
    buildings     id, type, hp, max_hp
    defenses      buildings and traps in a special state: frozen_since; spent (a trap that went off); tier (Revenge Tower)
    units         both sides: id, type, side, x, y, hp, max_hp, level, flying, target (the id it goes for)
    zones         spells and blasts: type, x, y, radius, since; active (false: gone, but a defense it froze still is)
    beams         an Inferno Tower or hidden tesla (from) on a unit (to), at x, y, since a tick
    stock         what the attacker has left; siege_used (one siege machine a battle)
    heroes        the attacker's: deployed_at, ability_used, ability_at (the last press)
What the input also needs from the time before:
    first_deploy, last_action    ticks; stages_done, queued: opening stages used, actions chosen but not yet sent
    units         earlier: [tick, hp] about half a second ago, for how fast it loses HP
    buildings     destroyed_at, for those that explode a moment after
    zones         noticed: when the attacker first saw it, for the time left until a blast hits
    fallen        the attacker's heroes that died: where, and revive_at when a Revive is on its way
    freezes_cast, last_deploys   the attacker's latest Freezes [tick, x, y] and drops [x, y]
    released      defenders that came out of the Clan Castle and the Town Hall; guardian_awake; revealed (teslas)
    death_blasts, death_freezes  what dead defenders left behind and still acts
    raged_before  defenses inside an enemy rage at the look before: the damage in the King's aura lags one look behind
"""
from __future__ import annotations

from . import documents, features
from .constants import HEROES, MAX_TICKS, battle_end
from .gym_env import ClashGymEnv


def take(env: ClashGymEnv) -> dict:
    """The moment env's last observation shows."""
    e, seen = env.engine, env.static

    def what(data):
        return {"type": data, "name": HEROES.get(data) or env.game_data.name(data)}

    buildings, defenses, units = [], [], []
    for i, row in e._buildings.items():
        buildings.append({"id": i, **what(row["dataId"]), "hp": row["hp"], "max_hp": row["maxHp"]})
        if i in seen.destroyed_seen:
            buildings[-1]["destroyed_at"] = seen.destroyed_seen[i]
    for i, state in e.defense_states.items():
        special = {"frozen_since": seen.frozen_since.get(i) if state["frozen"] else None, "spent": state.get("spent") or None,
                   "tier": state.get("tier")}
        if any(v is not None for v in special.values()):
            defenses.append({"id": i, **{k: v for k, v in special.items() if v is not None}})
    for a in e._actors:
        unit = {"id": a["id"], **what(a["data"]), "x": a["x"], "y": a["y"], "hp": a["hp"], "max_hp": a["max_hp"]}
        look = e.visuals.get(a["id"])
        if look:
            unit.update(side="defender" if look["team"] == 1 else "attacker", level=look["level"], flying=look["airborne"],
                        target=look["target"])
        samples = [s for s in getattr(seen, "_hp_hist", {}).get(a["id"], []) if s[0] < e.tick]
        if samples:
            unit["earlier"] = list(next((s for s in reversed(samples) if s[0] <= e.tick - 31), samples[0]))
        units.append(unit)
    active = {s["id"] for s in e._spells}
    zones = [{"id": s["id"], **what(s["data"]), "x": s["x"], "y": s["y"], "radius": s["radius"], "since": e.spell_log[s["id"]][4],
              "active": True, "noticed": seen.spell_seen.get(s["id"])} for s in e._spells]
    zones += [{"id": i, **what(data), "x": x, "y": y, "radius": radius, "since": first, "active": False}
              for i, (data, x, y, radius, first) in e.spell_log.items() if i not in active and data in seen.freeze_spells]
    return {
        "tick": e.tick, "first_deploy": e.first_deploy_tick, "last_action": env.last_action_tick,
        "stars": e.stars, "destruction": e.destruction, "traps_known": env.known,
        "stages_done": sorted(env.stage_done), "queued": [list(a) for a in env.buffer],
        "stock": [{**what(i), "left": n} for i, n in sorted(e.inventory.items())], "siege_used": e.siege_used,
        "heroes": [{**what(h), "deployed_at": e.hero_deployed_at.get(h), "ability_used": env.ability_count[h],
                    "ability_at": env.ability_last[h]} for h in env.heroes],
        "fallen": [{"id": i, **what(data), "x": x, "y": y, "revive_at": e._revive_cast.get(i)}
                   for i, (data, x, y) in e.fallen_heroes().items()],
        "freezes_cast": [list(f) for f in e.own_freezes if e.tick - f[0] < features.FREEZE_SHOW_TICKS],
        "last_deploys": [list(p) for p in e.recent_deploys[-8:]],
        "released": {place: sorted(s["units"]) for place, s in seen.spawners.items()},
        "guardian_awake": bool(seen.guardian and seen.guardian["woken"]), "revealed": sorted(seen.revealed),
        "death_blasts": [list(b) for b in seen.unit_blasts], "death_freezes": [list(f) for f in seen.freezes],
        "raged_before": sorted(seen.raged_before), "zones": zones, "beams": [{"from": b["source"], "to": b["target"], "x": b["x"], "y": b["y"],
                                   "since": e.beam_since[b["source"], b["target"]]} for b in e.beams],
        "defenses": defenses, "units": units, "buildings": buildings,
    }


def observe(document: dict, moment: dict, vocab: dict) -> tuple[dict, dict]:
    """The model's input at that moment: (observation, action masks), as ClashGymEnv gives them. vocab: Policy.vocab."""
    m = moment
    env = ClashGymEnv([document], None, items=vocab["items"], heroes=vocab["heroes"], swipes=vocab["swipes"], stages=vocab["stages"])
    e, env.layout_index = env.engine, 0
    e.hidden_known = env.known = m["traps_known"]
    e.tick, e.first_deploy_tick = m["tick"], None
    e._begin(documents.build(document))
    env._begin()
    seen = env.static

    # what the game shows
    e.first_deploy_tick, e.end, e.finished = m["first_deploy"], min(MAX_TICKS, battle_end(m["first_deploy"])), False
    e.stars, e.destruction = m["stars"], m["destruction"]
    e._buildings = {b["id"]: {"id": b["id"], "dataId": b["type"], "hp": b["hp"], "maxHp": b["max_hp"]} for b in m["buildings"]}
    e.defense_states = {d["id"]: {"frozen": "frozen_since" in d, "spent": d.get("spent", False), "tier": d.get("tier")}
                        for d in m["defenses"]}
    e._actors = [{"id": u["id"], "data": u["type"], "x": u["x"], "y": u["y"], "hp": u["hp"], "max_hp": u["max_hp"]} for u in m["units"]]
    e.visuals = {u["id"]: {"team": int(u["side"] == "defender"), "level": u["level"], "airborne": u["flying"], "target": u["target"]}
                 for u in m["units"] if "side" in u}
    e._spells = [{"id": z["id"], "data": z["type"], "x": z["x"], "y": z["y"], "radius": z["radius"]} for z in m["zones"] if z["active"]]
    e.spell_log = {z["id"]: (z["type"], z["x"], z["y"], z["radius"], z["since"]) for z in m["zones"]}
    e.beams = [{"source": b["from"], "target": b["to"], "x": b["x"], "y": b["y"]} for b in m["beams"]]
    e.beam_since = {(b["from"], b["to"]): b["since"] for b in m["beams"]}
    e.inventory, e.siege_used = {s["type"]: s["left"] for s in m["stock"]}, m["siege_used"]
    for h in m["heroes"]:
        env.ability_count[h["type"]], env.ability_last[h["type"]] = h["ability_used"], h["ability_at"]
        if h["deployed_at"] is not None:
            e._heroes_on_field.add(h["type"])
            e.hero_deployed_at[h["type"]] = h["deployed_at"]

    # what happened before
    env.last_action_tick, env.stage_done, env.buffer = m["last_action"], set(m["stages_done"]), [tuple(a) for a in m["queued"]]
    e._hero_spots = {f["id"]: (f["type"], f["x"], f["y"]) for f in m["fallen"]}
    e._revive_cast = {f["id"]: f["revive_at"] for f in m["fallen"] if f["revive_at"] is not None}
    e.own_freezes, e.recent_deploys = m["freezes_cast"], m["last_deploys"]
    seen._hp_hist = {u["id"]: [tuple(u["earlier"])] for u in m["units"] if "earlier" in u}
    seen.destroyed_seen = {b["id"]: b["destroyed_at"] for b in m["buildings"] if "destroyed_at" in b}
    seen.frozen_since = {d["id"]: d["frozen_since"] for d in m["defenses"] if "frozen_since" in d}
    seen.spell_seen = {z["id"]: z["noticed"] for z in m["zones"] if z.get("noticed") is not None}
    seen.unit_blasts, seen.freezes = [tuple(b) for b in m["death_blasts"]], [tuple(f) for f in m["death_freezes"]]
    for place, ids in m["released"].items():
        seen.spawners[place]["units"] = set(ids)
    seen.residents = {u["id"] for u in m["units"] if not any(u["id"] in ids for ids in m["released"].values())}
    seen.residents_closed = m["first_deploy"] is not None
    if seen.guardian:
        seen.guardian["woken"] = m["guardian_awake"]
    for i in m["revealed"]:
        seen.reveal(i)
    seen.raged = frozenset(m["raged_before"])
    return env._observation(), env.action_masks()
