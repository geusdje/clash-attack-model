"""Let the model attack a base: run several battles in the engine and record them as one JSON file.

    python -B scripts/battle_viewer.py weights/o3.pt [--layout example/base.json] [--battles 16] [--workers 4]
                                       [--device cpu] [--normal] [--out replays/<name>.json]

The model plays the whole battle from the first decision, each battle with its own seed. Recorded every half second of
battle: the buildings' health, every unit (side, type, level, health, facing, target), the spell zones, stars and
destruction; besides that each building's level, mode and direction, and every action the model takes. The quickest
3-star battle and the worst one come first. Needs the engine and the game's tables: see README.md and paths.json.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FRAME_TICKS = 31                 # a frame every half second
HEROES = {28000007: "Dragon Duke", 28000001: "Archer Queen", 28000000: "Barbarian King", 28000002: "Grand Warden"}
GUARDIANS = {4000170: "Smasher", 4000183: "Logger", 4000169: "Longshot"}
SKYWAGON, TOTEM = 4000188, 4000175   # Air Troop Launcher; the unit a Totem Spell leaves (14000 HP, until it falls)
# Units marked for their own colour: Ruin Witch, Air Troop Launcher, Totem. What they summon stays a plain troop.
SPELLS = ("Freeze", "Revive", "Totem Spell", "Skeleton Spell")
# hero ability zones the engine reports
HERO_ZONES = {"Blizzard Axe Aura": "Barbarian King: Blizzard Axe", "Earthquake Boots Spell": "Barbarian King: Earthquake Boots",
              "Heroic Torch Aura": "Grand Warden: Heroic Torch", "Healing Tome Aura": "Grand Warden: Healing Tome"}
# spells the base's Spell Towers cast
TOWER_ZONES = {"Spell Tower Invisibility": "Invisibility", "Spell Tower Poison": "Poison", "Spell Tower Rage": "Rage",
               "Spell Tower Earthquake": "Earthquake"}
_W = {}


def _start(checkpoint, device):
    import torch
    from cocrl.engine import open_pool
    from cocrl.gamedata import GameData
    from cocrl.policy import Policy
    if device == "cpu":
        torch.set_num_threads(2)
    _W["pool"] = open_pool(1).__enter__()
    _W["gd"] = GameData()
    _W["policy"] = Policy(checkpoint, device)


def _building_look(gd, entry):
    """What a building's picture depends on: level, second mode (multi Inferno, X-Bow on air...), direction, the
    Spell Tower's spell, the Crafting Station's defense in use and its level."""
    from cocrl import crafted
    look = {"lvl": int(entry.get("lvl", 0)) + 1}
    if "attack_mode" in entry:
        look["alt"] = int(bool(entry["attack_mode"]))
    if "aim_angle" in entry:
        look["aim"] = int(entry["aim_angle"])
    if "attack_mode_weapon" in entry:
        look["weapon"] = int(entry["attack_mode_weapon"])
    st = crafted.stats(entry)
    if st:
        aid, rows = next((a, r) for a, (n, r) in crafted._table("seasonal_defense_archetypes", 103_000_000).items() if n == st["name"])
        total = sum((m.get("slot") or {}).get("cnt", 0) + 1 for arch in entry.get("m_archetypes", [])
                    if arch.get("m_pArchetypeData") == aid for m in arch.get("m_modules", []))
        limits = [int(t) for t in (rows[0].get("TotalModuleLevelThresholds") or "").split(";") if t]
        look.update(craft=st["name"], craft_lvl=1 + sum(total >= t for t in limits))
    return look


def _battle(job):
    import torch
    from cocrl import documents
    from cocrl.env import HERO_TRACK_TICKS, REVIVE
    from cocrl.gym_env import ABILITY, MIN_SWIPE, REVIVE_KIND, SPELL_KIND, STAGE2_KIND, STAGE_KIND, SWIPE_KIND, ClashGymEnv
    path, seed, normal = job                           # normal mode: without the Minus One modifier
    gd, policy = _W["gd"], _W["policy"]
    torch.manual_seed(seed)                            # the model samples its moves: the same seed, the same battle
    v = policy.vocab
    items, heroes, swipes, stages = v["items"], v["heroes"], v.get("swipes", []), v.get("stages", [])
    doc = documents.load(path, strip_modifier=normal)
    env = ClashGymEnv([doc], _W["pool"], game_data=gd, items=items, heroes=heroes, swipes=swipes, stages=stages)
    obs, _ = env.reset(options={"layout": 0, "battle_seed": seed, "traps_known": True})
    e = env.engine
    order = sorted(e._buildings)
    centre = {b["id"]: (b["cx"], b["cy"]) for b in env.static.buildings}
    frames, actions, last = [], [], [-FRAME_TICKS]
    casts, zone_own, names = [], {}, {}                # our spell casts (tick, name, x, y); spell zone id -> ours?

    def nm(data):
        if data not in names:
            names[data] = gd.name(data) or ""
        return names[data]

    def own_zone(z):
        # a spell zone is ours if we cast that spell there just before; hero abilities (King, Warden...) are not
        if z["id"] not in zone_own:
            zone_own[z["id"]] = any(c[1] == nm(z["data"]) and 0 <= e.tick - c[0] <= 250 and math.hypot(c[2] - z["x"], c[3] - z["y"]) <= 5
                                    for c in casts)
        return zone_own[z["id"]]
    absorb = e._absorb
    facing, kinds = {}, {}                             # unit id -> angle the engine reports; unit data id -> name

    def name(i):
        return HEROES.get(i) or gd.name(i) or str(i)

    def record(state):
        absorb(state)
        visual = state.get("actorVisualFrame")
        if visual:
            facing.clear()
            facing.update((r[0], r[4]) for r in visual[1])
        if e.tick - last[0] >= FRAME_TICKS:
            snapshot()

    def snapshot():
        last[0] = e.tick
        units = []
        for a in e._actors:
            if a["hp"] is not None and a["hp"] <= 0:
                continue
            vis = e.visuals.get(a["id"], {})
            team = vis.get("team", 0 if a["id"] >= 501000010 else 1)
            kinds.setdefault(a["data"], nm(a["data"]))
            hero = HEROES.get(a["data"], "") or GUARDIANS.get(a["data"], "")
            frac = (a["hp"] / a["max_hp"]) if a["hp"] is not None and a["max_hp"] else 1.0
            units.append([round(a["x"], 2), round(a["y"], 2), int(team == 0), hero, round(frac, 2),
                          "w" if nm(a["data"]) == "Ruin Witch" else "k" if a["data"] == SKYWAGON
                          else "t" if a["data"] == TOTEM else "g" if a["data"] in GUARDIANS else "",
                          a["id"], a["data"], vis.get("level", 0), facing.get(a["id"], -1), vis.get("target", -1),
                          int(vis.get("airborne", False))])
        hp = [round(e._buildings[i]["hp"] / e._buildings[i]["maxHp"], 2) if e._buildings[i]["maxHp"] else 1.0 for i in order]
        sp = [[round(s["x"], 1), round(s["y"], 1), round(s["radius"] or 2.0, 1), nm(s["data"]) or "Spell"]
              for s in e._spells if own_zone(s)]
        hz = [[round(s["x"], 1), round(s["y"], 1), round(s["radius"] or 2.0, 1), HERO_ZONES[nm(s["data"])]]
              for s in e._spells if nm(s["data"]) in HERO_ZONES]
        ez = [[round(s["x"], 1), round(s["y"], 1), round(s["radius"] or 2.0, 1), TOWER_ZONES[nm(s["data"])],
               e.spell_log[s["id"]][4] if s["id"] in e.spell_log else e.tick] for s in e._spells if nm(s["data"]) in TOWER_ZONES]
        frames.append({"t": e.tick, "d": e.destruction, "s": e.stars, "b": hp, "u": units, "sp": sp, "hz": hz, "ez": ez})
    e._absorb = record

    def step(n=1, report=True):
        """engine.step, stopped at every frame's tick: a long step, above all run_to_end once nothing is left to
        cast, would otherwise leave no frames. Steps that follow the heroes (Revive in stock) are short and stay as
        they are, so the model sees what it sees without recording."""
        target = min(e.tick + max(0, int(n)), e.end)
        while target > e.tick and not e.done:
            tracking = bool(e._heroes_on_field) and e.inventory.get(REVIVE, 0) > 0
            stop = e.tick + HERO_TRACK_TICKS if tracking else max(last[0] + FRAME_TICKS, e.tick + 1)
            e._absorb(e._live(min(target, stop)))
        return e._report() if report else None
    e.step = step                                      # run_to_end goes through it too

    policy.reset()
    done, steps = False, 0
    while not done and steps < 600:
        masks = env.action_masks()
        a = policy.act(obs, masks)
        t, tick = a["type"], e.tick
        cast = None
        if t and masks["type"][t] and int(masks["type_kind"][t]) in (SPELL_KIND, REVIVE_KIND):
            dec = env._decode(t, a, masks)
            if dec:
                spell, x, y = name(items[t - 1]), dec[2], dec[3]
                who = ""
                if int(masks["type_kind"][t]) == REVIVE_KIND:
                    fallen = list(e.fallen_heroes().values())
                    if fallen:
                        who = HEROES.get(min(fallen, key=lambda v: (v[1] - x) ** 2 + (v[2] - y) ** 2)[0], "")
                cast = (tick, spell, x, y, who)
                casts.append(cast[:4])
        queen_at = None
        if t and masks["type"][t] and int(masks["type_kind"][t]) == ABILITY and heroes[t - 1 - len(items)] == 28000001:
            q = next((u for u in e._actors if u["data"] == 28000001 and (u["hp"] or 0) > 0
                      and e.visuals.get(u["id"], {}).get("team", 0 if u["id"] >= 501000010 else 1) == 0), None)
            if q:
                tgt = e.visuals.get(q["id"], {}).get("target")
                aim = centre.get(tgt) or next(((u["x"], u["y"]) for u in e._actors if u["id"] == tgt), None)
                if aim is None:                         # no target seen: the nearest standing building
                    standing = [c for i, c in centre.items() if (e._buildings.get(i, {}).get("hp") or 1) > 0]
                    aim = min(standing, key=lambda c: (c[0] - q["x"]) ** 2 + (c[1] - q["y"]) ** 2) if standing else None
                if aim:
                    queen_at = (round(q["x"], 1), round(q["y"], 1), round(aim[0], 1), round(aim[1], 1))
        obs, _, done, _, _ = env.step(a)
        steps += 1
        if not t or not masks["type"][t]:
            continue
        kind = int(masks["type_kind"][t])
        if kind in (STAGE_KIND, STAGE2_KIND):
            stage = stages[t - 1 - len(items) - len(heroes) - len(swipes)]
            label = {"duke": "opening: Dragon Duke", "queen": "opening: Archer Queen", "line": "opening: main army"}[stage]
            for k, (st, act) in enumerate(getattr(env, "last_stage", [])):
                actions.append({"t": st, "what": label if k == 0 else "", "unit": name(act[1]), "x": round(act[2], 1),
                                "y": round(act[3], 1)})
        elif kind == ABILITY:
            entry = {"t": tick, "what": "ability", "unit": name(heroes[t - 1 - len(items)])}
            if heroes[t - 1 - len(items)] == 28000001 and queen_at:         # the Giant Arrow: Queen -> her target, on
                entry.update(qx=queen_at[0], qy=queen_at[1], tx=queen_at[2], ty=queen_at[3])   # 40 tiles past it
            actions.append(entry)
        elif kind == SWIPE_KIND:
            actions.append({"t": tick, "what": f"line x{a['count'] + MIN_SWIPE}", "unit": name(swipes[t - 1 - len(items) - len(heroes)]),
                            "x": a["tile"] // 50 + .5, "y": a["tile"] % 50 + .5, "x1": a["end"] // 50 + .5, "y1": a["end"] % 50 + .5})
        elif cast:
            entry = {"t": tick, "what": "cast", "unit": cast[1], "x": round(cast[2], 1), "y": round(cast[3], 1)}
            if kind == REVIVE_KIND:
                entry.update(what="revive", unit=cast[4] or "Revive", who=cast[4])
            actions.append(entry)
        else:
            x, y = a["tile"] // 50 + (a.get("sub", 55) // 10 + .5) / 10, a["tile"] % 50 + (a.get("sub", 55) % 10 + .5) / 10
            actions.append({"t": tick, "what": "cast" if kind == SPELL_KIND else "deploy", "unit": name(items[t - 1]), "x": round(x, 1), "y": round(y, 1)})
    if frames[-1]["t"] != e.tick:
        snapshot()                                                     # the last frame
    buildings = []
    targets = {b["id"]: b["targets"] for b in env.static.buildings}       # an Inferno in multi mode hits 6 at once
    for i in order:
        row, placed = e._buildings[i], e._layout.get(i, {})
        size = gd.size(row["dataId"]) or (1, 1)
        en = gd.name(row["dataId"]) or str(row["dataId"])
        # two groups of dangerous defenses, for their own colours: Revenge Tower and Monolith; the Crafting Station, Firecracker,
        # Super Wizard Tower and the multi-mode Inferno Tower
        grp = ("A" if en in ("Revenge Tower", "Monolith") else
               "B" if en in ("Crafting Station", "Firecracker Tower", "Super Wizard Tower")
               or (en == "Inferno Tower" and targets.get(i, 1) > 1) else "")
        buildings.append({"x": placed.get("x", 0), "y": placed.get("y", 0), "w": size[0], "h": size[1],
                          "name": en,
                          "data": row["dataId"], "grp": grp, "id": i, **_building_look(gd, placed)})
    deploys = [a["t"] for a in actions if a["what"] not in ("ability", "revive") and a["unit"] not in SPELLS]
    out = {"seed": seed, "t0": min(deploys) if deploys else frames[0]["t"], "stars": e.stars, "destruction": e.destruction, "seconds": e.battle_seconds(),
           "bonus": round(e.three_star_bonus(), 2), "buildings": buildings, "units": {str(k): v for k, v in kinds.items()}, "frames": frames, "actions": actions,
           "deploy": e.deploy_area.astype(int).tolist()}
    env.close()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--layout", default=str(ROOT / "example" / "base.json"), help="the battle document: the base and the army")
    ap.add_argument("--battles", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="the file to write (default: replays/<model>_<base>.json)")
    ap.add_argument("--seed", type=int, default=4000, help="the first battle's seed; the others count up from it")
    ap.add_argument("--normal", action="store_true", help="normal mode: the base without the Minus One battle modifier")
    args = ap.parse_args()
    from cocrl import config
    from cocrl.engine import docker_image
    try:
        config.check()
        docker_image()                                 # imported once here, not by every worker
    except (FileNotFoundError, RuntimeError) as problem:
        sys.exit(str(problem))
    layout, model = Path(args.layout), Path(args.checkpoint).stem
    jobs = [(str(layout), args.seed + k, args.normal) for k in range(args.battles)]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_start, initargs=(args.checkpoint, args.device)) as ex:
        results = list(ex.map(_battle, jobs))
    wins = [r for r in results if r["stars"] == 3]
    best = min(wins, key=lambda r: r["seconds"] or 999) if wins else max(results, key=lambda r: (r["stars"], r["destruction"]))
    worst = min(results, key=lambda r: (r["stars"], r["destruction"]))
    best["label"] = "Fastest 3-star" if wins else "Best (no 3-star)"
    worst["label"] = "Worst"
    stars = [r["stars"] for r in results]
    summary = (f"Base: {layout.stem}. Model: {model}. "
               f"{len(results)} battles: {stars.count(3)} three-star, {stars.count(2)} two-star, {stars.count(1)} one-star, {stars.count(0)} no star. "
               f"Mean destruction {sum(r['destruction'] for r in results) / len(results):.1f}%")
    if args.normal:
        summary = "Normal mode (no Minus One). " + summary
    rest = [r for r in results if r is not best and r is not worst]
    for k, r in enumerate(rest, 1):
        r["label"] = f"Battle {k}"
    battles = [best] + ([worst] if worst is not best else []) + rest
    title = layout.stem + (" (normal mode)" if args.normal else "")
    out = Path(args.out) if args.out else ROOT / "replays" / f"{model}_{layout.stem}{'_normal' if args.normal else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": title, "summary": summary, "battles": battles}, ensure_ascii=False,
                              separators=(",", ":")), encoding="utf-8")
    print(summary)
    print(f"battle file: {out}")


if __name__ == "__main__":
    main()
