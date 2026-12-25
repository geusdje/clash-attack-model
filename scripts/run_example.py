"""What does the model want to do at one moment of a battle? Reads the example and prints it.

    python scripts/run_example.py                             the ready-made input: needs no engine and no game tables
    python scripts/run_example.py --from-json                 makes that input from the JSON first: needs the game's tables
    python scripts/run_example.py --weights weights/u95.pt    the other model

    example/base.json     the battle's document: the base with its levels, the attacker's army
    example/moment.json   one moment of that battle: the state of every building and unit (cocrl/moment.py explains it)
    example/input.npz     the same moment as the model's input, and what each model remembers of the battle so far
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cocrl import documents                                                                        # noqa: E402
from cocrl.constants import TICK_MS, WALL                                                          # noqa: E402
from cocrl.features import MAX_BUILDINGS                                                           # noqa: E402
from cocrl.gym_env import (AIM_TARGET, DEPLOY, OFFSET_SIDE, OFFSET_STEP, REVIVE_KIND, SPELL_KIND,  # noqa: E402
                           SWIPE_KIND, WAIT_TICKS)
from cocrl.model import N, masked_logits                                                           # noqa: E402
from cocrl.policy import OBS_KEYS, Policy                                                          # noqa: E402


def tensor(value):
    return torch.as_tensor(np.asarray(value)[None])


@torch.no_grad()
def wishes(policy: Policy, obs: dict, masks: dict, top: int):
    """The likeliest actions: [(chance, action, (x, y) or None, token aimed at or None)], each at its likeliest place, and
    the chances of how long it waits after the first one."""
    net = policy.net
    x, tokens, _, core, _ = net.encode({k: tensor(obs[k]).float() for k in OBS_KEYS}, policy.memory)
    logits = net.type_logits(core).float()
    logits[:, 0] += policy.wait_bias
    chances = torch.softmax(masked_logits(logits, tensor(masks["type"])), -1)[0]
    token_xy = np.concatenate([obs["buildings"][:, 2:4], obs["units"][:, 2:4]]) * N
    out = []
    for action in chances.argsort(descending=True)[:top].tolist():
        kind, c, place, aimed = int(masks["type_kind"][action]), net.cond(core, torch.tensor([action])), None, None
        targets = masks["target_revive" if kind == REVIVE_KIND else "target_spell"]
        if kind == REVIVE_KIND or (kind == SPELL_KIND and targets.any() and int(net.aim_logits(c).argmax()) == AIM_TARGET):
            aimed = int(masked_logits(net.target_logits(tokens, c), tensor(targets)).argmax())
            place = token_xy[aimed]
            if kind == SPELL_KIND:
                offset = int(net.offset_logits(tokens, c, torch.tensor([aimed])).argmax())
                place = place + (np.array(divmod(offset, OFFSET_SIDE)) - OFFSET_SIDE // 2) * OFFSET_STEP
        elif kind in (DEPLOY, SPELL_KIND, SWIPE_KIND):
            where = net.tile_logits(x, c)
            tile = (where if kind == SPELL_KIND else masked_logits(where, tensor(masks["tile"]))).argmax(-1)
            place = np.array(divmod(int(tile), N)) + (np.array(divmod(int(net.sub_logits(x, c, tile).argmax()), 10)) + 0.5) / 10
        out.append((float(chances[action]), action, place, aimed))
    waits = torch.softmax(net.wait_logits(net.cond(core, torch.tensor([out[0][1]]))).float(), -1)[0]
    return out, waits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(ROOT / "weights" / "o3.pt"))
    ap.add_argument("--from-json", action="store_true", help="make the input from base.json and moment.json")
    ap.add_argument("--top", type=int, default=6, help="how many actions to print")
    args = ap.parse_args()

    document = documents.load(ROOT / "example" / "base.json")
    moment = json.loads((ROOT / "example" / "moment.json").read_text(encoding="utf-8"))
    policy = Policy(args.weights, "cpu")
    saved = np.load(ROOT / "example" / "input.npz")
    obs = {k: saved[k] for k in OBS_KEYS}
    masks = {k.removeprefix("mask_"): saved[k] for k in saved.files if k.startswith("mask_")}
    if args.from_json:
        from cocrl.moment import observe
        try:
            made, made_masks = observe(document, moment, policy.vocab)
        except FileNotFoundError as problem:
            sys.exit(str(problem))
        same = all(np.array_equal(made[k], obs[k]) for k in obs) and all(np.array_equal(made_masks[k], masks[k]) for k in masks)
        print("Input made from the JSON:", "the same numbers as in input.npz." if same else "not the same as input.npz.")
        obs, masks = made, made_masks
    memory = f"memory_{Path(args.weights).stem}"
    if memory in saved.files:                # it has watched the battle up to here; a new battle starts with zeros
        policy.memory = torch.from_numpy(saved[memory])

    units = [u for u in moment["units"] if u["hp"] is None or u["hp"] > 0]
    ours = sum(u["side"] == "attacker" for u in units)
    print(f"{(moment['tick'] - moment['first_deploy']) * TICK_MS / 1000:.0f} s into the battle: {moment['destruction']}% destroyed, "
          f"{ours} of our units and {len(units) - ours} defenders on the map.")
    print("The model's input:", ", ".join(f"{k} {'x'.join(map(str, obs[k].shape))}" for k in ("planes", "buildings", "units", "scalars")))

    # names: of the actions, and of the tokens a spell can be aimed at (buildings without walls, then units, then fallen heroes)
    v, called = policy.vocab, {row["type"]: row["name"] for part in ("stock", "heroes") for row in moment[part]}
    items, swipes = ([called.get(i, f"item {i}") for i in v[k]] for k in ("items", "swipes"))     # other armies' items: never chosen here
    actions = (["wait"] + items + [f"ability of the {called[h]}" for h in v["heroes"]] + [f"a line of {name}" for name in swipes]
               + [f"opening: {stage}" for stage in v["stages"]])
    called = {row["id"]: row["name"] for row in moment["buildings"]}
    aimed_at = [called[b["id"]] for b in documents.full_level(document)["buildings"] if b["data"] != WALL][:MAX_BUILDINGS]
    aimed_at += [None] * (MAX_BUILDINGS - len(aimed_at)) + [u["name"] for u in units] + [f"fallen {f['name']}" for f in moment["fallen"]]
    wanted, waits = wishes(policy, obs, masks, args.top)
    print(f"\nWhat {Path(args.weights).stem} wants to do now:")
    for chance, action, place, token in wanted:
        if chance < 0.005:
            continue
        where = "" if place is None else f" at ({place[0]:.1f}, {place[1]:.1f})" + ("" if token is None else f", aimed at: {aimed_at[token]}")
        print(f"  {chance:4.0%}  {actions[action]}{where}")
    likely = waits.argsort(descending=True)[:3].tolist()
    print(f"After \"{actions[wanted[0][1]]}\" it looks again in", ", ".join(f"{WAIT_TICKS[w] * TICK_MS / 1000:.2f} s ({waits[w]:.0%})" for w in likely))


if __name__ == "__main__":
    main()
