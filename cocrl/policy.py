"""Load a trained network and let it choose what to do, one decision at a time.

    policy = Policy("weights/o3.pt")
    policy.reset()                                      # before every battle: an empty memory
    action = policy.act(obs, env.action_masks())        # obs: what ClashGymEnv.reset() and step() return
    obs, _, done, _, _ = env.step(action)

An action is drawn part by part, each part given the ones before it: what to do; for a spell, whether it goes to a target
or to a free tile; the tile and the spot inside it, or the target and the offset from it; the end of a line of troops and
how many; the directions of an opening stage; and how long to wait before the next decision. Every part is drawn every
time; the environment ignores those the chosen kind of action does not use. The masks rule out what the game would refuse:
troops outside the deploy area, spells that are used up, an ability that is not ready.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .gym_env import DEPLOY, REVIVE_KIND, SPELL_KIND, SWIPE_KIND
from .model import ClashNet, masked_logits

OBS_KEYS = ("planes", "buildings", "buildings_mask", "units", "units_mask", "scalars")


class Policy:
    def __init__(self, checkpoint, device: str | None = None, *, temperature: float = 0.5):
        """temperature: below 1 makes where things go (tile, spot, target, offset, direction) less random; what to do and
        when is drawn as the network says."""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        saved = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.net = ClashNet(**saved["config"])
        self.net.load_state_dict(saved["model"])
        self.net.to(self.device).eval()
        self.vocab = saved["vocab"]              # the items, heroes, swipes and stages its outputs stand for, in order
        # Waits counted wait_weight times in the training's loss, because they are most of the decisions. Adding this to
        # "wait" when playing undoes it; without it the model acts far too early.
        self.wait_bias = math.log(1.0 / saved["wait_weight"])
        self.temperature = temperature
        self.reset()

    def reset(self):
        """Forget the battle: call it before every new one."""
        self.memory = self.net.initial_state(1, self.device)

    @torch.no_grad()
    def act(self, obs: dict, masks: dict) -> dict:
        net, soft = self.net, self.temperature
        x, tokens, _, core, self.memory = net.encode({k: self._tensor(obs[k]).float() for k in OBS_KEYS}, self.memory)

        logits = net.type_logits(core).float()
        logits[:, 0] += self.wait_bias
        what = self._draw(logits, masks["type"])
        kind = int(masks["type_kind"][int(what)])
        c = net.cond(core, what)

        # A spell: a target or a free tile. Revive always has a target (a fallen hero); the rest never has one.
        targets = np.array(masks["target_revive" if kind == REVIVE_KIND else "target_spell"], bool)
        aimed = kind == REVIVE_KIND or (kind == SPELL_KIND and bool(targets.any()))
        aim = int(self._draw(net.aim_logits(c), [kind != REVIVE_KIND, aimed]))
        aim = 1 if kind == REVIVE_KIND else aim if kind == SPELL_KIND else 0
        if not targets.any():
            targets[0] = True                    # nothing to aim at: any choice, it is not used

        ground = masks["tile"] if kind in (DEPLOY, SWIPE_KIND) else None        # spells may go on any tile
        tile = self._draw(net.tile_logits(x, c) / soft, ground)
        sub = self._draw(net.sub_logits(x, c, tile) / soft)
        target = self._draw(net.target_logits(tokens, c) / soft, targets)
        offset = self._draw(net.offset_logits(tokens, c, target) / soft)
        wait = self._draw(net.wait_logits(c))
        end = self._draw(net.end_logits(x, c, tile) / soft, masks["tile"])
        count = self._draw(net.count_logits(c), masks["count"][int(what)])
        dir1 = self._draw(net.dir_logits(x, c) / soft)
        dir2 = self._draw(net.dir2_logits(x, c, dir1) / soft)
        return {"type": int(what), "aim": aim, "tile": int(tile), "sub": int(sub), "target": int(target),
                "offset": int(offset), "wait": int(wait), "end": int(end), "count": int(count), "dir": int(dir1),
                "dir2": int(dir2)}

    def _tensor(self, value):
        return torch.as_tensor(np.asarray(value)[None], device=self.device)

    def _draw(self, logits, allowed=None):
        if allowed is not None:
            logits = masked_logits(logits, self._tensor(allowed))
        return torch.distributions.Categorical(logits=logits.float()).sample()
