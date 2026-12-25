"""The policy / value network.

Trunk
  map      dilated ResNet over the input planes, 50 x 50 kept (no downsampling: 0.1-tile placement needs it)
  tokens   160 building + 128 unit tokens + 1 global (scalars) token; every building / unit token also gets the
           CNN features sampled at its own position, then a transformer over all of them
  memory   a GRU cell over decisions: what happened earlier in the battle
Heads, chosen in order, each conditioned on the choices before it:
  type (wait / item / hero ability / swipe / opening stage)
  aim     spells: 0 a tile, 1 a target token (Revive always a fallen hero)
  tile    fully convolutional 50 x 50, then sub: 0.1-tile offset 10 x 10           (troops, heroes, siege, free spells)
  target  pointer over the 288 building + unit tokens, then offset: 41 x 41 of 0.2 tiles around it (aimed spells),
          x and y picked independently (2 x 41 outputs)
  wait    one of WAIT_TICKS
  end     a line of troops: the tile it ends on; count: how many
  dir     an opening stage: its direction; dir2: the line's end
The value head (the score it expects) was only used in training; its weights are part of the checkpoints. Masks are applied
by the caller with masked_logits().
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import features

N = features.N
NB, NU = features.MAX_BUILDINGS, features.MAX_UNITS
N_TOKENS = NB + NU                        # pointer targets: buildings first, then units


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~mask.bool(), torch.finfo(logits.dtype).min)


class ResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, ch), nn.GroupNorm(8, ch)

    def forward(self, x):
        y = F.gelu(self.n1(self.c1(x)))
        return F.gelu(x + self.n2(self.c2(y)))


def mlp(i, h, o, dropout: float = 0.0):
    layers = [nn.Linear(i, h), nn.GELU()] + ([nn.Dropout(dropout)] if dropout else []) + [nn.Linear(h, o)]
    return nn.Sequential(*layers)


def widen_planes(state: dict, n_planes: int) -> dict:
    """A checkpoint saved with fewer input planes (planes are only ever appended): the stem's weights for the new planes
    start at zero, so the network computes exactly what it did."""
    w = state.get("stem.0.weight")
    if w is not None and w.shape[1] < n_planes:
        pad = torch.zeros(w.shape[0], n_planes - w.shape[1], *w.shape[2:], dtype=w.dtype, device=w.device)
        state = dict(state, **{"stem.0.weight": torch.cat([w, pad], 1)})
    return state


class ClashNet(nn.Module):
    def __init__(self, n_types: int, n_scalars: int, *, ch: int = 64, blocks: int = 8, d: int = 128,
                 hidden: int = 256, layers: int = 3, n_wait: int = 10, offset_side: int = 41, dropout: float = 0.1,
                 n_count: int = 0, end_geo: bool = False, n_dirs: int = 0):
        super().__init__()
        self.hidden = hidden
        # map
        self.stem = nn.Sequential(nn.Conv2d(len(features.PLANES), ch, 3, padding=1), nn.GELU())
        self.blocks = nn.ModuleList(ResBlock(ch, (1, 2, 4, 8)[i % 4]) for i in range(blocks))
        # tokens
        self.b_vocab = nn.Embedding(256, 32)
        self.b_group = nn.Embedding(len(features.GROUP_NAMES) + 1, 16)
        self.b_proj = nn.Linear(32 + 16 + features.BUILDING_FEATURES - 2, d)
        self.u_vocab = nn.Embedding(512, 32)
        self.u_proj = nn.Linear(32 + features.UNIT_FEATURES - 1, d)
        self.at_map = nn.Linear(ch, d)                     # CNN features at a token's position
        self.s_proj = mlp(n_scalars, d, d)
        self.kind = nn.Embedding(3, d)                     # building / unit / global
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        # fusion + memory
        self.fuse = mlp(2 * ch + 2 * d, hidden, hidden, dropout)
        self.gru = nn.GRUCell(hidden, hidden)
        self.to_map = nn.Linear(hidden, ch)
        # heads
        self.type_emb = nn.Embedding(n_types, hidden)
        self.type_head = mlp(hidden, hidden, n_types, dropout)
        self.aim_head = mlp(hidden, 128, 2, dropout)
        self.tile_film = nn.Linear(hidden, ch)
        self.tile_head = nn.Sequential(nn.Conv2d(ch, ch, 1), nn.GELU(), nn.Conv2d(ch, 1, 1))
        self.sub_head = mlp(ch + hidden, 128, 100, dropout)
        self.query = nn.Linear(hidden, d)
        # offset: x and y picked independently (2 x 41 outputs, the joint is their sum), not 41 x 41 at once
        self.offset_head = mlp(d + hidden, 256, 2 * offset_side, dropout)
        self.wait_head = mlp(hidden, 128, n_wait, dropout)
        self.value_head = mlp(hidden, 128, 1)
        if n_count:                       # swipes: the line's end, from its start, and how many to drop
            self.end_from = nn.Linear(ch, hidden)
            self.end_film = nn.Linear(hidden, ch)
            # end_geo: the head also sees each tile's offset from the start (dx, dy, distance / 50)
            self.end_geo = end_geo
            self.end_head = nn.Sequential(nn.Conv2d(ch + (3 if end_geo else 0), ch, 1), nn.GELU(), nn.Conv2d(ch, 1, 1))
            self.count_head = mlp(hidden, 128, n_count, dropout)
        if n_dirs:
            # Opening stages: a direction around the base centre. The global vector (pooled map and tokens) is the same for a
            # base turned any of the 8 ways, so it cannot say which side: each of the n_dirs sectors (tiles by their angle
            # from the base centre) is pooled (mean, max) and scored by one shared head with the battle state, so turning the
            # base turns the scores. dir2: the line's end, given its start (relative sector).
            self.n_dirs = n_dirs
            # Around the circle: circular convolutions let each sector see its neighbours and what is opposite (the Town Hall,
            # the Duke's side) and still turn with the base.
            self.ring_in = nn.Linear(2 * ch, 128)
            self.ring = nn.ModuleList(nn.Conv1d(128, 128, 9, dilation=d, padding=4 * d, padding_mode="circular")
                                      for d in (1, 2, 4))
            self.dir_x, self.dir_c = nn.Linear(128, 128), nn.Linear(hidden, 128)
            self.dir_head = nn.Sequential(nn.GELU(), *([nn.Dropout(dropout)] if dropout else []), nn.Linear(128, 1))
            self.dir2_x, self.dir2_c, self.dir2_rel = nn.Linear(128, 128), nn.Linear(hidden, 128), nn.Embedding(n_dirs, 128)
            self.dir2_head = nn.Sequential(nn.GELU(), *([nn.Dropout(dropout)] if dropout else []), nn.Linear(128, 1))

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        return super().load_state_dict(widen_planes(state_dict, len(features.PLANES)), strict=strict, assign=assign)

    def initial_state(self, batch: int, device=None) -> torch.Tensor:
        return torch.zeros(batch, self.hidden, device=device)

    # ---------------------------------------------------------------------------------------------- trunk

    def trunk(self, obs: dict):
        """Everything before the memory: it depends on this decision's observation only.
        -> (map [B, ch, 50, 50], tokens [B, 288, d], token mask [B, 288], g [B, hidden])"""
        x = self.stem(obs["planes"])
        for block in self.blocks:
            x = block(x)
        b, u = obs["buildings"], obs["units"]
        pos = torch.cat([b[..., 2:4], u[..., 2:4]], 1) * 2 - 1                   # [B, 288, 2] in -1..1 (x, y)
        # grid_sample takes (column, row) = (y, x) for a [x][y] map
        at = F.grid_sample(x, pos.flip(-1).unsqueeze(2), align_corners=False).squeeze(-1).transpose(1, 2)
        bt = self.b_proj(torch.cat([self.b_vocab(b[..., 0].long().clamp(0, 255)),
                                    self.b_group(b[..., 1].long().clamp(0, len(features.GROUP_NAMES))), b[..., 2:]], -1))
        ut = self.u_proj(torch.cat([self.u_vocab(u[..., 0].long().clamp(0, 511)), u[..., 1:]], -1))
        st = self.s_proj(obs["scalars"]).unsqueeze(1)
        mapped = self.at_map(at)
        tokens = torch.cat([bt + mapped[:, :NB] + self.kind.weight[0], ut + mapped[:, NB:] + self.kind.weight[1],
                            st + self.kind.weight[2]], 1)
        valid = torch.cat([obs["buildings_mask"].bool(), obs["units_mask"].bool(),
                           torch.ones_like(obs["scalars"][:, :1], dtype=torch.bool)], 1)
        tokens = self.transformer(tokens, src_key_padding_mask=~valid)
        tok_mean = (tokens * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        if hasattr(self, "dir_head"):     # the base centre (buildings without walls), for the sectors of the stage heads
            keep = obs["buildings_mask"].bool() & (b[..., 1].long() != features.GROUP_NAMES.index("wall"))
            k = keep.float().unsqueeze(-1)
            self._centre = (b[..., 2:4] * N * k).sum(1) / k.sum(1).clamp_min(1)
        g = self.fuse(torch.cat([x.mean((2, 3)), x.amax((2, 3)), tok_mean, tokens[:, -1]], -1))
        return x, tokens[:, :N_TOKENS], valid[:, :N_TOKENS], g

    def encode(self, obs: dict, h: torch.Tensor):
        """-> (map features [B, ch, 50, 50], tokens [B, 288, d], token mask [B, 288], core [B, hidden], new h)"""
        x, tokens, valid, g = self.trunk(obs)
        h = self.gru(g, h)
        x = x + self.to_map(h)[:, :, None, None]
        return x, tokens, valid, h, h

    # ---------------------------------------------------------------------------------------------- heads
    def type_logits(self, core):
        return self.type_head(core)

    def cond(self, core, types):
        return core + self.type_emb(types)

    def aim_logits(self, c):
        return self.aim_head(c)

    def tile_logits(self, x, c):
        return self.tile_head(x + self.tile_film(c)[:, :, None, None]).flatten(1)     # index = x * 50 + y

    def sub_logits(self, x, c, tiles):
        b = torch.arange(x.shape[0], device=x.device)
        return self.sub_head(torch.cat([x[b, :, tiles // N, tiles % N], c], -1))

    def target_logits(self, tokens, c):
        return torch.einsum("btd,bd->bt", tokens, self.query(c)) / math.sqrt(tokens.shape[-1])

    def offset_logits(self, tokens, c, targets):
        """Logits over the side x side offsets (index x * side + y) as the sum of an x and a y part: the softmax
        of the joint is the product of the two, so x and y are learned from every aimed spell each."""
        b = torch.arange(tokens.shape[0], device=tokens.device)
        z = self.offset_head(torch.cat([tokens[b, targets], c], -1))
        side = z.shape[-1] // 2
        return (z[..., :side].unsqueeze(-1) + z[..., side:].unsqueeze(-2)).flatten(-2)

    def wait_logits(self, c):
        return self.wait_head(c)

    def end_logits(self, x, c, tiles):
        """A swipe's end tile (index x * 50 + y), given where it starts."""
        b = torch.arange(x.shape[0], device=x.device)
        q = c + self.end_from(x[b, :, tiles // N, tiles % N])
        z = x + self.end_film(q)[:, :, None, None]
        if self.end_geo:
            grid = torch.arange(N, device=x.device, dtype=z.dtype)
            dx = (grid[None, :, None] - (tiles // N).to(z.dtype)[:, None, None]).expand(-1, N, N) / N
            dy = (grid[None, None, :] - (tiles % N).to(z.dtype)[:, None, None]).expand(-1, N, N) / N
            z = torch.cat([z, torch.stack([dx, dy, torch.sqrt(dx * dx + dy * dy)], 1)], 1)
        return self.end_head(z).flatten(1)

    def count_logits(self, c):
        return self.count_head(c)

    def sectors(self, x):
        """Map features pooled per direction sector around the base centre (trunk's last call): [B, n_dirs, 2 ch]."""
        B, ch = x.shape[:2]
        grid = torch.arange(N, device=x.device, dtype=torch.float32) + 0.5
        c = self._centre.to(torch.float32)
        ang = torch.atan2(grid[None, None, :] - c[:, 1, None, None], grid[None, :, None] - c[:, 0, None, None])
        bins = ((ang % (2 * math.pi)) / (2 * math.pi) * self.n_dirs).long().clamp(0, self.n_dirs - 1).flatten(1)
        flat = x.flatten(2).float()                                                # [B, ch, N*N]
        onehot = F.one_hot(bins, self.n_dirs).float()                              # [B, N*N, n_dirs]
        mean = torch.einsum("bcn,bnk->bkc", flat, onehot) / onehot.sum(1).clamp_min(1).unsqueeze(-1)
        index = bins.unsqueeze(1).expand(B, ch, bins.shape[1])
        mx = torch.full((B, ch, self.n_dirs), -1e4, device=x.device).scatter_reduce(2, index, flat, "amax")
        z = self.ring_in(torch.cat([mean, mx.transpose(1, 2)], -1).to(x.dtype)).transpose(1, 2)   # [B, 128, n_dirs]
        for conv in self.ring:
            z = z + conv(F.gelu(z))
        return z.transpose(1, 2)                                                   # [B, n_dirs, 128]

    def dir_logits(self, x, c):
        return self.dir_head(self.dir_x(self.sectors(x)) + self.dir_c(c).unsqueeze(1)).squeeze(-1)

    def dir2_logits(self, x, c, d1):
        rel = (torch.arange(self.n_dirs, device=x.device)[None, :] - d1[:, None]) % self.n_dirs
        z = self.dir2_x(self.sectors(x)) + self.dir2_c(c).unsqueeze(1) + self.dir2_rel(rel)
        return self.dir2_head(z).squeeze(-1)

    def value(self, core):
        return self.value_head(core).squeeze(-1)
