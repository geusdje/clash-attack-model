# Clash of Clans attack model

A neural network that attacks Town Hall 19 bases in Clash of Clans with one fixed army, in an offline battle engine.

Here are the network, its weights (`o3` and `u95`), and the code that turns a battle into its input. The engine and the game's data are not included: see [Let it play](#let-it-play).

![u95 attacking a base it never trained on](images/attack.webp)

*`u95` takes three stars in legend1 on a base it never trained on, at 4x speed. One of its best attacks.*

## Results

38 fully maxed bases it never trained on, two attacks each, traps known.

| Model | Mode | Bases 3-starred | 3 stars | Mean destruction |
|---|---|---|---|---|
| `o3` | normal | 37 of 38 | 76% | 97% |
| `u95` | normal | 34 of 38 | 74% | 97% |
| `o3` | legend1 | 7 of 38 | 9% | 79% |
| `u95` | legend1 | 10 of 38 | 17% | 82% |

3-starred: in at least one of the two attacks. legend1: Legend League I, with stronger defenses and weaker attacking heroes.

**Watch the battles:** [clash-replay-viewer](https://github.com/geusdje/clash-replay-viewer) has the better attack on each base, for both models and both modes. Download it, run `python server.py` and open http://localhost:8765.

## Try it

This needs no engine and no game data, and takes two seconds:

```
pip install -r requirements.txt
python scripts/run_example.py
```

It loads one moment of a battle and prints what the model wants to do there:

```
59 s into the battle: 53% destroyed, 39 of our units and 24 defenders on the map.
The model's input: planes 75x50x50, buildings 160x33, units 128x28, scalars 151

What o3 wants to do now:
   73%  wait
    9%  Revive at (14.6, 31.4), aimed at: fallen Dragon Duke
    7%  ability of the Barbarian King
    6%  Freeze at (25.4, 12.4), aimed at: Builders Hut
    4%  Totem Spell at (17.2, 18.8), aimed at: Town Hall
After "wait" it looks again in 0.02 s (16%), 0.06 s (15%), 0.03 s (13%)
```

`--weights weights/u95.pt` asks the other model. `--from-json` makes the input from the JSON files first; that needs the
game's tables.

## What the model sees

![Eight of the 75 maps the model gets](images/input.svg)

*Eight of the 75 maps, 59 seconds into a battle. Darker is more.*

- **75 x 50 x 50** maps, one number per tile. 29 describe the base: one for each kind of building, the traps, where troops may
  be put down. 46 change during the battle: building health, damage per second on the ground and in the air, our troops and the
  defenders, walking distance to the nearest building, walls on the way, spells in effect.
- **160 x 33** buildings, one row each: type, position, size, health, range, damage against ground and air, how many targets it
  hits at once, how many of our units are in range and how much health they have, whether it is frozen, how many walls protect
  it.
- **128 x 28** units of both sides, one row each: type, side, position, health, whether it flies, what it attacks and how far
  away that is, how many defenses reach it and how much damage they do, how fast it loses health, whether it is stuck on a wall.
- **151** numbers for the battle as a whole: time left, destruction, stars, how many of each troop and spell are left, and for
  each hero: on the field or not, alive or not, how often the ability was used and how long it still works.

`cocrl/moment.py` makes them from the JSON files in `example/`.

## The network

![The network: maps go through a ResNet, lists through a transformer, both into a memory that decides what to do, where, and how long to wait](images/network.svg)

*2.75 million parameters. Drawn with the real numbers of the same moment; on the right, what `o3` wanted to do there.*

- **64 x 50 x 50**, the ResNet: reads the maps with 8 blocks that look 1, 2, 4 and 8 tiles far, twice in a row. In the end
  every tile knows its surroundings up to about 40 tiles away. The maps keep their full size, because a troop has to be placed
  exactly.
- **289 x 128**, the transformer: 3 layers with 4 heads. Every building and every unit is a row, the 151 numbers are one more.
  What the ResNet found at a row's position is added to it. Then every row looks at all the others: a defense at the troops
  around it, a troop at the defenses.
- **256**, the memory (a GRU): maps and lists are summed up and update it at every look. It carries what happened earlier in the
  battle.
- **48** choices of *what to do*: wait, put down or cast one of 38 items, use one of 4 hero abilities, put down a line of troops
  (2 kinds), or play one of 3 opening moves (Dragon Duke, Archer Queen, main army). What the game would refuse is ruled out
  beforehand.
- **50 x 50 x 100** choices of *where*: a tile, then one of 100 spots in it, so to 0.1 tile. A spell can also be aimed at one of
  the **288** buildings and units, up to 4 tiles beside it, and a Revive always goes to a fallen hero. Opening moves get one of
  **36** directions around the base.
- **10** choices of *how long to wait*, from 0 (another action at the same moment) to 4 seconds. The model looks earlier when one
  of its heroes falls, troops get stuck on walls, or an enemy blast is about to hit.

The army is always the one in `example/base.json`: 6 P.E.K.K.A / Electro Titan squads, 2 Ruin Witches, an Ice Golem, an
Apprentice Warden, an Archer and an Air Troop Launcher; 4 Freeze, 2 Totem, 1 Skeleton and 4 Revive spells (2 of them from the
Clan Castle); Barbarian King, Archer Queen, Grand Warden and Dragon Duke.

## Let it play

This runs on [clash-battle-engine](https://github.com/NathanNT/clash-battle-engine). Many thanks to NathanNT: without that project there would be no model.

Whole battles need four things that are not included:

| Name | What it is | Where to get it |
|---|---|---|
| `engine` | the folder with `clash_sim.py` | the project above |
| `runtime` | the folder with `replay-worker`, `lib/` and `assets/` | made with that project from your own copy of the game |
| `userland` | the Android 14 system files, a `.tar` file | an Android 14 emulator image (x86-64) |
| `tables` | the game's data, the folder `game_database` | exported with that project from your own copy of the game |

The results above were made with game version 19.32.21.

Copy `paths.example.json` to `paths.json`, fill in where they are, then:

```
python scripts/battle_viewer.py weights/o3.pt --battles 4
```

It records the battles in `replays/`. `--normal` plays without the legend1 rules.

## Files

| File | What it does |
|---|---|
| `cocrl/features.py` | the maps, the building list and the unit list |
| `cocrl/gym_env.py` | the battle as a gymnasium environment: the 151 numbers, the 48 actions, what is allowed |
| `cocrl/moment.py` | a moment of a battle to JSON, and from JSON to the model's input |
| `cocrl/model.py`, `cocrl/policy.py` | the network; loading the weights and choosing an action |
| `cocrl/opening.py` | the three opening moves |
| `cocrl/env.py`, `cocrl/engine.py` | one battle in the engine; starting the engine |
| `cocrl/deploy.py`, `abilities.py`, `crafted.py`, `gamedata.py`, `documents.py`, `reward.py`, `constants.py`, `config.py` | where troops may be put down, hero gear, seasonal defenses, the game's tables, battle files, the score, constants, paths |
| `scripts/run_example.py` | the example above |
| `scripts/battle_viewer.py` | plays and records battles |

## How it was trained

Trained only in legend1.

1. Imitation of about 100 recorded attacks of one player.
2. Reinforcement learning in the engine: 300 updates of 32 battles, rewarded for three stars.
3. Learning the best openings that a search found on the training bases. This is `o3`.
4. 95 more updates in which the troops went down as in the player's own attacks and the model only chose spells and
   abilities. This is `u95`.

The training code is not part of this repository.

## Limits

- One army, Town Hall 19, game version 19.32.21. Other armies would need new training.
- Spells are its weak side: it often casts them too early, or where they do little. That is the main reason for the low
  results in legend1.
- All results come from the offline engine.

## License

Copyright 2026 geusdje. Free for any noncommercial use: [PolyForm Noncommercial License 1.0.0](LICENSE.md). For commercial use, open an issue and ask
first.

---

This material is unofficial and is not endorsed by Supercell. For more information see Supercell's
[Fan Content Policy](https://supercell.com/en/fan-content-policy/). Do not use it in the live game.
