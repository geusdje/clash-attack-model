"""Where the things are that this repository does not contain: the battle engine and the game's tables.

Copy paths.example.json to paths.json and fill in where yours are (write / in Windows paths too):

    engine     the engine's Python side: the folder with clash_sim.py
    runtime    what the engine runs, made from your own copy of the game: the folder with replay-worker, lib/ and assets/
    userland   the Android 14 userland its Docker containers start from: a .tar archive
    tables     the game's tables, one JSON file per building, unit, spell ...: the folder game_database
"""

import json
from functools import lru_cache
from pathlib import Path

FILE = Path(__file__).resolve().parents[1] / "paths.json"
# Something each of them must contain, so that a wrong folder is noticed at once.
CONTAINS = {
    "engine": ("clash_sim.py",),
    "runtime": ("replay-worker", "lib/libclash_sim.so", "lib/libg.so", "assets/logic/buildings.csv"),
    "userland": (),
    "tables": ("buildings", "troops", "spells"),
}


@lru_cache(maxsize=None)
def where(name: str) -> Path:
    """The folder (or file) paths.json gives for one of the four names. FileNotFoundError: what is wrong with it."""
    if not FILE.is_file():
        raise FileNotFoundError(f"{FILE} is missing. Copy paths.example.json to paths.json and fill in where your engine and "
                                "game tables are (cocrl/config.py explains the entries).")
    value = json.loads(FILE.read_text(encoding="utf-8-sig")).get(name)
    if not value:
        raise FileNotFoundError(f"paths.json does not say where '{name}' is (cocrl/config.py explains the entries).")
    path = Path(value)
    if not path.exists():
        raise FileNotFoundError(f"paths.json: '{name}' is {path}, which does not exist.")
    missing = [part for part in CONTAINS[name] if not (path / part).exists()]
    if missing:
        raise FileNotFoundError(f"paths.json: '{name}' is {path}, but {', '.join(missing)} is not in there.")
    return path


def check():
    """Look at all four before a long run."""
    for name in CONTAINS:
        where(name)
