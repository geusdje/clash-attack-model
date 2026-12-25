"""Native units, command codes and ID ranges of the battle engine."""

TICK_MS = 16                 # one engine tick
TILE = 512                   # native coordinate units per tile
MAP_TILES = 50               # the battle map is 50 x 50 tiles
MAP_UNITS = MAP_TILES * TILE
SCOUT_TICKS = 1_875          # 30 s scouting
BATTLE_TICKS = 11_250        # the 180 s battle clock
MAX_DOCUMENT_TICKS = 13_125  # 30 s scouting + 180 s battle
MAX_TICKS = MAX_DOCUMENT_TICKS   # the longest battle the environment steps to


def battle_end(first_deploy_tick: int | None) -> int:
    """The game's clock: 30 s scouting, then 180 s of battle from the first deployment (troop, hero, spell or
    siege), or from the end of scouting if nothing was deployed by then."""
    start = SCOUT_TICKS if first_deploy_tick is None else min(first_deploy_tick, SCOUT_TICKS)
    return start + BATTLE_TICKS


def tile_to_native(value: float) -> int:
    return int(round(value * TILE))


# Native command types ("ct" in a battle document).
PLACE_ATTACKER = 0x1F1A      # troops and siege machines
PLACE_HERO = 0x1E33
CAST_SPELL = 0x1D47
HERO_ABILITY = 0x1B94
SIEGE_RELEASE = 0x1EAF
REDEPLOY_RECALL = 0x1E50
CASTLE_PORTAL = 0x1EA0       # Clan Castle card, data 16000000
CASTLE_DATA = 16_000_000

# The attacker's decisions. Other command types (camera, end of battle, ...) are not actions.
ACTION_TYPES = {PLACE_ATTACKER, PLACE_HERO, CAST_SPELL, HERO_ABILITY, SIEGE_RELEASE, CASTLE_PORTAL, REDEPLOY_RECALL}
# Set-up commands of ranked battles (7070 at tick 0, 7080 adds the hidden teslas and traps): part of the battle, not
# decisions, and the engine refuses every deploy without them.
SETUP_TYPES = {7070, 7080}

# Global ID = category * 1_000_000 + row.
BUILDING, CHARACTER, TRAP, SPELL, HERO = 1, 4, 12, 26, 28
TOWN_HALL = 1_000_001
# The tables give heroes no id: 28_000_000 + their place in the table.
HEROES = {28_000_000: "Barbarian King", 28_000_001: "Archer Queen", 28_000_002: "Grand Warden", 28_000_004: "Royal Champion",
          28_000_006: "Minion Prince", 28_000_007: "Dragon Duke"}
WALL = 1_000_010


def category(data_id: int) -> int:
    return data_id // 1_000_000

REVIVE = 26000098           # spell that guards one hero: its command carries the hero's instance id as "t"
REVIVE_RADIUS = 8.0         # tiles (data: TargetingRadius 800)
REVIVE_TICKS = 70           # from the tick the engine took a Revive to the hero standing again
HERO_TRACK_TICKS = 4        # step size while Revive is in stock (hero death spot within ~0.1 tile)
