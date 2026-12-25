"""Battle score: three stars matter most.

    3 stars (100%)   40
    2 stars          12 at 50% rising to 32 at 99%
    1 star           -10
    0 stars          -20

Three-star bonus (only with 3 stars, at most +3.9): the battle's time from the first deployment, +1 at 120 s or less
falling to 0 at 180 s; each Revive left +0.5, only if the Dragon Duke is alive at the end; Barbarian King alive at the
end +0.4 plus 0.1 x his HP share, Archer Queen +0.3 plus 0.1 x hers.
"""

THREE_STARS = 40.0
TWO_STARS_LOW, TWO_STARS_HIGH = 12.0, 32.0
ONE_STAR, NO_STAR = -10.0, -20.0
HERO_BONUS = {28000000: (0.4, 0.1), 28000001: (0.3, 0.1)}       # King, Queen: (alive, x HP share)
REVIVE_LEFT = 0.5
REVIVE_HERO = 28000007                                         # Dragon Duke: the Revives are his spare lives
TIME_BONUS, TIME_FULL, TIME_ZERO = 1.0, 120.0, 180.0             # seconds of battle from the first deployment


def time_bonus(seconds: float | None) -> float:
    if seconds is None:
        return 0.0
    return TIME_BONUS * min(1.0, max(0.0, (TIME_ZERO - seconds) / (TIME_ZERO - TIME_FULL)))


def three_star_bonus(hero_health: dict[int, float], revives_left: int, seconds: float | None = None) -> float:
    """hero_health: own hero data id -> HP share at the end, for the heroes alive on the field; seconds: the battle's
    time from the first deployment to the end."""
    heroes = sum(alive + per_hp * min(1.0, hero_health[h]) for h, (alive, per_hp) in HERO_BONUS.items()
                 if hero_health.get(h, 0) > 0)
    revives = REVIVE_LEFT * max(0, int(revives_left)) if hero_health.get(REVIVE_HERO, 0) > 0 else 0.0
    return heroes + revives + time_bonus(seconds)


def score(stars: int, destruction: float, bonus: float = 0.0) -> float:
    """bonus: three_star_bonus of the battle; counted only with 3 stars."""
    if stars >= 3:
        return THREE_STARS + bonus
    if stars == 2:
        d = min(max(float(destruction), 50.0), 99.0)
        return TWO_STARS_LOW + (TWO_STARS_HIGH - TWO_STARS_LOW) * (d - 50.0) / 49.0
    return ONE_STAR if stars == 1 else NO_STAR
