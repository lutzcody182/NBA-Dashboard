"""Each team's defensive type, for the game cards (since Dec 18, 2026). Context only.

Defenses are described by what they allow: where opponents shoot from (rim,
other paint, mid-range, corner 3, above-the-break 3), how often they force
turnovers, and how often they foul. Every team-season from 2023-24 to
2026-27 was grouped on those (each measure standardised within its season)
into four types; the centres below are fixed so a type means the same thing
every year, and a team gets the type it is closest to.

Tested on four seasons: neither players nor scoring styles did better or worse
against a type in a way that repeated, so the type explains a matchup but does
not change any projection. Teams keep their type into the next season about
half the time (a quarter would be chance).
"""
import numpy as np

from ..models import team_rates as TR

FEATURES = ("sh_rim", "sh_paint", "sh_mid", "sh_c3", "sh_ab3", "tov", "fta")
TYPES = [
    {"key": "conservative", "label": "Conservative",
     "desc": "gives up mid-range shots and threes, rarely forces turnovers or fouls",
     "center": [-0.317, 0.126, 0.691, -0.532, 0.276, -0.931, -1.088]},
    {"key": "run_off_line", "label": "Runs you off the line",
     "desc": "takes away threes, gives up the rim and mid-range, forces turnovers",
     "center": [0.631, 0.13, 0.514, -0.532, -1.045, 0.412, 0.502]},
    {"key": "scrambling", "label": "Scrambling help",
     "desc": "takes away the paint and mid-range, gives up the rim and corner threes",
     "center": [0.594, -1.07, -0.777, 0.66, 0.388, 0.328, 0.195]},
    {"key": "rim_protector", "label": "Rim protector",
     "desc": "takes away the rim, gives up floaters in the paint and threes",
     "center": [-1.001, 0.894, -0.325, 0.325, 0.418, 0.062, 0.253]},
]
MIN_GAMES = 10                 # a team's games this season before its own numbers are used
# (feature, phrase when this team allows the most, phrase when it allows the fewest)
TRAIT_WORDS = {
    "sh_rim": ("shots at the rim", "rim"), "sh_paint": ("paint shots", "paint"),
    "sh_mid": ("mid-range shots", "mid"), "sh_c3": ("corner threes", "c3"), "sh_ab3": ("threes above the break", "ab3"),
}


def _profiles(conn, season):
    tg = TR.team_games(conn, [season])
    if not len(tg):
        return {}, 0
    cols = [*(f"fga_{z}" for z in TR.ZONES), "fga", "poss", "fta", "tov"]
    d = tg.groupby("opp_id")[cols].sum()
    out = {}
    for t, r in d.iterrows():
        x = {f"sh_{z}": r[f"fga_{z}"] / r.fga for z in TR.ZONES}
        x["tov"] = r.tov / r.poss
        x["fta"] = r.fta / r.fga
        out[int(t)] = x
    return out, len(tg) / max(1, tg.team_id.nunique())


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def classify(profiles: dict) -> dict:
    """Type and standout traits for every team, from {team: {feature: value}}."""
    if len(profiles) < 10:
        return {}
    teams = sorted(profiles)
    X = np.array([[profiles[t][f] for f in FEATURES] for t in teams], dtype=float)
    Zs = (X - X.mean(0)) / X.std(0)
    C = np.array([t["center"] for t in TYPES])
    out = {}
    for i, t in enumerate(teams):
        k = int(np.argmin(((C - Zs[i]) ** 2).sum(1)))
        traits = []
        for j, f in enumerate(FEATURES):
            rank_low = int((X[:, j] < X[i, j]).sum()) + 1          # 1 = allows the fewest
            n = len(teams)
            if f in TRAIT_WORDS:
                words = TRAIT_WORDS[f][0]
                if rank_low <= 5:
                    traits.append((abs(Zs[i, j]), f"allows the {'' if rank_low == 1 else _ordinal(rank_low) + '-'}fewest {words}"))
                elif rank_low >= n - 4:
                    r = n - rank_low + 1
                    traits.append((abs(Zs[i, j]), f"allows the {'' if r == 1 else _ordinal(r) + '-'}most {words}"))
            elif f == "tov":
                if rank_low >= n - 4:
                    traits.append((abs(Zs[i, j]), f"forces the {_ordinal(n - rank_low + 1)}-most turnovers".replace("1st-most", "most")))
                elif rank_low <= 5:
                    traits.append((abs(Zs[i, j]), f"forces the {_ordinal(rank_low)}-fewest turnovers".replace("1st-fewest", "fewest")))
            elif f == "fta":
                if rank_low >= n - 4:
                    traits.append((abs(Zs[i, j]), f"sends opponents to the line the {_ordinal(n - rank_low + 1)}-most".replace("1st-most", "most")))
                elif rank_low <= 5:
                    traits.append((abs(Zs[i, j]), f"sends opponents to the line the {_ordinal(rank_low)}-least".replace("1st-least", "least")))
        traits = [s for _, s in sorted(traits, key=lambda x: -x[0])[:2]]
        out[t] = {"type": TYPES[k]["key"], "label": TYPES[k]["label"], "desc": TYPES[k]["desc"], "traits": traits}
    return out


def build(conn, season: str, prev_season: str) -> dict:
    prof, per_team = _profiles(conn, season)
    source = season
    if per_team < MIN_GAMES:
        prof, _ = _profiles(conn, prev_season)
        source = prev_season
    res = classify(prof)
    return {"season": source, "teams": {str(t): v for t, v in res.items()},
            "note": "How each defense plays, from what it allows. Context only: tested, it does not change projections."}
