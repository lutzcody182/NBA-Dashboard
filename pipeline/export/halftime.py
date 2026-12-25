"""Second-half projections at halftime (since Dec 25, 2026).

The page works these out itself, in the browser, the moment ESPN shows a game at the half (the pipeline only runs
every 30 minutes, so it would miss most halftimes). This module fits the few numbers the page needs and checks how
well the method has done, using this season's games that have a pregame projection stored:

  2nd-half total  = pregame total / 2 + pace_coef * (pace gap - pace_center)
  2nd-half margin = pregame margin / 2 + lead_coef * halftime margin      (home minus away)

where the pace gap is first-half possessions minus half the pregame pace, and pace_center is its usual value (the
box-score count runs about 7 above the model's pace, so only the difference from usual matters).

Tested on this season's games through Dec 24, walk-forward (each day projected with numbers fitted on earlier days,
279 games from mid-November): first-half points beyond what pace explains don't help the second-half total, nor does
first-half three-point luck, and a fitted level shift made it worse (the model's totals were recalibrated on Dec 14,
so an average from earlier games misleads). A fast first half adds a little (about half a point per extra
possession) and halftime leads shrink a little (about 1.8 points per 10). Typical miss: about 10 points on the
second-half total and 8 on the margin, barely better than the pregame halves alone; the pregame projection carries
almost all of it. Second halves include overtime, as sportsbooks' second-half lines do.

Possessions use the box-score estimate FGA + 0.44 FTA - offensive rebounds + turnovers, players only (team rebounds
and team turnovers left out), averaged over the two teams, the same way the page counts them from ESPN's box score.
The check is walk-forward: each day's games are projected with numbers fitted only on earlier days.
Foul trouble isn't in it: the stored play-by-play has no fouls, so it couldn't be tested.
"""
import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
MIN_FIT = 120            # games needed before the numbers are fitted; before that, plain pregame halves
RECENT_DAYS = 4


def halves(conn, season):
    """One row per finished game with a pregame projection: first-half counts and second-half results."""
    g = pd.read_sql_query(
        """SELECT game_id, game_date, tip_utc, home_team_id h, away_team_id a, home_score hs, away_score as_
           FROM games WHERE season_id = ? AND season_type = 'regular' AND status = 'final' AND home_score IS NOT NULL""",
        conn, params=[season])
    if not len(g):
        return pd.DataFrame()
    p = pd.read_sql_query(
        """SELECT p.game_id, r.started_at, p.spread_mean, p.total_mean, p.possessions_mean FROM game_projections p
           JOIN model_runs r ON r.run_id = p.run_id""", conn).merge(g[["game_id", "tip_utc"]])
    p = p[p.started_at < p.tip_utc].sort_values("started_at").groupby("game_id").tail(1)
    pl = pd.read_sql_query(
        """SELECT p.game_id, p.team_id, p.player_id, p.kind, p.value, p.made, p.reb_off FROM pbp_plays p
           JOIN games g ON g.game_id = p.game_id
           WHERE g.season_id = ? AND g.season_type = 'regular' AND g.status = 'final' AND p.period <= 2""",
        conn, params=[season])
    if not len(pl):
        return pd.DataFrame()
    pl = pl.merge(g[["game_id", "h"]])
    pl["home"] = pl.team_id == pl.h
    player = pl.player_id.notna()
    pl["pts"] = np.where(pl.made == 1, np.where(pl.kind == "ft", 1, pl.value.fillna(0)), 0)
    pl["fga"] = pl.kind == "fg"
    pl["fta"] = pl.kind == "ft"
    pl["tov"] = (pl.kind == "tov") & player
    pl["oreb"] = (pl.kind == "reb") & (pl.reb_off == 1) & player
    a = pl.groupby(["game_id", "home"])[["pts", "fga", "fta", "tov", "oreb"]].sum().unstack("home")
    a.columns = [f"{x}_{'h' if b else 'a'}" for x, b in a.columns]
    d = g.merge(a.reset_index()).merge(p[["game_id", "spread_mean", "total_mean", "possessions_mean"]]).dropna()
    for s in "ha":
        d[f"poss_{s}"] = d[f"fga_{s}"] + 0.44 * d[f"fta_{s}"] - d[f"oreb_{s}"] + d[f"tov_{s}"]
    d["poss1"] = (d.poss_h + d.poss_a) / 2
    d["h1m"] = d.pts_h - d.pts_a
    d["h1t"] = d.pts_h + d.pts_a
    d["h2m"] = (d.hs - d.as_) - d.h1m
    d["h2t"] = (d.hs + d.as_) - d.h1t
    d["pace_dev"] = d.poss1 - d.possessions_mean / 2
    return d.sort_values("game_date").reset_index(drop=True)


def fit(d):
    """The four numbers, plus how far off a second half typically lands."""
    if len(d) < MIN_FIT:
        return {"pace_coef": 0.0, "pace_center": 0.0, "lead_coef": 0.0, "sd_total": 13.0, "sd_margin": 10.7,
                "n": int(len(d))}
    yt = d.h2t - d.total_mean / 2
    center = float(d.pace_dev.mean())
    x = d.pace_dev - center
    pace = float((x * (yt - yt.mean())).sum() / (x ** 2).sum())
    ym = d.h2m - d.spread_mean / 2
    lead = float((d.h1m * ym).sum() / (d.h1m ** 2).sum())
    return {"pace_coef": round(pace, 3), "pace_center": round(center, 2), "lead_coef": round(lead, 3),
            "sd_total": round(float(np.sqrt(((yt - pace * x) ** 2).mean())), 2),
            "sd_margin": round(float(np.sqrt(((ym - lead * d.h1m) ** 2).mean())), 2), "n": int(len(d))}


def project(c, d):
    t = d.total_mean / 2 + c["pace_coef"] * (d.pace_dev - c["pace_center"])
    m = d.spread_mean / 2 + c["lead_coef"] * d.h1m
    return m, t


def _phi(x):
    from math import erf, sqrt
    return 0.5 * (1 + np.vectorize(erf)(np.asarray(x, dtype=float) / sqrt(2)))


def build(conn, season):
    d = halves(conn, season)
    if not len(d):
        return {}
    coef = fit(d)
    coef["through"] = str(d.game_date.max())
    # walk-forward check: each day projected with numbers fitted on the days before it
    rows = []
    for day, today in d.groupby("game_date"):
        before = d[d.game_date < day]
        if len(before) < MIN_FIT:
            continue
        c = fit(before)
        m, t = project(c, today)
        hw = _phi((today.h1m + m) / c["sd_margin"])
        for r, mm, tt, p in zip(today.itertuples(), m, t, hw):
            rows.append({"game_id": r.game_id, "game_date": r.game_date, "home_team_id": int(r.h),
                         "away_team_id": int(r.a), "half_home": int(r.pts_h), "half_away": int(r.pts_a),
                         "proj_margin2": round(float(mm), 1), "proj_total2": round(float(tt), 1),
                         "pre_margin2": round(float(r.spread_mean / 2), 1), "pre_total2": round(float(r.total_mean / 2), 1),
                         "act_margin2": int(r.h2m), "act_total2": int(r.h2t), "home_win_half": round(float(p), 3),
                         "home_won": bool(r.hs > r.as_)})
    check = {}
    if rows:
        x = pd.DataFrame(rows)
        fav_won = np.where(x.home_win_half >= 0.5, x.home_won, ~x.home_won)
        check = {"n": int(len(x)), "since": str(x.game_date.min()),
                 "total_mae": round(float((x.proj_total2 - x.act_total2).abs().mean()), 2),
                 "total_mae_pregame": round(float((x.pre_total2 - x.act_total2).abs().mean()), 2),
                 "margin_mae": round(float((x.proj_margin2 - x.act_margin2).abs().mean()), 2),
                 "margin_mae_pregame": round(float((x.pre_margin2 - x.act_margin2).abs().mean()), 2),
                 "halftime_favorite_won": round(float(fav_won.mean()), 3)}
        cut = str((pd.Timestamp(x.game_date.max()) - pd.Timedelta(days=RECENT_DAYS - 1)).date())
        recent = x[x.game_date >= cut].sort_values("game_date", ascending=False).to_dict("records")
    else:
        recent = []
    return {"coef": coef, "check": check, "recent": recent}
