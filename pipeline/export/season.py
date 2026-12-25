"""Season-level fun: playoff odds, strength of schedule, record luck, hot and cold players,
and win-probability charts for finished games (since Dec 25, 2026). Written to data/season.json
and data/winprob.json. All of it is for reading the season, not betting advice.

Playoff odds: the rest of the regular season is simulated SIMS times. Each remaining game's
win chance comes from the same game model as the projections (team ratings, home court,
schedule spots; healthy rosters, since injuries that far ahead are unknown). Each simulated
season also draws one strength wobble per team (TEAM_SD points of margin), because the
ratings themselves are uncertain over months. Then the play-in (7-10) and four playoff
rounds (best of 7, 2-2-1-1-1 home court) are played out. Ties in the standings are broken
by coin flip, which is simpler than the NBA's rules.
"""
import logging
import math

import numpy as np
import pandas as pd

from ..models import game_model as GM
from ..models import schedule as S
from ..models import sim
from ..models import team_rates as TR
from ..models.game_sims import recent_level
from ..models.ratings import model_season

log = logging.getLogger(__name__)
SIMS = 10000
TEAM_SD = 2.5              # points of margin: how unsure the team ratings are over the rest of a season
MARGIN_SD = 13.5           # points: one game's margin around its projection
PYTH_EXP = 14.0            # NBA points exponent for expected wins from points scored and allowed
CLOSE = 5                  # a close game: final margin of 5 or fewer
HOT_GAMES = 10
WP_DAYS = 3                # win-probability charts for games finished in the last few days


_erf = np.vectorize(math.erf, otypes=[float])


def _phi(x):
    return 0.5 * (1 + _erf(np.asarray(x, dtype=float) / math.sqrt(2)))


def _season_games(conn, season):
    """This season's regular-season games, minus the NBA Cup final (it is stored with the regular season here but
    doesn't count in the standings): a neutral-site game between the only two teams scheduled for 83 games."""
    g = pd.read_sql_query(
        """SELECT game_id, game_date, tip_utc, home_team_id h, away_team_id a, status, home_score hs, away_score as_,
                  neutral_site FROM games WHERE season_id = ? AND season_type = 'regular'""", conn, params=[season])
    n = pd.concat([g.h, g.a]).value_counts()
    extra = set(n[n > 82].index)
    if extra:
        g = g[~((g.neutral_site == 1) & g.h.isin(extra) & g.a.isin(extra))]
    return g


def _context(conn, season):
    m = model_season(conn, season)
    if m is None:
        return None, None
    cal = GM.get_calibration(conn, m)
    prev = GM.prev_season(season)
    cur, prev_tg = TR.team_games(conn, [season]), TR.team_games(conn, [prev])
    teams = sorted(r[0] for r in conn.execute("SELECT team_id FROM teams"))
    est = TR.estimates(cur, prev_tg, cal["team_rate_fits"], teams)
    league_ppp = float(cur.pts.sum() / cur.poss.sum()) if len(cur) >= 60 else float(prev_tg.pts.sum() / prev_tg.poss.sum())
    today = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    league_ppp, pace_scale = recent_level(cur, league_ppp, today)
    allg = pd.read_sql_query(
        "SELECT game_id, season_id, game_date, home_team_id, away_team_id FROM games WHERE season_type = 'regular'", conn)
    sched = GM._sched_lookup(S.team_schedule(allg))
    ctx = GM.Context(est, cal["schedule"], sched, cal["lead_effect"], league_ppp, cal["form_sd"], cal["pace_sd"],
                     cal.get("strength_scale", 1.0), pace_scale)
    return ctx, teams


def _margin(ctx, game_id, home, away, neutral=False):
    x = ctx.inputs(game_id, home, away, neutral)
    eh = sim.expected_ppp(x["rates"][0], x["shift"][0])
    ea = sim.expected_ppp(x["rates"][1], x["shift"][1])
    return float(x["pace"] * (eh - ea))


def _series_win(p_hi_home, p_hi_away):
    """Chance the higher seed wins a best-of-7 with home court 2-2-1-1-1."""
    homes = [1, 1, 0, 0, 1, 0, 1]
    # dynamic programming over (wins, losses)
    dp = {(0, 0): 1.0}
    win = 0.0
    for _ in range(7):
        nxt = {}
        for (w, l), pr in dp.items():
            g = w + l
            p = p_hi_home if homes[g] else p_hi_away
            for (dw, dl, q) in ((1, 0, p), (0, 1, 1 - p)):
                key = (w + dw, l + dl)
                if key[0] == 4:
                    win += pr * q
                elif key[1] < 4:
                    nxt[key] = nxt.get(key, 0) + pr * q
        dp = nxt
    return win


def playoff_odds(conn, season, ctx, teams, rng):
    conf = dict(conn.execute("SELECT team_id, conference FROM teams").fetchall())
    g = _season_games(conn, season)
    done = g[(g.status == "final") & g.hs.notna()]
    left = g[~g.game_id.isin(done.game_id)]
    idx = {t: i for i, t in enumerate(teams)}
    w0 = np.zeros(len(teams))
    for r in done.itertuples():
        w0[idx[r.h if r.hs > r.as_ else r.a]] += 1
    gp = np.zeros(len(teams))
    for r in done.itertuples():
        gp[idx[r.h]] += 1
        gp[idx[r.a]] += 1
    # remaining games
    hi = np.array([idx[t] for t in left.h], dtype=int)
    ai = np.array([idx[t] for t in left.a], dtype=int)
    mu = np.array([_margin(ctx, r.game_id, r.h, r.a, bool(r.neutral_site)) for r in left.itertuples()])
    # neutral-court power: average margin against every other team, home and away
    pw = np.zeros(len(teams))
    pair = {}
    for t in teams:
        vals = []
        for u in teams:
            if u == t:
                continue
            m_home = _margin(ctx, "po", t, u)
            pair[(t, u)] = m_home
            vals.append(m_home)
        pw[idx[t]] = float(np.mean(vals))
    hca = float(ctx.effects["home_court"]) * 0.99      # per-100 home court is close to points per game
    power = {t: float(pw[idx[t]] - np.mean(pw)) for t in teams}
    noise = rng.normal(0, TEAM_SD, (SIMS, len(teams)))
    margins = mu[None, :] + noise[:, hi] - noise[:, ai]
    p_home = _phi(margins / MARGIN_SD) if len(mu) else np.zeros((SIMS, 0))
    home_won = rng.random(p_home.shape) < p_home
    wins = np.tile(w0, (SIMS, 1))
    for j in range(len(mu)):
        wins[:, hi[j]] += home_won[:, j]
        wins[:, ai[j]] += ~home_won[:, j]
    tie = rng.random(wins.shape) * 1e-3                  # coin-flip tiebreaks
    score = wins + tie
    out = {t: {"seed": np.zeros(16), "playoffs": 0, "playin": 0, "conf_finals": 0, "finals": 0, "title": 0}
           for t in teams}

    def p_game(home_t, away_t, s):
        m = pair[(home_t, away_t)] + noise[s, idx[home_t]] - noise[s, idx[away_t]]
        return 0.5 * (1 + math.erf(m / MARGIN_SD / math.sqrt(2)))

    finalists = {}
    for c in ("East", "West"):
        members = [t for t in teams if conf.get(t) == c]
        mi = np.array([idx[t] for t in members])
        order = np.argsort(-score[:, mi], axis=1)          # per sim, best first
        for s in range(SIMS):
            ranked = [members[k] for k in order[s]]
            for k, t in enumerate(ranked):
                out[t]["seed"][k] += 1
            # play-in: 7 v 8 (winner is the 7 seed), 9 v 10, loser of 7-8 v winner of 9-10 for the 8 seed
            s7, s8, s9, s10 = ranked[6:10]
            for t in (s7, s8, s9, s10):
                out[t]["playin"] += 1
            w78 = s7 if rng.random() < p_game(s7, s8, s) else s8
            l78 = s8 if w78 == s7 else s7
            w910 = s9 if rng.random() < p_game(s9, s10, s) else s10
            w8 = l78 if rng.random() < p_game(l78, w910, s) else w910
            bracket = ranked[:6] + [w78, w8]
            for t in bracket:
                out[t]["playoffs"] += 1

            def series(a, b):            # a has home court
                return a if rng.random() < _series_win(p_game(a, b, s), 1 - p_game(b, a, s)) else b

            seeds = {t: k for k, t in enumerate(bracket)}
            r1 = [series(bracket[0], bracket[7]), series(bracket[3], bracket[4]),
                  series(bracket[2], bracket[5]), series(bracket[1], bracket[6])]
            hi_first = lambda x, y: (x, y) if seeds[x] < seeds[y] else (y, x)
            r2 = [series(*hi_first(r1[0], r1[1])), series(*hi_first(r1[2], r1[3]))]
            for t in r2:
                out[t]["conf_finals"] += 1
            champ = series(*hi_first(r2[0], r2[1]))
            out[champ]["finals"] += 1
            finalists.setdefault(s, []).append(champ)
    for s, (e, w) in finalists.items():
        # finals home court: better record (simulated wins)
        a, b = (e, w) if score[s, idx[e]] >= score[s, idx[w]] else (w, e)
        win = a if rng.random() < _series_win(p_game(a, b, s), 1 - p_game(b, a, s)) else b
        out[win]["title"] += 1
    res = {}
    for t in teams:
        o = out[t]
        tw = wins[:, idx[t]]
        n_total = gp[idx[t]] + (hi == idx[t]).sum() + (ai == idx[t]).sum()
        res[str(t)] = {
            "conference": conf.get(t), "w": int(w0[idx[t]]), "l": int(gp[idx[t]] - w0[idx[t]]),
            "proj_w": round(float(tw.mean()), 1), "proj_l": round(float(n_total - tw.mean()), 1),
            "w_p10": int(np.percentile(tw, 10)), "w_p90": int(np.percentile(tw, 90)),
            "top6": round(float(o["seed"][:6].sum() / SIMS), 4), "playin": round(o["playin"] / SIMS, 4),
            "playoffs": round(o["playoffs"] / SIMS, 4), "seed1": round(float(o["seed"][0] / SIMS), 4),
            "conf_finals": round(o["conf_finals"] / SIMS, 4), "finals": round(o["finals"] / SIMS, 4),
            "title": round(o["title"] / SIMS, 4), "power": round(power[t], 1),
            "seeds": [round(float(x / SIMS), 4) for x in o["seed"][:15]],
        }
    return res, power, done, left


def schedule_strength(power, done, left):
    """Average neutral-court power of opponents played and still to play (+ = tougher)."""
    out = {}
    teams = list(power)
    for t in teams:
        played = list(done[done.h == t].a) + list(done[done.a == t].h)
        rest = list(left[left.h == t].a) + list(left[left.a == t].h)
        homes_left = int((left.h == t).sum())
        out[str(t)] = {"played": round(float(np.mean([power[o] for o in played])), 2) if played else None,
                       "remaining": round(float(np.mean([power[o] for o in rest])), 2) if rest else None,
                       "games_left": len(rest), "home_left": homes_left}
    for key in ("played", "remaining"):
        vals = sorted((v[key], t) for t, v in out.items() if v[key] is not None)
        for rank, (_, t) in enumerate(reversed(vals), 1):
            out[t][key + "_rank"] = rank                   # 1 = toughest
    return out


def record_luck(conn, season):
    """Wins vs. what points scored and allowed predict, close-game record, and opponents' 3-point shooting."""
    g = _season_games(conn, season)
    g = g[(g.status == "final") & g.hs.notna()]
    if not len(g):
        return {}
    rows = []
    for r in g.itertuples():
        rows.append((r.h, r.hs, r.as_))
        rows.append((r.a, r.as_, r.hs))
    d = pd.DataFrame(rows, columns=["t", "pf", "pa"])
    tg = TR.team_games(conn, [season])
    three = tg.assign(m3=tg.fgm_c3 + tg.fgm_ab3, a3=tg.fga_c3 + tg.fga_ab3)
    norm = three.groupby("team_id")[["m3", "a3"]].sum()
    norm = (norm.m3 / norm.a3).to_dict()
    out = {}
    for t, x in d.groupby("t"):
        w, n = int((x.pf > x.pa).sum()), len(x)
        pf, pa = x.pf.sum(), x.pa.sum()
        exp_w = n * pf ** PYTH_EXP / (pf ** PYTH_EXP + pa ** PYTH_EXP)
        cl = x[(x.pf - x.pa).abs() <= CLOSE]
        vs = three[three.opp_id == t]                       # opponents' threes against this team
        exp3 = sum(r.a3 * norm.get(r.team_id, 0.36) for r in vs.itertuples())
        luck3 = 3 * (vs.m3.sum() - exp3) / max(1, len(vs))
        out[str(int(t))] = {"games": n, "w": w, "l": n - w, "exp_w": round(float(exp_w), 1),
                            "win_luck": round(float(w - exp_w), 1),
                            "close_w": int((cl.pf > cl.pa).sum()), "close_l": int((cl.pf < cl.pa).sum()),
                            "diff": round(float((pf - pa) / n), 1),
                            "opp3_pct": round(float(vs.m3.sum() / vs.a3.sum()), 3) if vs.a3.sum() else None,
                            "opp3_norm": round(float(exp3 / vs.a3.sum()), 3) if vs.a3.sum() else None,
                            "opp3_luck": round(float(luck3), 1)}
    return out


def hot_cold(conn, season):
    """Each player's last games against his pregame projections, and whether such streaks carried on."""
    g = pd.read_sql_query(
        """SELECT game_id, game_date, tip_utc FROM games WHERE season_id = ? AND season_type = 'regular'
           AND status = 'final'""", conn, params=[season])
    if not len(g):
        return {}
    runs = pd.read_sql_query("SELECT run_id, started_at FROM model_runs", conn)
    gp = pd.read_sql_query("SELECT DISTINCT run_id, game_id FROM player_projections", conn).merge(runs).merge(
        g[["game_id", "tip_utc"]])
    gp = gp[gp.started_at < gp.tip_utc].sort_values("started_at").groupby("game_id").tail(1)[["run_id", "game_id"]]
    if not len(gp):
        return {}
    ids = ",".join(str(int(x)) for x in gp.run_id.unique())
    pp = pd.read_sql_query(
        f"""SELECT run_id, game_id, player_id, minutes_mean, pts_mean, reb_mean, ast_mean, fg3m_mean
            FROM player_projections WHERE run_id IN ({ids}) AND availability != 'out'""", conn).merge(gp)
    st = pd.read_sql_query(
        """SELECT s.game_id, s.player_id, s.team_id, s.seconds / 60.0 AS m, s.pts, s.oreb + s.dreb AS reb, s.ast, s.fg3m
           FROM player_game_stats s JOIN games g ON g.game_id = s.game_id
           WHERE g.season_id = ? AND g.season_type = 'regular' AND g.status = 'final' AND s.seconds > 0""",
        conn, params=[season])
    d = pp.merge(st, on=["game_id", "player_id"]).merge(g[["game_id", "game_date"]]).sort_values("game_date")
    names = dict(conn.execute("SELECT player_id, full_name FROM players").fetchall())
    d["dp"] = d.pts - d.pts_mean
    # does beating projections over 10 games carry into the next 10? (players with 20+ games)
    carry = []
    for pid, x in d.groupby("player_id"):
        if len(x) >= 2 * HOT_GAMES:
            for k in range(HOT_GAMES, len(x) - HOT_GAMES + 1, HOT_GAMES):
                carry.append((x.dp.iloc[k - HOT_GAMES:k].mean(), x.dp.iloc[k:k + HOT_GAMES].mean()))
    carry = np.array(carry)
    slope = float(np.polyfit(carry[:, 0], carry[:, 1], 1)[0]) if len(carry) >= 30 else None
    out = []
    for pid, x in d.groupby("player_id"):
        last = x.tail(HOT_GAMES)
        if len(last) < 6 or last.minutes_mean.mean() < 18:
            continue
        out.append({"player_id": int(pid), "name": names.get(pid, str(pid)), "team_id": int(last.team_id.iloc[-1]),
                    "games": int(len(last)),
                    "pts": round(float(last.pts.mean()), 1), "pts_proj": round(float(last.pts_mean.mean()), 1),
                    "reb": round(float(last.reb.mean()), 1), "reb_proj": round(float(last.reb_mean.mean()), 1),
                    "ast": round(float(last.ast.mean()), 1), "ast_proj": round(float(last.ast_mean.mean()), 1),
                    "fg3m": round(float(last.fg3m.mean()), 1), "fg3m_proj": round(float(last.fg3m_mean.mean()), 1),
                    "min": round(float(last.m.mean()), 1), "min_proj": round(float(last.minutes_mean.mean()), 1)})
    return {"players": out, "games": HOT_GAMES, "carry_slope": round(slope, 2) if slope is not None else None,
            "carry_n": int(len(carry))}


def win_prob(conn, season, days=WP_DAYS):
    """Win chance through each recently finished game, from the score, the time left and the pregame spread."""
    g = pd.read_sql_query(
        """SELECT game_id, game_date, tip_utc, home_team_id h, away_team_id a, home_score hs, away_score as_
           FROM games WHERE season_id = ? AND season_type = 'regular' AND status = 'final' AND home_score IS NOT NULL
           ORDER BY game_date""", conn, params=[season])
    if not len(g):
        return {}
    last = g.game_date.max()
    g = g[g.game_date >= str((pd.Timestamp(last) - pd.Timedelta(days=days - 1)).date())]
    p = pd.read_sql_query(
        """SELECT p.game_id, r.started_at, p.spread_mean FROM game_projections p JOIN model_runs r ON r.run_id = p.run_id""",
        conn).merge(g[["game_id", "tip_utc"]])
    p = p[p.started_at < p.tip_utc].sort_values("started_at").groupby("game_id").tail(1).set_index("game_id").spread_mean
    names = dict(conn.execute("SELECT player_id, full_name FROM players").fetchall())
    out = {}
    for r in g.itertuples():
        pl = pd.read_sql_query(
            "SELECT n, period, t, team_id, player_id, kind, value, made FROM pbp_plays WHERE game_id = ? ORDER BY n",
            conn, params=[r.game_id])
        if not len(pl):
            continue
        pre = float(p.get(r.game_id, 0.0))
        reg = 2880.0
        end = max(reg, float(pl.t.max()))
        pts = np.where((pl.made == 1) & (pl.kind == "fg"), pl.value.fillna(0), 0) + \
            np.where((pl.made == 1) & (pl.kind == "ft"), 1, 0)
        sign = np.where(pl.team_id == r.h, 1, -1)
        margin = np.cumsum(pts * sign)
        # time left: to the end of regulation, or of the overtime period being played
        t = pl.t.values.astype(float)
        period_end = np.where(t <= reg, reg, reg + 300 * np.ceil((t - reg) / 300))
        left = np.clip(period_end - t, 0, None)
        # at least a few seconds left: plays logged at 0:00 (free throws after the buzzer) aren't decided yet
        frac = np.maximum(left, 5.0) / reg
        exp = pre * frac
        wp = _phi((margin + exp) / (MARGIN_SD * np.sqrt(frac)))
        pre_wp = float(_phi(pre / MARGIN_SD))
        keep = np.r_[True, np.diff(margin) != 0]            # one point per score change
        series = [[0, round(pre_wp, 3)]] + [[round(float(a), 1), round(float(b), 3)]
                                            for a, b, k in zip(t, wp, keep) if k]
        series.append([round(end, 1), 1.0 if r.hs > r.as_ else 0.0])
        wps = np.array([s[1] for s in series])
        jumps = np.abs(np.diff(wps))
        home_won = r.hs > r.as_
        winner_low = float(wps.min() if home_won else 1 - wps.max())
        # biggest swings, named by the scoring play
        scoring = pl[keep].reset_index(drop=True)
        top = []
        for j in np.argsort(-jumps)[:3]:
            # jump j ends at series point j + 1, which is scoring row j (row 0 may be the first play)
            if j >= len(scoring) or jumps[j] < 0.03:
                continue
            row = scoring.iloc[j]
            if pd.isna(row.team_id) or not (row.made == 1 and row.kind in ("fg", "ft")):
                continue
            who = names.get(int(row.player_id), "") if pd.notna(row.player_id) else ""
            kind = "free throw" if row.kind == "ft" else ("3-pointer" if row.value == 3 else "basket")
            top.append({"t": series[j + 1][0], "swing": round(float(jumps[j]), 3), "team_id": int(row.team_id),
                        "text": f"{who} {kind}".strip()})
        changes = int(np.sum(np.diff(np.sign(margin[margin != 0])) != 0)) if (margin != 0).sum() > 1 else 0
        out[r.game_id] = {"game_date": r.game_date, "home_team_id": int(r.h), "away_team_id": int(r.a),
                          "pre_margin": round(pre, 1), "pre_wp": round(pre_wp, 3), "series": series,
                          "winner_low": round(winner_low, 3), "drama": round(float(jumps.sum()), 2),
                          "lead_changes": changes, "swings": top, "ot": bool(end > reg)}
    by_day = {}
    for gid, x in out.items():
        by_day.setdefault(x["game_date"], []).append((gid, x))
    best = {}
    for day, xs in by_day.items():
        cb = min(xs, key=lambda z: z[1]["winner_low"])
        dr = max(xs, key=lambda z: z[1]["drama"])
        best[day] = {"comeback": cb[0], "drama": dr[0]}
    return {"games": out, "best": best, "margin_sd": MARGIN_SD,
            "note": "From the score, time left and the model's pregame spread; not the sportsbooks' live odds."}


def _clutch_mask(period, t, margin):
    late = (period >= 5) | ((period == 4) & (t >= 2880 - 300))
    return late & (margin.abs() <= 5)


def clutch(conn, season):
    """Clutch leaderboard: last 5 minutes of the 4th or overtime with the score within 5 (the NBA's definition)."""
    pl = pd.read_sql_query(
        """SELECT p.game_id, p.period, p.t, p.team_id, p.player_id, p.kind, p.value, p.made, p.margin, p.stint_num
           FROM pbp_plays p JOIN games g ON g.game_id = p.game_id
           WHERE g.season_id = ? AND g.season_type = 'regular' AND p.period >= 4 AND p.kind IN ('fg', 'ft')""",
        conn, params=[season])
    if not len(pl):
        return {}
    pl = pl[_clutch_mask(pl.period, pl.t, pl.margin)].copy()
    pl["pts"] = np.where(pl.made == 1, np.where(pl.kind == "ft", 1, pl.value.fillna(0)), 0)
    fg = pl[pl.kind == "fg"]
    shooting = pd.DataFrame({
        "pts": pl.groupby("player_id").pts.sum(),
        "fgm": fg.groupby("player_id").made.sum(), "fga": fg.groupby("player_id").size(),
        "fg3m": fg[fg.value == 3].groupby("player_id").made.sum(),
        "fg3a": fg[fg.value == 3].groupby("player_id").size(),
        "ftm": pl[pl.kind == "ft"].groupby("player_id").made.sum(),
        "fta": pl[pl.kind == "ft"].groupby("player_id").size(),
    }).fillna(0)
    # go-ahead baskets in the final minute (made shots that turn a tie or deficit into a lead)
    end = np.where(fg.period >= 5, 2880 + 300 * (fg.period - 4), 2880)
    ga = fg[(fg.made == 1) & (fg.t >= end - 60) & (fg.margin <= 0) & (fg.margin + fg.value > 0)]
    shooting["go_ahead"] = ga.groupby("player_id").size()
    shooting = shooting.fillna(0)
    # on-court plus-minus: each clutch point to the five on the floor for each side
    st = pd.read_sql_query(
        """SELECT s.game_id, s.stint_num, s.team_id, s.lineup_key, s.opp_lineup_key, s.period, s.start_sec, s.end_sec,
                  s.margin_start
           FROM lineup_stints s JOIN games g ON g.game_id = s.game_id
           WHERE g.season_id = ? AND g.season_type = 'regular' AND s.period >= 4""", conn, params=[season])
    scored = pl[pl.pts > 0].merge(st[["game_id", "stint_num", "team_id", "lineup_key", "opp_lineup_key"]],
                                 on=["game_id", "stint_num", "team_id"], how="inner")
    pm = {}
    for r in scored.itertuples():
        for k in str(r.lineup_key).split("-"):
            pm[k] = pm.get(k, 0) + r.pts
        for k in str(r.opp_lineup_key).split("-"):
            pm[k] = pm.get(k, 0) - r.pts
    # clutch minutes, from stints overlapping the window with a close score as the stint began
    lo = np.where(st.period >= 5, st.start_sec, np.maximum(st.start_sec, 2880 - 300))
    secs = np.clip(st.end_sec - lo, 0, None) * (st.margin_start.abs() <= 5)
    st = st.assign(secs=secs)
    mins = {}
    team_of = {}
    for r in st[st.secs > 0].itertuples():
        for k in str(r.lineup_key).split("-"):
            mins[k] = mins.get(k, 0) + r.secs / 60
            team_of[k] = r.team_id
    names = dict(conn.execute("SELECT player_id, full_name FROM players").fetchall())
    last_team = dict(conn.execute(
        """SELECT s.player_id, s.team_id FROM player_game_stats s JOIN games g ON g.game_id = s.game_id
           WHERE g.season_id = ? ORDER BY g.game_date""", (season,)).fetchall())
    players = []
    for pid, r in shooting.iterrows():
        if pd.isna(pid):
            continue
        k = str(int(pid))
        players.append({"player_id": int(pid), "name": names.get(int(pid), k),
                        "team_id": int(last_team.get(int(pid), team_of.get(k, 0)) or 0),
                        "min": round(mins.get(k, 0.0), 1), "pts": int(r.pts),
                        "fgm": int(r.fgm), "fga": int(r.fga), "fg3m": int(r.fg3m), "fg3a": int(r.fg3a),
                        "ftm": int(r.ftm), "fta": int(r.fta), "go_ahead": int(r.go_ahead),
                        "pm": int(pm.get(k, 0))})
    players = [p for p in players if p["min"] >= 5 or p["pts"] >= 10]
    # team record in games that were within 5 in the last 5 minutes
    g = pd.read_sql_query(
        """SELECT game_id, home_team_id h, away_team_id a, home_score hs, away_score as_ FROM games
           WHERE season_id = ? AND season_type = 'regular' AND status = 'final'""", conn, params=[season])
    close_games = set(pl.game_id) | set(st[st.secs > 0].game_id)
    rec = {}
    for r in g[g.game_id.isin(close_games)].itertuples():
        for t, won in ((r.h, r.hs > r.as_), (r.a, r.as_ > r.hs)):
            x = rec.setdefault(str(int(t)), {"w": 0, "l": 0})
            x["w" if won else "l"] += 1
    return {"players": players, "teams": rec,
            "rule": "last 5 minutes of the 4th quarter or overtime, score within 5"}


def build(conn, season):
    """Everything for the Season tab, plus the win-probability charts."""
    rng = np.random.default_rng(int(pd.Timestamp.utcnow().strftime("%Y%m%d")))
    out, wp = {"season": season}, {}
    ctx, teams = _context(conn, season)
    if ctx is not None:
        try:
            odds, power, done, left = playoff_odds(conn, season, ctx, teams, rng)
            out["teams"] = odds
            out["schedule"] = schedule_strength(power, done, left)
            out["sims"] = SIMS
        except Exception:
            log.exception("Playoff odds failed")
    for key, fn in (("luck", lambda: record_luck(conn, season)), ("hot", lambda: hot_cold(conn, season)),
                    ("clutch", lambda: clutch(conn, season))):
        try:
            out[key] = fn()
        except Exception:
            log.exception("%s failed", key)
    try:
        wp = win_prob(conn, season)
    except Exception:
        log.exception("Win probability failed")
    return out, wp
