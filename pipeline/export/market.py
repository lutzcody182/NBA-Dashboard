"""The betting line next to each projection, and why the two differ (since Dec 18, 2026).

For every simulated game with an ESPN line this adds to sims.json:

  market     the line (spread, total, moneyline, opening numbers, sportsbook)
  vs_market  model minus line, for the margin, total and win chance
  why        short explanations: what the model's number is made of, and
             things the line may be weighing differently (players whose
             status is not settled, a team playing well above or below its
             season, line movement since it opened)

and a track record (market_record): over finished games, how far the model
and the line each missed, and how often the line was closer when the two
disagreed. It is information for reading a game, not a recommendation.
"""
import logging

import numpy as np
import pandas as pd

from ..models import game_model as GM
from ..models import team_rates as TR

log = logging.getLogger(__name__)
SPREAD_GAP_NOTE = 3.0          # points of margin
TOTAL_GAP_NOTE = 4.0
HIGHLIGHT_GAP = 3.5            # the Games tab lights up a game when spread or total is more than this apart
FORM_GAP_NOTE = 4.0            # points per 100 possessions, last 10 games against the season
FORM_GAMES = 10
UNSETTLED = ("questionable", "doubtful", "probable")
SCHED_LABEL = {"b2b": "back-to-back", "rest2": "two days' rest", "rest3plus": "three+ days' rest",
               "three_in_four": "third game in four nights", "travel_1000mi": "long travel",
               "tz_west": "time zones crossed going west", "tz_east": "time zones crossed going east",
               "visitor_altitude": "visitor at altitude", "road_trip_long": "long road trip"}


def american_prob(ml):
    if ml is None:
        return None
    ml = float(ml)
    return -ml / (-ml + 100) if ml < 0 else 100 / (ml + 100)


def no_vig(home_ml, away_ml):
    """Home win chance implied by the two moneylines, with the sportsbook's margin taken out."""
    ph, pa = american_prob(home_ml), american_prob(away_ml)
    if ph is None or pa is None or ph + pa <= 0:
        return None
    return ph / (ph + pa)


def latest_lines(conn, game_ids) -> dict:
    """Each game's most recent ESPN line saved before tip-off."""
    if not game_ids:
        return {}
    q = ",".join("?" * len(game_ids))
    try:
        rows = conn.execute(
            f"""SELECT l.*, g.tip_utc FROM espn_lines l JOIN games g ON g.game_id = l.game_id
                WHERE l.game_id IN ({q}) AND (g.tip_utc IS NULL OR l.fetched_at < g.tip_utc)
                ORDER BY l.fetched_at""", list(game_ids)).fetchall()
    except Exception:
        return {}
    out = {}
    for r in rows:
        out[r["game_id"]] = dict(r)
    return out


def team_form(conn, season: str) -> dict:
    """{team: (season net per 100, last-10 net per 100, games)} from finished games."""
    tg = TR.team_games(conn, [season])
    if not len(tg):
        return {}
    opp = tg[["game_id", "team_id", "pts", "poss"]].rename(
        columns={"team_id": "opp_id", "pts": "opp_pts", "poss": "opp_poss"})
    d = tg.merge(opp, on=["game_id", "opp_id"], how="inner").sort_values("game_date")
    out = {}
    for t, x in d.groupby("team_id"):
        def net(y):
            return float(100 * (y.pts.sum() / y.poss.sum() - y.opp_pts.sum() / y.opp_poss.sum()))
        out[int(t)] = (net(x), net(x.tail(FORM_GAMES)), int(len(x)))
    return out


def _fav(home_spread, home, away) -> str:
    if home_spread is None:
        return ""
    if abs(home_spread) < 0.25:
        return "pick'em"
    return f"{home} {home_spread:+g}" if home_spread < 0 else f"{away} {-home_spread:+g}"


def _by(margin, home, away) -> str:
    if abs(margin) < 0.25:
        return "even"
    return f"{home if margin > 0 else away} by {abs(margin):.1f}"


def player_worth(p, ratings, repl, scale, pace, mpg=None) -> float:
    """About how many points of margin a player is worth tonight, against a typical backup.

    Players ruled out have no projected minutes, so their usual minutes this season are used."""
    o, d = ratings.get(p["player_id"], repl)[:2]
    mins = p.get("min_if_plays") or p.get("min") or (mpg or {}).get(p["player_id"]) or 0
    return float(scale * ((o - repl[0]) + (d - repl[1])) * mins / 48 * pace / 100)


def explain(g, line, form, proj_game, ratings, repl, scale, abbr, mpg=None) -> list:
    """Plain-language reasons the model's number is where it is, next to the line."""
    h, a = g["home_team_id"], g["away_team_id"]
    H, A = abbr.get(h, str(h)), abbr.get(a, str(a))
    inp = g.get("inputs") or {}
    pace = inp.get("pace") or 98.0
    why = []
    market_margin = -line["home_spread"] if line.get("home_spread") is not None else None

    # 1. what the model's margin is made of
    hca_sched = pace / 100 * ((inp.get("home_court") or 0) + (inp.get("schedule") or 0))
    rh, ra = inp.get("roster_home") or (0, 0), inp.get("roster_away") or (0, 0)
    roster = pace / 100 * ((rh[0] + rh[1]) - (ra[0] + ra[1]))
    matchup = g["margin"] - hca_sched - roster
    sched_bits = ", ".join(SCHED_LABEL.get(k, k.replace("_", " "))
                           for k, v in (inp.get("schedule_detail") or {}).items() if abs(v) >= 0.3)
    parts = [f"team matchup {_by(matchup, H, A)}",
             f"home court and schedule {roster_word(hca_sched, H, A)}" + (f" ({sched_bits})" if sched_bits else ""),
             f"who's playing {roster_word(roster, H, A)}"]
    why.append({"kind": "parts", "text": "The model's margin is roughly: " + "; ".join(parts) + "."})

    # 2. injuries: settled absences and players whose status is not final
    teams = (proj_game or {}).get("teams", {})
    for tid, T in ((h, H), (a, A)):
        players = (teams.get(str(tid)) or {}).get("players", [])
        outs = sorted((p for p in players if p.get("status") == "out"),
                      key=lambda p: -player_worth(p, ratings, repl, scale, pace, mpg))
        big_out = [p for p in outs if player_worth(p, ratings, repl, scale, pace, mpg) >= 1.0][:3]
        if big_out:
            names = ", ".join(f"{p['name']} (~{player_worth(p, ratings, repl, scale, pace, mpg):.1f} pts)" for p in big_out)
            why.append({"kind": "out", "text": f"{T} is without {names}. These are in the model's number; "
                        "if the news is recent, the line may still be adjusting."})
        for p in players:
            if p.get("status") in UNSETTLED:
                w = player_worth(p, ratings, repl, scale, pace, mpg)
                if w < 0.8:
                    continue
                pp = (p.get("appear") or {}).get("p")
                chance = f"counts him as {round(100 * pp)}% likely to play" if pp is not None else "uses a partial chance he plays"
                why.append({"kind": "status", "text": f"{p['name']} ({T}) is {p['status']}. The model {chance}; "
                            f"he is worth about {w:.1f} points to {T}. If the line assumes a different answer, "
                            "that alone can explain a gap, and the final injury report settles it."})

    # 3. recent form against the season (the model leans on the whole season)
    for tid, T in ((h, H), (a, A)):
        f = form.get(tid)
        if f and f[2] >= FORM_GAMES and abs(f[1] - f[0]) >= FORM_GAP_NOTE:
            better = f[1] > f[0]
            why.append({"kind": "form", "text": f"{T} has been {abs(f[1] - f[0]):.1f} points per 100 possessions "
                        f"{'better' if better else 'worse'} over its last {FORM_GAMES} games ({f[1]:+.1f}) than over "
                        f"the season ({f[0]:+.1f}). The model mostly goes by the full season; the line may weigh "
                        "the recent stretch more."})

    # 4. line movement since it opened
    if line.get("home_spread") is not None and line.get("open_home_spread") is not None:
        mv = line["home_spread"] - line["open_home_spread"]
        if abs(mv) >= 1.0 and market_margin is not None:
            d_open = abs(-line["open_home_spread"] - g["margin"])
            d_now = abs(-line["home_spread"] - g["margin"])
            way = "toward" if d_now < d_open - 0.05 else "away from" if d_now > d_open + 0.05 else "no closer to"
            why.append({"kind": "move", "text": f"The spread moved from {_fav(line['open_home_spread'], H, A)} to "
                        f"{_fav(line['home_spread'], H, A)} since it opened, {way} the model. Moves like this "
                        "usually follow news or heavy betting."})
    if line.get("total") is not None and line.get("open_total") is not None and abs(line["total"] - line["open_total"]) >= 1.5:
        why.append({"kind": "move", "text": f"The total moved from {line['open_total']:g} to {line['total']:g} since it opened."})

    # 5. totals
    if line.get("total") is not None:
        gap_t = g["total"] - line["total"]
        adj = g.get("total_adjust")
        bits = [f"pace about {pace:.0f} possessions each"]
        if adj:
            bits.append(f"a {adj:+.1f} recalibration from recent games (the model had been running high)")
        why.append({"kind": "total", "text": f"Total: the model has {g['total']:.1f} against the line's "
                    f"{line['total']:g} ({gap_t:+.1f}). Built from " + " and ".join(bits) + "."})
    return why


def roster_word(v, H, A) -> str:
    if abs(v) < 0.25:
        return "about even"
    return f"{abs(v):.1f} toward {H if v > 0 else A}"


def market_record(conn, season: str) -> dict:
    """How the model and the line did on finished games: misses, and who was closer when they disagreed."""
    g = pd.read_sql_query(
        """SELECT game_id, tip_utc, home_score - away_score AS margin, home_score + away_score AS total
           FROM games WHERE season_id = ? AND status = 'final' AND home_score IS NOT NULL""", conn, params=[season])
    if not len(g):
        return {}
    p = pd.read_sql_query(
        """SELECT p.game_id, r.started_at, p.spread_mean, p.total_mean FROM game_projections p
           JOIN model_runs r ON r.run_id = p.run_id""", conn).merge(g[["game_id", "tip_utc"]])
    p = p[p.started_at < p.tip_utc].sort_values("started_at").groupby("game_id").tail(1)
    # the line: ESPN's last before tip-off; earlier in the season, the median of the books we pulled then
    lines = []
    try:
        e = pd.read_sql_query("SELECT game_id, fetched_at, home_spread, total FROM espn_lines", conn).merge(
            g[["game_id", "tip_utc"]])
        e = e[e.fetched_at < e.tip_utc].sort_values("fetched_at").groupby("game_id").tail(1)
        lines.append(e[["game_id", "home_spread", "total"]].assign(source="espn"))
    except Exception:
        pass
    try:
        o = pd.read_sql_query(
            """SELECT game_id, fetched_at, book, market, line FROM odds_snapshots WHERE player_id IS NULL AND
               ((market = 'spreads' AND side = 'home') OR (market = 'totals' AND side = 'over'))""", conn).merge(
            g[["game_id", "tip_utc"]])
        o = o[o.fetched_at < o.tip_utc]
        if len(o):
            o = o.sort_values("fetched_at").groupby(["game_id", "market", "book"]).tail(1) \
                .groupby(["game_id", "market"]).line.median().unstack()
            o = o.rename(columns={"spreads": "home_spread", "totals": "total"}).reset_index()
            for c in ("home_spread", "total"):
                if c not in o:
                    o[c] = np.nan
            lines.append(o[["game_id", "home_spread", "total"]].assign(source="books"))
    except Exception:
        pass
    if not lines:
        return {}
    L = pd.concat(lines).drop_duplicates("game_id", keep="first")   # ESPN first when both exist
    L = L.rename(columns={"home_spread": "line_spread", "total": "line_total"})
    d = g.merge(p[["game_id", "spread_mean", "total_mean"]]).merge(L)
    out = {"games": int(len(d)), "first": str(g[g.game_id.isin(d.game_id)].tip_utc.min())[:10],
           "last": str(g[g.game_id.isin(d.game_id)].tip_utc.max())[:10]}

    def grade(actual, model, line, note):
        m_miss, l_miss = (actual - model).abs(), (actual - line).abs()
        big = (model - line).abs() >= note
        return {"games": int(len(actual)), "model_miss": round(float(m_miss.mean()), 2),
                "line_miss": round(float(l_miss.mean()), 2), "gap_at": note, "gap_games": int(big.sum()),
                "gap_line_closer": int(((l_miss < m_miss) & big).sum()),
                "gap_model_closer": int(((m_miss < l_miss) & big).sum())}

    s = d.dropna(subset=["line_spread"])
    if len(s):
        out["spread"] = grade(s.margin, s.spread_mean, -s.line_spread, SPREAD_GAP_NOTE)
    t = d.dropna(subset=["line_total"])
    if len(t):
        out["total"] = grade(t.total, t.total_mean, t.line_total, TOTAL_GAP_NOTE)
    return out


def _grade(lean: float, actual_vs_line: float) -> str:
    """'won', 'lost' or 'push' for a lean (+ = home / over) once the game is final."""
    if abs(actual_vs_line) < 1e-9:
        return "push"
    return "won" if (lean > 0) == (actual_vs_line > 0) else "lost"


def line_results(conn, season: str, now_utc: str = None, card_days: int = 4) -> dict:
    """After games end: which side of DraftKings' last pregame line the model leaned, and how that went.

    The model leans to the home side when it projects the home team to do better than the line says
    (and to the over when its total is above the line's). A lean of under half a point is not graded.
    Covers finished games with a saved ESPN line (Dec 18, 2026 on). Cards get the last `card_days`
    days of games; the record covers all of them. Not betting advice.
    """
    g = pd.read_sql_query(
        """SELECT game_id, game_date, tip_utc, home_team_id, away_team_id, home_score, away_score FROM games
           WHERE season_id = ? AND status = 'final' AND home_score IS NOT NULL""", conn, params=[season])
    if not len(g):
        return {}
    try:
        e = pd.read_sql_query("SELECT game_id, fetched_at, provider, home_spread, total FROM espn_lines", conn)
    except Exception:
        return {}
    e = e.merge(g[["game_id", "tip_utc"]])
    e = e[e.fetched_at < e.tip_utc].sort_values("fetched_at").groupby("game_id").tail(1)
    p = pd.read_sql_query(
        """SELECT p.game_id, r.started_at, p.spread_mean, p.total_mean FROM game_projections p
           JOIN model_runs r ON r.run_id = p.run_id""", conn).merge(g[["game_id", "tip_utc"]])
    p = p[p.started_at < p.tip_utc].sort_values("started_at").groupby("game_id").tail(1)
    d = g.merge(e.drop(columns="tip_utc")).merge(p[["game_id", "spread_mean", "total_mean"]])
    if not len(d):
        return {"games": {}, "record": {}}
    games = {}
    for r in d.itertuples():
        x = {"provider": r.provider, "home_spread": r.home_spread, "line_total": r.total,
             "model_margin": round(float(r.spread_mean), 1), "model_total": round(float(r.total_mean), 1),
             "margin": int(r.home_score - r.away_score), "total": int(r.home_score + r.away_score),
             "game_date": r.game_date, "home_team_id": int(r.home_team_id), "away_team_id": int(r.away_team_id)}
        if r.home_spread is not None and not pd.isna(r.home_spread):
            lean = r.spread_mean - (-r.home_spread)                 # + = model likes home more than the line
            x["spread_lean"] = round(float(lean), 1)
            x["spread_side"] = None if abs(lean) < 0.5 else ("home" if lean > 0 else "away")
            x["spread_result"] = None if x["spread_side"] is None else _grade(lean, x["margin"] + r.home_spread)
        if r.total is not None and not pd.isna(r.total):
            lean = r.total_mean - r.total
            x["total_lean"] = round(float(lean), 1)
            x["total_side"] = None if abs(lean) < 0.5 else ("over" if lean > 0 else "under")
            x["total_result"] = None if x["total_side"] is None else _grade(lean, x["total"] - r.total)
        games[r.game_id] = x
    G = pd.DataFrame.from_dict(games, orient="index")
    last_day = G.game_date.max()
    week = str((pd.Timestamp(last_day) - pd.Timedelta(days=6)).date())

    def tally(df, col, big_col=None, big=None, over=None):
        df = df[df[col].notna()]
        if big is not None:
            df = df[df[big_col].abs() >= big]
        if over is not None:
            df = df[df[big_col].abs() > over]
        v = df[col].value_counts()
        return {"won": int(v.get("won", 0)), "lost": int(v.get("lost", 0)), "push": int(v.get("push", 0))}

    record = {}
    for label, df in (("last_7_days", G[G.game_date >= week]), ("all", G)):
        record[label] = {"spread": tally(df, "spread_result"), "total": tally(df, "total_result"),
                         "spread_big": tally(df, "spread_result", "spread_lean", SPREAD_GAP_NOTE),
                         "total_big": tally(df, "total_result", "total_lean", TOTAL_GAP_NOTE),
                         "spread_flag": tally(df, "spread_result", "spread_lean", over=HIGHLIGHT_GAP),
                         "total_flag": tally(df, "total_result", "total_lean", over=HIGHLIGHT_GAP)}
    record["since"] = str(G.game_date.min())
    cut = str((pd.Timestamp(last_day) - pd.Timedelta(days=card_days)).date())
    return {"games": {k: v for k, v in games.items() if v["game_date"] >= cut}, "record": record,
            "big_spread": SPREAD_GAP_NOTE, "big_total": TOTAL_GAP_NOTE,
            "highlighted": highlighted_ever(conn, g, games)}


def highlighted_ever(conn, g: pd.DataFrame, games: dict, gap: float = HIGHLIGHT_GAP, price: int = -110) -> dict:
    """Every finished game that lit up on the Games tab at any point before tip-off (Dec 28, 2026 on: before that,
    only games still more than `gap` apart at the last pregame update counted, so a game that lit up in the
    morning and then had its line move toward the model dropped off the tracker).

    Replays each pregame update: the model's projection from that run against the DraftKings line the page showed
    with it (the newest one fetched by the end of that run). The first time either market was more than `gap`
    apart, that line and that side are what get graded, the same thing the page showed when it lit up. The gap at
    tip-off is kept alongside for comparison. Rows are otherwise as in `highlighted`.
    """
    try:
        e = pd.read_sql_query("SELECT game_id, fetched_at, home_spread, total FROM espn_lines", conn)
        p = pd.read_sql_query(
            """SELECT p.game_id, r.started_at, COALESCE(r.finished_at, r.started_at) AS shown_at, p.spread_mean,
                      p.total_mean FROM game_projections p JOIN model_runs r ON r.run_id = p.run_id""", conn)
    except Exception:
        return highlighted(games, gap, price)
    fin = g.set_index("game_id")
    snap = _first_lit(p, e, g[g.game_id.isin(games)][["game_id", "tip_utc"]], gap)
    win = 100 / -price if price < 0 else price / 100
    rows = []
    for (gid, mk), x in snap.items():
        gm = games[gid]
        f = fin.loc[gid]
        margin, total = int(f.home_score - f.away_score), int(f.home_score + f.away_score)
        if mk == "spread":
            home = x["lean"] > 0
            res = _grade(x["lean"], margin + x["home_spread"])
            pick = {"team_id": gm["home_team_id"] if home else gm["away_team_id"],
                    "line": x["home_spread"] if home else -x["home_spread"]}
            final, tip = margin, gm.get("spread_lean")
        else:
            res = _grade(x["lean"], total - x["line_total"])
            pick = {"side": "over" if x["lean"] > 0 else "under", "line": x["line_total"]}
            final, tip = total, gm.get("total_lean")
        rows.append({"game_id": gid, "game_date": gm["game_date"], "home_team_id": gm["home_team_id"],
                     "away_team_id": gm["away_team_id"], "market": mk, "gap": round(abs(x["lean"]), 1), **pick,
                     "model": round(x["model"], 1), "final": final, "home_score_margin": margin, "result": res,
                     "flagged_at": x["at"], "gap_at_tip": None if tip is None else round(abs(tip), 1),
                     "same_side_at_tip": None if tip is None else bool((tip > 0) == (x["lean"] > 0)),
                     "units": round(win if res == "won" else -1.0 if res == "lost" else 0.0, 3)})
    rows.sort(key=lambda r: (r["game_date"], r["game_id"], r["market"]))
    run = 0.0
    for r in rows:
        run += r["units"]
        r["running"] = round(run, 2)

    def rec(sub):
        return {"won": sum(r["result"] == "won" for r in sub), "lost": sum(r["result"] == "lost" for r in sub),
                "push": sum(r["result"] == "push" for r in sub), "units": round(sum(r["units"] for r in sub), 2)}

    still = [r for r in rows if r["gap_at_tip"] is not None and r["gap_at_tip"] > gap and r["same_side_at_tip"]]
    return {"gap": gap, "price": price, "rows": rows[::-1], "all": rec(rows),
            "spread": rec([r for r in rows if r["market"] == "spread"]),
            "total": rec([r for r in rows if r["market"] == "total"]),
            "still_at_tip": rec(still), "faded_by_tip": rec([r for r in rows if r not in still]),
            "graded_on": "first time it lit up"}


def lit_not_final(conn, gap: float = HIGHLIGHT_GAP) -> dict:
    """Games not over yet that have lit up at some point (they go on the tracker as pending, even if the gap has
    since closed), keyed by game id, with the first time and the line each market lit up at."""
    try:
        g = pd.read_sql_query(
            """SELECT game_id, tip_utc FROM games WHERE status != 'final'
               AND tip_utc >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-1 day')
               AND tip_utc <= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '+2 days')""", conn)
        e = pd.read_sql_query("SELECT game_id, fetched_at, home_spread, total FROM espn_lines", conn)
        p = pd.read_sql_query(
            """SELECT p.game_id, r.started_at, COALESCE(r.finished_at, r.started_at) AS shown_at, p.spread_mean,
                      p.total_mean FROM game_projections p JOIN model_runs r ON r.run_id = p.run_id""", conn)
    except Exception:
        return {}
    out = {}
    for (gid, mk), x in _first_lit(p, e, g, gap).items():
        out.setdefault(gid, {})[mk] = {"lean": round(x["lean"], 1), "line": x["home_spread"] if mk == "spread" else x["line_total"],
                                       "model": round(x["model"], 1), "at": x["at"]}
    return out


def _first_lit(p: pd.DataFrame, e: pd.DataFrame, games: pd.DataFrame, gap: float) -> dict:
    """Replay pregame updates for `games` (game_id, tip_utc): the first run at which each market was more than
    `gap` apart from the DraftKings line the page showed with it."""
    p = p[p.game_id.isin(games.game_id)].merge(games[["game_id", "tip_utc"]])
    p = p[p.started_at < p.tip_utc].sort_values(["game_id", "started_at"])
    e = e[e.game_id.isin(games.game_id)].sort_values("fetched_at")
    snap = {}
    for gid, runs in p.groupby("game_id"):
        lines = e[e.game_id == gid]
        if not len(lines):
            continue
        for r in runs.itertuples():
            ln = lines[lines.fetched_at <= r.shown_at]
            if not len(ln):
                continue
            ln = ln.iloc[-1]
            for mk, lean in (("spread", None if pd.isna(ln.home_spread) else r.spread_mean + ln.home_spread),
                             ("total", None if pd.isna(ln.total) else r.total_mean - ln.total)):
                if lean is None or abs(lean) <= gap or (gid, mk) in snap:
                    continue
                snap[(gid, mk)] = {"lean": float(lean), "home_spread": float(ln.home_spread) if mk == "spread" else None,
                                   "line_total": float(ln.total) if mk == "total" else None,
                                   "model": float(r.spread_mean if mk == "spread" else r.total_mean), "at": r.shown_at}
    return snap


def highlighted(games: dict, gap: float = HIGHLIGHT_GAP, price: int = -110) -> dict:
    """Every finished game where the model and the last pregame line were more than `gap` points apart on the
    spread or the total (the games the Games tab lights up), one row per market, with the result and running
    units as if each side were a 1-unit bet at `price`. Not betting advice."""
    win = 100 / -price if price < 0 else price / 100
    rows = []
    for gid, x in games.items():
        for mkt, lean_k, side_k, res_k in (("spread", "spread_lean", "spread_side", "spread_result"),
                                         ("total", "total_lean", "total_side", "total_result")):
            lean = x.get(lean_k)
            if lean is None or abs(lean) <= gap or not x.get(res_k):
                continue
            if mkt == "spread":
                home = x[side_k] == "home"
                line = x["home_spread"] if home else -x["home_spread"]
                pick = {"team_id": x["home_team_id"] if home else x["away_team_id"], "line": line}
                final = x["margin"]
            else:
                pick = {"side": x[side_k], "line": x["line_total"]}
                final = x["total"]
            res = x[res_k]
            rows.append({"game_id": gid, "game_date": x["game_date"], "home_team_id": x["home_team_id"],
                         "away_team_id": x["away_team_id"], "market": mkt, "gap": abs(lean), **pick,
                         "model": x["model_margin"] if mkt == "spread" else x["model_total"], "final": final,
                         "home_score_margin": x["margin"], "result": res,
                         "units": round(win if res == "won" else -1.0 if res == "lost" else 0.0, 3)})
    rows.sort(key=lambda r: (r["game_date"], r["game_id"], r["market"]))
    run = 0.0
    for r in rows:
        run += r["units"]
        r["running"] = round(run, 2)

    def rec(sub):
        return {"won": sum(r["result"] == "won" for r in sub), "lost": sum(r["result"] == "lost" for r in sub),
                "push": sum(r["result"] == "push" for r in sub), "units": round(sum(r["units"] for r in sub), 2)}

    return {"gap": gap, "price": price, "rows": rows[::-1], "all": rec(rows),
            "spread": rec([r for r in rows if r["market"] == "spread"]),
            "total": rec([r for r in rows if r["market"] == "total"])}


def enrich(conn, season: str, sims: dict, proj: dict, ratings_payload: dict) -> dict:
    """Add the line, the gap and the reasons to every simulated game that has a line."""
    games = (sims or {}).get("games", [])
    lines = latest_lines(conn, [g["game_id"] for g in games])
    abbr = {r[0]: r[1] for r in conn.execute("SELECT team_id, abbr FROM teams").fetchall()}
    try:
        form = team_form(conn, season)
    except Exception:
        log.exception("Team form for the line notes failed")
        form = {}
    ratings = {p["player_id"]: (p["offense"]["value"], p["defense"]["value"], p["poss"] + p.get("poss_prev", 0))
               for p in (ratings_payload or {}).get("players", []) if p.get("offense") and p.get("defense")}
    repl = GM.replacement_value(ratings) if ratings else (0.0, 0.0)
    mpg = {p["player_id"]: p.get("mpg") for p in (ratings_payload or {}).get("players", []) if p.get("mpg")}
    scale = ((sims.get("model") or {}).get("roster_scale")) or 1.0
    proj_by = {x["game_id"]: x for x in (proj or {}).get("games", [])}
    n = 0
    for g in games:
        line = lines.get(g["game_id"])
        if not line:
            continue
        mkt = {k: line.get(k) for k in ("provider", "home_spread", "total", "home_ml", "away_ml",
                                        "open_home_spread", "open_total", "fetched_at")}
        mkt["home_win"] = no_vig(line.get("home_ml"), line.get("away_ml"))
        g["market"] = mkt
        vs = {}
        if line.get("home_spread") is not None:
            vs["margin"] = round(g["margin"] - (-line["home_spread"]), 1)   # + = model likes home more
        if line.get("total") is not None:
            vs["total"] = round(g["total"] - line["total"], 1)
        if mkt["home_win"] is not None:
            vs["home_win"] = round(g["home_win"] - mkt["home_win"], 3)
        g["vs_market"] = vs
        try:
            g["why"] = explain(g, line, form, proj_by.get(g["game_id"]), ratings, repl, scale, abbr, mpg)
        except Exception:
            log.exception("Line notes failed for %s", g["game_id"])
            g["why"] = []
        n += 1
    try:
        sims["market_record"] = market_record(conn, season)
    except Exception:
        log.exception("Market record failed")
        sims["market_record"] = {}
    try:
        sims["line_results"] = line_results(conn, season)
        sims["lit_pending"] = lit_not_final(conn)
    except Exception:
        log.exception("Line results failed")
        sims["line_results"] = {}
    try:   # numbers for the page's halftime projections, and how they've done (since Dec 25, 2026)
        from .halftime import build as build_halftime
        sims["halftime"] = build_halftime(conn, season)
    except Exception:
        log.exception("Halftime numbers failed")
        sims["halftime"] = {}
    sims["market_note"] = ("ESPN's line (DraftKings) next to the model, for reading a game. Not betting advice.")
    return {"games_with_lines": n}
