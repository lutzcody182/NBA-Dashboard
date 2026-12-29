"""ESPN betting lines: parsing, saving only changes, and the notes next to each projection.

fixtures/espn_lines_20261218.json holds the lines ESPN showed for Dec 18, 2026 (DraftKings),
trimmed to the fields used, plus a game in progress and one without a line (both skipped).
"""
import json
import sqlite3
from pathlib import Path

from pipeline.providers import espn_lines as EL
from pipeline.export import market as M

FIX = Path(__file__).parent / "fixtures" / "espn_lines_20261218.json"


def _db():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    from pipeline.db import MIGRATIONS
    c.executescript(MIGRATIONS[6])
    return c


def test_parse_lines():
    rows = EL.parse_lines(json.loads(FIX.read_text()))
    assert len(rows) == 12                                    # live game and no-line game skipped
    r = next(x for x in rows if x["game_id"] == "00226E401910133")
    assert r["home_spread"] == 4.5 and r["open_home_spread"] == 3.5      # home team getting 4.5
    assert r["total"] == 211.5 and r["open_total"] == 213.5
    assert r["home_ml"] == 145 and r["away_ml"] == -172 and r["provider"] == "DraftKings"
    assert EL._num("EVEN") == 100.0 and EL._num("u219") == 219.0 and EL._num(None) is None


def test_store_only_changes():
    c = _db()
    rows = EL.parse_lines(json.loads(FIX.read_text()))
    assert EL.store(c, rows, "2026-12-18T14:00:00Z") == 12
    assert EL.store(c, rows, "2026-12-18T14:30:00Z") == 0             # nothing moved
    rows[0]["home_spread"] = 5.5
    assert EL.store(c, rows, "2026-12-18T15:00:00Z") == 1
    assert c.execute("SELECT COUNT(*) FROM espn_lines").fetchone()[0] == 13


def test_no_vig_and_text():
    p = M.no_vig(145, -172)
    assert 0.38 < p < 0.42                                    # +145 home dog, about 39-40%
    assert M.no_vig(None, -110) is None
    assert M._fav(4.5, "CHA", "OKC") == "OKC -4.5" and M._fav(-2.5, "BOS", "NYK") == "BOS -2.5"
    assert M._fav(0.0, "A", "B") == "pick'em"


def test_explain_parts_and_flags():
    g = {"home_team_id": 1, "away_team_id": 2, "margin": 2.0, "total": 220.0, "total_adjust": -2.2,
         "inputs": {"pace": 100.0, "home_court": 2.0, "schedule": 0.0, "schedule_detail": {},
                    "roster_home": (-1.0, 0.0), "roster_away": (0.0, 0.0)}}
    line = {"home_spread": -5.5, "open_home_spread": -3.5, "total": 225.5, "open_total": 225.0}
    form = {1: (2.0, 9.0, 20), 2: (0.0, 1.0, 20)}
    proj = {"teams": {"1": {"players": [
        {"player_id": 10, "name": "Star Guy", "status": "questionable", "min_if_plays": 34, "appear": {"p": 0.5}},
        {"player_id": 11, "name": "Big Out", "status": "out", "min": 0, "min_if_plays": None}]}, "2": {"players": []}}}
    ratings = {10: (4.0, 1.0, 3000), 11: (3.0, 1.0, 3000)}
    why = M.explain(g, line, form, proj, ratings, (0.0, 0.0), 1.5, {1: "HOM", 2: "AWY"}, mpg={11: 30.0})
    kinds = [w["kind"] for w in why]
    assert kinds[0] == "parts" and "team matchup HOM by 1.0" in why[0]["text"]   # 2 - 2 (home) + 1 (roster)
    assert any("Big Out (~3.8 pts)" in w["text"] for w in why)     # usual 30 min: 1.5 * 4 * 30/48
    assert "status" in kinds and "out" in kinds and "form" in kinds and "move" in kinds and "total" in kinds
    assert any("toward the model" not in w["text"] and "away from the model" in w["text"]
               for w in why if w["kind"] == "move")              # line went from -3.5 to -5.5, model has 2


def test_line_results_grading():
    """The model's lean against the closing line, graded once the game is final."""
    c = _db()
    c.executescript("""
        CREATE TABLE games (game_id TEXT, season_id TEXT, status TEXT, game_date TEXT, tip_utc TEXT,
                            home_team_id INT, away_team_id INT, home_score INT, away_score INT);
        CREATE TABLE model_runs (run_id INT, started_at TEXT);
        CREATE TABLE game_projections (run_id INT, game_id TEXT, spread_mean REAL, total_mean REAL);""")
    c.execute("INSERT INTO model_runs VALUES (1, '2026-12-18T20:00:00Z')")
    rows = [  # game, home score, away score, home spread, total, model margin, model total
        ("g1", 120, 108, 3.5, 211.5, 3.7, 210.1),    # model likes home +7.2 vs line; home won by 12 -> right
        ("g2", 100, 110, -4.5, 220.0, 2.0, 225.0),   # model likes away (2 < 4.5); away won -> right; over 210? no -> wrong
        ("g3", 110, 105, -5.0, 215.0, 5.2, 215.2),   # lean under half a point both ways -> not graded
        ("g4", 105, 100, -5.0, 205.0, 8.0, 210.0),   # model likes home; home won by exactly 5 -> push; total 205 -> push
    ]
    for gid, hs, as_, sp, tot, mm, mt in rows:
        c.execute("INSERT INTO games VALUES (?, '2026-27', 'final', '2026-12-18', '2026-12-19T00:00:00Z', 1, 2, ?, ?)",
                  (gid, hs, as_))
        c.execute("INSERT INTO espn_lines (game_id, fetched_at, provider, home_spread, total) VALUES (?, ?, 'DraftKings', ?, ?)",
                  (gid, "2026-12-18T23:00:00Z", sp, tot))
        c.execute("INSERT INTO game_projections VALUES (1, ?, ?, ?)", (gid, mm, mt))
    r = M.line_results(c, "2026-27")
    g = r["games"]
    assert g["g1"]["spread_side"] == "home" and g["g1"]["spread_result"] == "won"
    assert g["g1"]["total_side"] == "under" and g["g1"]["total_result"] == "lost"   # 228 went over 211.5
    assert g["g2"]["spread_side"] == "away" and g["g2"]["spread_result"] == "won"
    assert g["g2"]["total_side"] == "over" and g["g2"]["total_result"] == "lost"
    assert g["g3"]["spread_side"] is None and g["g3"]["total_result"] is None
    assert g["g4"]["spread_result"] == "push" and g["g4"]["total_result"] == "push"
    rec = r["record"]["all"]
    assert rec["spread"] == {"won": 2, "lost": 0, "push": 1} and rec["total"] == {"won": 0, "lost": 2, "push": 1}
    assert rec["spread_big"] == {"won": 1, "lost": 0, "push": 1}       # g1 7.2 and g4 13 apart; g2 only 2.5


def test_highlighted_tracker():
    from pipeline.export.market import highlighted
    games = {
        "a": {"game_date": "2026-12-20", "home_team_id": 1, "away_team_id": 2, "home_spread": -3.5, "line_total": 220.0,
              "model_margin": 8.0, "model_total": 221.0, "margin": 10, "total": 230,
              "spread_lean": 4.5, "spread_side": "home", "spread_result": "won",
              "total_lean": 1.0, "total_side": "over", "total_result": "won"},
        "b": {"game_date": "2026-12-21", "home_team_id": 3, "away_team_id": 4, "home_spread": 2.0, "line_total": 230.0,
              "model_margin": -6.0, "model_total": 224.0, "margin": 1, "total": 225,
              "spread_lean": -4.0, "spread_side": "away", "spread_result": "lost",
              "total_lean": -6.0, "total_side": "under", "total_result": "won"},
        "c": {"game_date": "2026-12-21", "home_team_id": 5, "away_team_id": 6, "home_spread": 1.0, "line_total": 210.0,
              "model_margin": 2.0, "model_total": 213.5, "margin": 3, "total": 200,
              "spread_lean": 3.0, "spread_side": "home", "spread_result": "won",
              "total_lean": 3.5, "total_side": "over", "total_result": "lost"},   # exactly 3.5 is not highlighted
    }
    h = highlighted(games)
    assert [(r["game_id"], r["market"]) for r in h["rows"]] == [("b", "total"), ("b", "spread"), ("a", "spread")]
    b_sp = h["rows"][1]
    assert b_sp["team_id"] == 4 and b_sp["line"] == -2.0          # away side, line flipped to the away team
    assert h["all"] == {"won": 2, "lost": 1, "push": 0, "units": round(2 * 100 / 110 - 1, 2)}
    assert h["rows"][0]["running"] == h["all"]["units"]


def test_first_lit_keeps_games_that_faded():
    import pandas as pd
    from pipeline.export.market import _first_lit
    games = pd.DataFrame({"game_id": ["g"], "tip_utc": ["2026-12-28T00:00:00Z"]})
    p = pd.DataFrame({"game_id": ["g"] * 3,
                      "started_at": ["2026-12-27T13:00:00Z", "2026-12-27T15:00:00Z", "2026-12-28T01:00:00Z"],
                      "shown_at": ["2026-12-27T13:05:00Z", "2026-12-27T15:05:00Z", "2026-12-28T01:05:00Z"],
                      "spread_mean": [2.0, 1.0, 9.0], "total_mean": [220.0, 220.0, 220.0]})
    e = pd.DataFrame({"game_id": ["g", "g"], "fetched_at": ["2026-12-27T13:01:00Z", "2026-12-27T15:01:00Z"],
                      "home_spread": [2.5, -0.5], "total": [219.0, 219.0]})
    snap = _first_lit(p, e, games, 3.5)
    # first run: model home by 2 vs line home +2.5 -> 4.5 apart (lit); second run 0.5 apart (faded); third is after tip
    assert set(snap) == {("g", "spread")}
    x = snap[("g", "spread")]
    assert x["home_spread"] == 2.5 and abs(x["lean"] - 4.5) < 1e-9 and x["at"] == "2026-12-27T13:05:00Z"
