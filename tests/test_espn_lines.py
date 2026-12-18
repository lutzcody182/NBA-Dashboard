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
