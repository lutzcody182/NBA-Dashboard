"""Out players who just changed teams keep their status until the new team's report lists them (Dec 30, 2026)."""
from pipeline import db
from pipeline.models.projections import carried_statuses


def _setup(tmp_path):
    c = db.connect(tmp_path / "t.sqlite")
    c.execute("PRAGMA foreign_keys = OFF")
    c.executemany("INSERT INTO teams (team_id, abbr, city, name) VALUES (?, ?, ?, ?)",
                  [(1, "GSW", "Golden State", "Warriors"), (2, "WAS", "Washington", "Wizards")])
    c.execute("""INSERT INTO injury_reports (report_id, report_time_et, source_url, parse_ok, fetched_at)
                 VALUES (1, '2026-12-28T23:30', 'x', 1, 't')""")
    # 10: out all season with GSW, now on WAS; 11: sat one game for GSW, played two days earlier;
    # 12: listed by his own (current) team earlier but not now -> cleared, not carried
    c.executemany("""INSERT INTO injury_report_entries (report_id, team_id, player_id, player_name_raw, status, reason)
                     VALUES (1, ?, ?, ?, 'out', ?)""",
                  [(1, 10, "KP", "Not With Team"), (1, 11, "DG", "Back"), (2, 12, "XX", "Ankle")])
    c.execute("""INSERT INTO games (game_id, season_id, season_type, game_date, home_team_id, away_team_id, status,
                 source, fetched_at) VALUES ('g1', '2026-27', 'regular', '2026-12-26', 1, 2, 'final', 't', 't')""")
    c.execute("""INSERT INTO player_game_stats (game_id, player_id, team_id, seconds, source, fetched_at)
                 VALUES ('g1', 11, 1, 1500, 't', 't')""")
    return c


def test_long_absence_carries_to_new_team(tmp_path):
    c = _setup(tmp_path)
    out = carried_statuses(c, "2026-12-29T18:00", 2, {10: "KP", 11: "DG", 12: "XX"}, {})
    assert set(out) == {10}
    assert out[10]["status"] == "out" and "GSW" in out[10]["reason"]
    # once the new team's report lists him, its status is used instead
    assert carried_statuses(c, "2026-12-29T18:00", 2, {10: "KP"}, {10: {"status": "questionable"}}) == {}
