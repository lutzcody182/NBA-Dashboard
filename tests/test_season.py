"""Season tab pieces: best-of-7 odds, win-probability curves, and leaving the NBA Cup final out of standings."""
from pipeline import db
from pipeline.export import season as SE


def _db(tmp_path):
    c = db.connect(tmp_path / "t.sqlite")
    c.execute("PRAGMA foreign_keys = OFF")                   # only the tables these functions read are filled
    return c


def test_series_win():
    assert abs(SE._series_win(0.5, 0.5) - 0.5) < 1e-9
    p = SE._series_win(0.6, 0.6)
    assert 0.70 < p < 0.72                                   # a 60% team wins a best-of-7 about 71% of the time
    assert SE._series_win(0.6, 0.4) > 0.5                    # home court alone tips an even matchup


def test_cup_final_left_out(tmp_path):
    c = _db(tmp_path)
    rows = []
    for k in range(82):                                      # two teams with a full season each, plus the Cup final
        rows.append((f"g{k}", "2026-27", "regular", "2026-11-01", 1, 2, 0))
    rows.append(("cup", "2026-27", "regular", "2026-12-16", 1, 2, 1))
    rows.append(("intl", "2026-27", "regular", "2026-11-10", 3, 4, 1))   # a neutral-site game that counts
    c.executemany("""INSERT INTO games (game_id, season_id, season_type, game_date, home_team_id, away_team_id,
                     neutral_site, status, source, fetched_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'final', 't', 't')""", rows)
    g = SE._season_games(c, "2026-27")
    assert "cup" not in set(g.game_id) and "intl" in set(g.game_id) and len(g) == 83


def test_win_prob_curve(tmp_path):
    c = _db(tmp_path)
    c.execute("""INSERT INTO games (game_id, season_id, season_type, game_date, tip_utc, home_team_id, away_team_id,
                 status, home_score, away_score, source, fetched_at) VALUES ('g1', '2026-27', 'regular', '2026-12-20',
                 '2026-12-21T00:00:00Z', 1, 2, 'final', 3, 2, 't', 't')""")
    c.execute("""INSERT INTO model_runs (run_id, started_at, run_type, model_version, data_cutoff, status)
                 VALUES (1, '2026-12-20T20:00:00Z', 'daily', 't', 't', 'ok')""")
    c.execute("""INSERT INTO game_projections (run_id, game_id, n_sims, home_win_prob, spread_mean)
                 VALUES (1, 'g1', 100, 0.62, 4.0)""")
    plays = [(1, 1, 100.0, 2, 2, "fg", 2, 1), (2, 4, 2870.0, 1, 1, "fg", 3, 1)]   # away scores early; home wins late
    c.executemany("""INSERT INTO pbp_plays (game_id, n, period, t, team_id, player_id, kind, value, made)
                     VALUES ('g1', ?, ?, ?, ?, ?, ?, ?, ?)""", plays)
    out = SE.win_prob(c, "2026-27")
    x = out["games"]["g1"]
    assert x["pre_wp"] > 0.5                                 # home favored by 4 before the game
    wps = [p for _, p in x["series"]]
    assert wps[-1] == 1.0 and wps[1] < x["pre_wp"]           # dips after the away basket, ends at 100%
    assert x["winner_low"] == min(wps) < x["pre_wp"]         # its low point came right after that basket
    assert x["swings"] and x["swings"][0]["team_id"] == 1
