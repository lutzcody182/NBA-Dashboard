"""Merging the Dec 29 history patch into a database rebuilt after the Dec 30, 2026 wipe."""
import sqlite3

from pipeline import db
from pipeline.restore_patch import apply


def _runs(c, rows):
    c.executemany("""INSERT INTO model_runs (run_id, started_at, run_type, model_version, data_cutoff, status)
                     VALUES (?, ?, 'daily', 't', 't', 'ok')""", rows)
    c.executemany("INSERT INTO game_projections (run_id, game_id, n_sims, home_win_prob) VALUES (?, 'g', 1, 0.5)",
                  [(r[0],) for r in rows])


def test_patch_fills_the_gap_and_keeps_newest_last(tmp_path):
    live = db.connect(tmp_path / "live.sqlite")
    live.execute("PRAGMA foreign_keys = OFF")
    _runs(live, [(1, "2026-12-10T00:00Z"), (2, "2026-12-31T00:00Z"), (3, "2026-12-31T00:30Z")])  # 2, 3: after the wipe
    live.commit()
    src = db.connect(tmp_path / "src.sqlite")
    src.execute("PRAGMA foreign_keys = OFF")
    _runs(src, [(2, "2026-12-20T00:00Z"), (3, "2026-12-29T00:00Z")])
    src.execute("INSERT INTO espn_lines (game_id, fetched_at, home_spread, total) VALUES ('g', '2026-12-20T00:00Z', -2, 220)")
    src.commit()
    src.close()
    patch = sqlite3.connect(tmp_path / "patch.sqlite")
    patch.execute(f"ATTACH DATABASE '{tmp_path / 'src.sqlite'}' AS s")
    for t in ("model_runs", "game_projections", "player_projections", "injury_scenarios", "injury_reports",
              "injury_report_entries", "espn_lines", "game_lineups", "players", "id_map"):
        sql = patch.execute("SELECT sql FROM s.sqlite_master WHERE name = ?", (t,)).fetchone()[0]
        patch.execute(sql)
        patch.execute(f"INSERT INTO main.{t} SELECT * FROM s.{t}")
    patch.execute("CREATE TABLE patch_info (key TEXT PRIMARY KEY, value TEXT)")
    patch.executemany("INSERT INTO patch_info VALUES (?, ?)", [("name", "t"), ("run_floor", "1"), ("report_floor", "0"),
                                                               ("run_max", "3"), ("report_max", "0")])
    patch.commit()
    patch.close()
    live.close()
    out = apply(str(tmp_path / "live.sqlite"), str(tmp_path / "patch.sqlite"))
    assert out["status"] == "applied" and out["model_runs"] == 2 and out["espn_lines"] == 1
    c = sqlite3.connect(tmp_path / "live.sqlite")
    runs = c.execute("SELECT run_id, started_at FROM model_runs ORDER BY run_id").fetchall()
    assert [r[1] for r in runs] == ["2026-12-10T00:00Z", "2026-12-20T00:00Z", "2026-12-29T00:00Z",
                                    "2026-12-31T00:00Z", "2026-12-31T00:30Z"]
    assert c.execute("SELECT COUNT(*) FROM game_projections").fetchone()[0] == 5
    assert apply(str(tmp_path / "live.sqlite"), str(tmp_path / "patch.sqlite"))["status"] == "already applied"
