"""Put back history lost in the Dec 30, 2026 wipe.

At 6:30 PM ET on Dec 30 a run's upload of the database failed after GitHub had already deleted the old copy, so the
next run found no saved database, started over, and an old repair step loaded the Dec 11 copy. Games and box
scores came back from ESPN, but what can't be downloaded again was gone: the model's runs and projections from
Dec 11 to Dec 29, the DraftKings line history and the injury reports.

This module merges a patch (a small SQLite file holding just those rows, taken from a copy of the database made
on Dec 29 at 6:03 PM ET) into the live database:

  * model runs and injury reports made since the wipe are renumbered to come after the patch's, so the newest
    run is still the one with the highest number, and their projections and report entries follow them;
  * the patch's runs, projections, injury scenarios, reports, report entries, line history, game lineups,
    players and id mappings are added (rows already there are kept);
  * a row in maintenance_log records it, so it runs once.

Usage: python -m pipeline.restore_patch db/nba.sqlite patch.sqlite
"""
import sqlite3
import sys
from datetime import datetime, timezone

APPEND = ["model_runs", "game_projections", "player_projections", "injury_scenarios", "injury_reports",
          "injury_report_entries"]
KEEP_EXISTING = ["espn_lines", "game_lineups", "players", "id_map"]


def apply(db_path: str, patch_path: str) -> dict:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("CREATE TABLE IF NOT EXISTS maintenance_log (key TEXT PRIMARY KEY, applied_at TEXT NOT NULL, notes TEXT)")
    conn.execute("ATTACH DATABASE ? AS patch", (patch_path,))
    info = dict(conn.execute("SELECT key, value FROM patch.patch_info").fetchall())
    name = info["name"]
    if conn.execute("SELECT 1 FROM maintenance_log WHERE key = ?", (name,)).fetchone():
        conn.execute("DETACH DATABASE patch")
        return {"status": "already applied", "name": name}
    run_floor, report_floor = int(info["run_floor"]), int(info["report_floor"])
    run_max, report_max = int(info["run_max"]), int(info["report_max"])
    live_runs = conn.execute("SELECT COALESCE(MAX(run_id), 0) FROM model_runs").fetchone()[0]
    if conn.execute("SELECT 1 FROM model_runs WHERE run_id > ? AND run_id <= ? AND started_at IN "
                    "(SELECT started_at FROM patch.model_runs)", (run_floor, run_max)).fetchone():
        raise SystemExit("The patch's runs are already in the database; nothing changed.")
    run_shift, report_shift = run_max - run_floor, report_max - report_floor
    out = {"name": name}
    with conn:
        # 1. make room: everything made since the wipe moves past the patch's numbers (largest first)
        for t in ("player_projections", "game_projections", "injury_scenarios"):
            conn.execute(f"UPDATE {t} SET run_id = run_id + ? WHERE run_id > ?", (run_shift, run_floor))
        conn.execute("UPDATE model_runs SET run_id = run_id + ? WHERE run_id > ?", (run_shift, run_floor))
        conn.execute("UPDATE injury_report_entries SET report_id = report_id + ? WHERE report_id > ?",
                     (report_shift, report_floor))
        conn.execute("UPDATE injury_reports SET report_id = report_id + ? WHERE report_id > ?",
                     (report_shift, report_floor))
        out["runs_renumbered"] = max(0, live_runs - run_floor)
        # 2. add the patch's rows
        for t in APPEND:
            n = conn.execute(f"INSERT INTO main.{t} SELECT * FROM patch.{t}").rowcount
            out[t] = n
        for t in KEEP_EXISTING:
            n = conn.execute(f"INSERT OR IGNORE INTO main.{t} SELECT * FROM patch.{t}").rowcount
            out[t] = n
        # 3. keep the id counters ahead of everything
        for t, col in (("model_runs", "run_id"), ("injury_reports", "report_id")):
            mx = conn.execute(f"SELECT MAX({col}) FROM {t}").fetchone()[0]
            conn.execute("UPDATE sqlite_sequence SET seq = MAX(seq, ?) WHERE name = ?", (mx, t))
        conn.execute("INSERT INTO maintenance_log VALUES (?, ?, ?)",
                     (name, datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), str(out)))
    conn.execute("DETACH DATABASE patch")
    conn.close()
    out["status"] = "applied"
    return out


if __name__ == "__main__":
    print(apply(sys.argv[1], sys.argv[2]))
