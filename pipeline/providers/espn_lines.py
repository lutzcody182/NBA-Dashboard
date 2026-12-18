"""ESPN's betting line for upcoming games (since Dec 18, 2026).

ESPN's scoreboard carries one sportsbook's line per game (DraftKings at the
moment): spread, total and moneyline, each with the opening and current
number. It is read for today and tomorrow (US Eastern) on every run and a
row is saved only when something changed, so the history shows how a line
moved. This is for showing the market's view next to the model's; nothing
here places or recommends bets.
"""
import logging
from datetime import datetime, timedelta
from typing import Optional

import requests

from ..util import utc_now_iso
from .espn import BASE, ET, HEADERS, make_game_id

log = logging.getLogger(__name__)
DAY_URL = BASE + "/scoreboard?dates={day}"
FIELDS = ("provider", "home_spread", "total", "home_ml", "away_ml",
          "open_home_spread", "open_total", "open_home_ml", "open_away_ml")


def _num(v) -> Optional[float]:
    """'+4.5' -> 4.5, 'o211.5' -> 211.5, 'EVEN' -> 100, '' -> None."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().lower().lstrip("ou")
    if s in ("even", "ev"):
        return 100.0
    if s in ("pk", "pick", "pick'em"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return None


def _int(v) -> Optional[int]:
    x = _num(v)
    return int(round(x)) if x is not None else None


def _pick(block: dict, side: str, when: str, key: str):
    return (((block or {}).get(side) or {}).get(when) or {}).get(key)


def parse_lines(data: dict) -> list:
    """Scoreboard JSON -> one dict per scheduled game that has a line."""
    out = []
    for e in (data or {}).get("events", []):
        season = e.get("season") or {}
        gid = make_game_id(season.get("type") or 0, season.get("year") or 0, e.get("id"))
        c = (e.get("competitions") or [{}])[0]
        state = (((c.get("status") or {}).get("type") or {}).get("state") or "").lower()
        odds = (c.get("odds") or [])
        if not gid or not odds or state not in ("pre", ""):
            continue                      # only lines from before tip-off
        o = odds[0]
        ps, tot, ml = o.get("pointSpread") or {}, o.get("total") or {}, o.get("moneyline") or {}
        row = {
            "game_id": gid,
            "provider": ((o.get("provider") or {}).get("name")) or None,
            "home_spread": _num(_pick(ps, "home", "close", "line")),
            "total": _num(_pick(tot, "over", "close", "line")),
            "home_ml": _int(_pick(ml, "home", "close", "odds")),
            "away_ml": _int(_pick(ml, "away", "close", "odds")),
            "open_home_spread": _num(_pick(ps, "home", "open", "line")),
            "open_total": _num(_pick(tot, "over", "open", "line")),
            "open_home_ml": _int(_pick(ml, "home", "open", "odds")),
            "open_away_ml": _int(_pick(ml, "away", "open", "odds")),
        }
        if row["total"] is None:
            row["total"] = _num(o.get("overUnder"))
        if row["home_spread"] is None and o.get("spread") is not None:
            # 'spread' is the favorite's number without a side; the favorite flag says whose it is
            fav_home = bool((o.get("homeTeamOdds") or {}).get("favorite"))
            sp = abs(float(o["spread"]))
            row["home_spread"] = -sp if fav_home else sp
        if row["home_spread"] is None and row["total"] is None:
            continue
        out.append(row)
    return out


def store(conn, rows: list, fetched_at: Optional[str] = None) -> int:
    """Save each game's line if it differs from the last one saved. Returns rows written."""
    fetched_at = fetched_at or utc_now_iso()
    n = 0
    for r in rows:
        last = conn.execute(f"SELECT {', '.join(FIELDS)} FROM espn_lines WHERE game_id = ? "
                            "ORDER BY fetched_at DESC LIMIT 1", (r["game_id"],)).fetchone()
        if last is not None and tuple(last) == tuple(r[f] for f in FIELDS):
            continue
        conn.execute(f"INSERT OR REPLACE INTO espn_lines (game_id, fetched_at, {', '.join(FIELDS)}) "
                     f"VALUES (?, ?, {', '.join('?' * len(FIELDS))})",
                     (r["game_id"], fetched_at, *(r[f] for f in FIELDS)))
        n += 1
    conn.commit()
    return n


def fetch(conn, session: Optional[requests.Session] = None, now: Optional[datetime] = None) -> dict:
    """Read today's and tomorrow's lines and save the changes."""
    session = session or requests.Session()
    session.headers.update(HEADERS)
    now = now or datetime.now(ET)
    seen, written = 0, 0
    for d in (now.date(), now.date() + timedelta(days=1)):
        r = session.get(DAY_URL.format(day=d.strftime("%Y%m%d")), timeout=30)
        r.raise_for_status()
        rows = parse_lines(r.json())
        seen += len(rows)
        written += store(conn, rows)
    return {"status": "ok", "games_with_lines": seen, "changed": written}
