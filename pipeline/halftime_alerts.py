"""Halftime alerts: a phone notification the moment each game reaches the half (since Dec 25, 2026).

Runs as its own GitHub Actions job ("Halftime alerts"), started by the regular update when a game is about to tip
off or is under way. It checks ESPN's scoreboard every 45 seconds, and when a game shows "Halftime" it sends one
ntfy notification with the halftime score and the second-half projection (worked out the same way as on the page:
see pipeline/export/halftime.py), with a link that opens that game's card so the DraftKings 2nd-half lines can be
typed in. It stops when every game of the day is over, or after about 5.5 hours (the next update starts a new one).

Each notification carries a tag with the ESPN game id, and ntfy keeps recent messages, so a restarted job looks at
what it already sent and never sends the same game twice. The topic name comes from the NTFY_TOPIC secret.
"""
import logging
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

from .notify import SERVER, send

log = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
SITE = "https://lutzcody182.github.io/NBA-Dashboard/"
POLL = 45                       # seconds between checks
MAX_RUN = 5.5 * 3600            # GitHub stops a job at 6 hours
SIMS_REFRESH = 20 * 60


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _pair(v):
    a, _, b = str(v or "0-0").partition("-")
    return _num(a), _num(b)


def first_half(summary: dict) -> dict:
    """Halftime score from the line score, and first-half possessions and foul trouble from the box score."""
    comps = (((summary.get("header") or {}).get("competitions") or [{}])[0]).get("competitors") or []
    side = {c.get("homeAway"): c for c in comps}
    h, a = side.get("home") or {}, side.get("away") or {}

    def q(c, i):
        ls = c.get("linescores") or []
        x = ls[i] if i < len(ls) else {}
        return _num(x.get("displayValue", x.get("value")))

    if len(h.get("linescores") or []) < 2 or len(a.get("linescores") or []) < 2:
        return {}
    out = {"h1h": q(h, 0) + q(h, 1), "h1a": q(a, 0) + q(a, 1), "home_abbr": (h.get("team") or {}).get("abbreviation", "HOME"),
           "away_abbr": (a.get("team") or {}).get("abbreviation", "AWAY"), "fouls": []}
    poss = []
    for t in (summary.get("boxscore") or {}).get("players", []):
        st = (t.get("statistics") or [{}])[0]
        keys = st.get("keys") or []
        ix = {k: i for i, k in enumerate(keys)}
        tot = {"fga": 0.0, "fta": 0.0, "oreb": 0.0, "tov": 0.0}
        for ath in st.get("athletes") or []:
            s = ath.get("stats") or []
            if ath.get("didNotPlay") or not s:
                continue
            g = lambda k: s[ix[k]] if k in ix and ix[k] < len(s) else None
            tot["fga"] += _pair(g("fieldGoalsMade-fieldGoalsAttempted"))[1]
            tot["fta"] += _pair(g("freeThrowsMade-freeThrowsAttempted"))[1]
            tot["oreb"] += _num(g("offensiveRebounds"))
            tot["tov"] += _num(g("turnovers"))
            pf = _num(g("fouls"))
            if pf >= 3:
                out["fouls"].append(f"{(ath.get('athlete') or {}).get('shortName') or (ath.get('athlete') or {}).get('displayName', '')} {int(pf)}")
        poss.append(tot["fga"] + 0.44 * tot["fta"] - tot["oreb"] + tot["tov"])
    if len(poss) == 2:
        out["poss"] = sum(poss) / 2
    return out


def project(game: dict, coef: dict, half: dict) -> dict:
    """The page's halftime projection (without the out-for-the-2nd-half toggles)."""
    h1m = half["h1h"] - half["h1a"]
    pace = (game.get("inputs") or {}).get("pace") or 98.0
    m2 = game["margin"] / 2 + coef["lead_coef"] * h1m
    t2 = game["total"] / 2 + (coef["pace_coef"] * (half["poss"] - pace / 2 - coef["pace_center"]) if "poss" in half else 0.0)
    pwin = 0.5 * (1 + math.erf((h1m + m2) / (coef.get("sd_margin") or 10.5) / math.sqrt(2)))
    return {"m2": m2, "t2": t2, "home2": (t2 + m2) / 2, "away2": (t2 - m2) / 2, "pwin": pwin}


def message(half: dict, p: dict) -> tuple:
    hm, aw = half["home_abbr"], half["away_abbr"]
    title = f"Halftime: {aw} {int(half['h1a'])}, {hm} {int(half['h1h'])}"
    if not p:
        return title, "No projection for this game. Open the card to see the score."
    side = "even" if abs(p["m2"]) < 0.25 else f"{hm if p['m2'] > 0 else aw} by {abs(p['m2']):.1f}"
    fh, fa = half["h1h"] + p["home2"], half["h1a"] + p["away2"]
    lines = [f"2nd half: {side}, total {p['t2']:.1f}",
             f"Final: {aw} {fa:.0f}, {hm} {fh:.0f} ({hm} {round(100 * p['pwin'])}% to win)"]
    if half.get("fouls"):
        lines.append("3+ fouls: " + ", ".join(half["fouls"][:4]))
    if "poss" not in half:
        lines.append("(pace part left out: no first-half box score)")
    lines.append("Tap to enter DraftKings' 2nd-half lines. Not betting advice.")
    return title, "\n".join(lines)


def already_sent(topic: str, session) -> set:
    """ESPN ids of games already alerted, from ntfy's recent messages."""
    try:
        r = session.get(f"{SERVER}/{topic}/json", params={"poll": "1", "since": "12h"}, timeout=20)
        r.raise_for_status()
    except Exception:
        log.warning("Couldn't read recent notifications; carrying on")
        return set()
    out = set()
    import json
    for line in r.text.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        for t in m.get("tags") or []:
            if t.startswith("ht-"):
                out.add(t[3:])
    return out


def run(topic: str, session=None, max_run: float = MAX_RUN, poll: float = POLL, clock=time.time, sleep=time.sleep) -> dict:
    s = session or requests.Session()
    start = clock()
    sent = already_sent(topic, s)
    sims, sims_at = {}, -1e9
    stats = {"sent": 0, "checks": 0}
    while clock() - start < max_run:
        if clock() - sims_at > SIMS_REFRESH:
            try:
                r = s.get(SITE + "data/sims.json", timeout=30)
                r.raise_for_status()
                sims, sims_at = r.json(), clock()
            except Exception:
                log.warning("Couldn't load sims.json; alerts go out without projections until it loads")
        day = datetime.now(ET).strftime("%Y%m%d")
        try:
            r = s.get(f"{ESPN}/scoreboard", params={"dates": day}, timeout=20)
            r.raise_for_status()
            events = r.json().get("events") or []
        except Exception:
            log.warning("Scoreboard check failed")
            sleep(poll)
            continue
        stats["checks"] += 1
        by_id = {str(g["game_id"])[-9:]: g for g in sims.get("games", [])}
        coef = (sims.get("halftime") or {}).get("coef")
        for ev in events:
            st = (ev.get("status") or {}).get("type") or {}
            eid = str(ev.get("id"))
            if st.get("name") != "STATUS_HALFTIME" or eid in sent:
                continue
            try:
                summ = s.get(f"{ESPN}/summary", params={"event": eid}, timeout=20)
                summ.raise_for_status()
                half = first_half(summ.json())
            except Exception:
                log.warning("Summary for %s failed; trying again next check", eid)
                continue
            if not half:
                continue
            game = by_id.get(eid)
            p = project(game, coef, half) if game and coef else {}
            title, body = message(half, p)
            click = SITE + (f"?game={game['game_id']}#games" if game else "#games")
            try:
                send(topic, title, body, session=s, priority="high", tags=f"basketball,ht-{eid}", click=click)
                sent.add(eid)
                stats["sent"] += 1
                log.info("Sent: %s", title)
            except Exception:
                log.warning("Notification for %s failed; trying again next check", eid)
        states = [((e.get("status") or {}).get("type") or {}).get("state") for e in events]
        soon = [e for e in events if ((e.get("status") or {}).get("type") or {}).get("state") == "pre"
                and datetime.fromisoformat(e["date"].replace("Z", "+00:00")) - datetime.now(timezone.utc) < timedelta(hours=3)]
        if not events or (all(x == "post" for x in states)) or ("in" not in states and not soon):
            log.info("No game live or tipping off within 3 hours; stopping")
            break
        sleep(poll)
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    topic = os.environ.get("NTFY_TOPIC")
    if not topic:
        print("NTFY_TOPIC is not set; nothing to do.")
        sys.exit(0)
    print(run(topic))
