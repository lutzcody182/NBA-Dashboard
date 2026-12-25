"""Halftime phone alerts (pipeline/halftime_alerts.py), with ESPN and ntfy faked."""
import json

from pipeline import halftime_alerts as HA

KEYS = ["minutes", "points", "fieldGoalsMade-fieldGoalsAttempted", "freeThrowsMade-freeThrowsAttempted",
        "offensiveRebounds", "turnovers", "fouls"]


def _summary():
    def ath(name, fga, fta, oreb, tov, pf):
        return {"athlete": {"displayName": name, "shortName": name}, "stats": ["15", "8", f"4-{fga}", f"2-{fta}", str(oreb), str(tov), str(pf)]}
    team = lambda home: {"team": {"abbreviation": "LAL" if home else "PHI"}, "statistics": [{"keys": KEYS, "athletes":
        [ath("A. Star" if home else "B. Star", 20, 10, 4, 6, 4 if home else 1), ath("Bench", 25, 5, 2, 2, 0)]}]}
    return {"header": {"competitions": [{"competitors": [
        {"homeAway": "home", "team": {"abbreviation": "LAL"}, "linescores": [{"displayValue": "31"}, {"displayValue": "29"}]},
        {"homeAway": "away", "team": {"abbreviation": "PHI"}, "linescores": [{"displayValue": "25"}, {"displayValue": "30"}]}]}]},
        "boxscore": {"players": [team(True), team(False)]}}


def test_first_half_and_projection():
    half = HA.first_half(_summary())
    assert half["h1h"] == 60 and half["h1a"] == 55
    assert half["poss"] == 45 + 0.44 * 15 - 6 + 8 and half["fouls"] == ["A. Star 4"]
    game = {"margin": 6.0, "total": 226.0, "inputs": {"pace": 98.0}}
    coef = {"lead_coef": -0.2, "pace_coef": 0.5, "pace_center": 7.0, "sd_margin": 10.5}
    p = HA.project(game, coef, half)
    assert abs(p["m2"] - (3.0 - 1.0)) < 1e-9
    assert abs(p["t2"] - (113 + 0.5 * (half["poss"] - 49 - 7))) < 1e-9
    title, body = HA.message(half, p)
    assert title == "Halftime: PHI 55, LAL 60" and "LAL by 2.0" in body and "3+ fouls: A. Star 4" in body


class FakeSession:
    def __init__(self, states, already=()):
        self.states, self.i, self.posts, self.already = states, 0, [], already

    def get(self, url, params=None, timeout=None):
        class R:
            def __init__(s, data=None, text=""):
                s._d, s.text = data, text
            def raise_for_status(s):
                pass
            def json(s):
                return s._d
        if url.endswith("/json"):
            return R(text="\n".join(json.dumps({"tags": ["basketball", f"ht-{e}"]}) for e in self.already))
        if url.endswith("sims.json"):
            return R({"games": [{"game_id": "00226E401909099", "margin": 6.0, "total": 226.0, "inputs": {"pace": 98.0}}],
                      "halftime": {"coef": {"lead_coef": -0.2, "pace_coef": 0.5, "pace_center": 7.0, "sd_margin": 10.5}}})
        if url.endswith("/scoreboard"):
            st = self.states[min(self.i, len(self.states) - 1)]
            self.i += 1
            return R({"events": [{"id": "401909099", "date": "2026-12-25T22:00Z",
                                  "status": {"type": {"name": st[0], "state": st[1]}}}]})
        if url.endswith("/summary"):
            return R(_summary())
        raise AssertionError(url)

    def post(self, url, data=None, timeout=None, headers=None):
        self.posts.append((url, data.decode(), headers))
        class R:
            def raise_for_status(s):
                pass
        return R()


def test_one_alert_per_game_and_stops_when_done():
    s = FakeSession([("STATUS_IN_PROGRESS", "in"), ("STATUS_HALFTIME", "in"), ("STATUS_HALFTIME", "in"),
                     ("STATUS_IN_PROGRESS", "in"), ("STATUS_FINAL", "post")])
    out = HA.run("topic", session=s, sleep=lambda x: None)
    assert out["sent"] == 1 and len(s.posts) == 1
    url, body, headers = s.posts[0]
    assert headers["Tags"] == "basketball,ht-401909099" and "?game=00226E401909099" in headers["Click"]
    assert out["checks"] == 5


def test_restart_does_not_repeat():
    s = FakeSession([("STATUS_HALFTIME", "in"), ("STATUS_FINAL", "post")], already=["401909099"])
    assert HA.run("topic", session=s, sleep=lambda x: None)["sent"] == 0
