"""Halftime second-half projection numbers (pipeline/export/halftime.py)."""
import numpy as np
import pandas as pd

from pipeline.export import halftime as HT


def _games(n=300, seed=1):
    r = np.random.default_rng(seed)
    pre_t, pre_m = r.normal(226, 6, n), r.normal(0, 6, n)
    h1m = r.normal(pre_m / 2, 8)
    pace_dev = r.normal(7, 3, n)
    h2t = pre_t / 2 + 0.5 * (pace_dev - 7) + r.normal(0, 10, n)
    h2m = pre_m / 2 - 0.2 * h1m + r.normal(0, 8, n)
    return pd.DataFrame({"total_mean": pre_t, "spread_mean": pre_m, "h1m": h1m, "pace_dev": pace_dev,
                         "h2t": h2t, "h2m": h2m})


def test_fit_recovers_effects():
    c = HT.fit(_games(3000))
    assert 0.2 < c["pace_coef"] < 0.8 and 6 < c["pace_center"] < 8
    assert -0.3 < c["lead_coef"] < -0.1
    assert 9 < c["sd_total"] < 11.5 and 7 < c["sd_margin"] < 9.5


def test_too_few_games_falls_back_to_pregame_halves():
    d = _games(50)
    c = HT.fit(d)
    assert c["pace_coef"] == 0 and c["lead_coef"] == 0
    m, t = HT.project(c, d)
    assert np.allclose(t, d.total_mean / 2) and np.allclose(m, d.spread_mean / 2)
