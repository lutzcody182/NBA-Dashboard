"""Defense types: a team is given the type whose centre it is closest to, with its standout traits."""
import numpy as np

from pipeline.export import defense_types as DT


def test_classify_types_and_traits():
    rng = np.random.default_rng(0)
    base = {"sh_rim": 0.32, "sh_paint": 0.15, "sh_mid": 0.12, "sh_c3": 0.09, "sh_ab3": 0.32, "tov": 0.14, "fta": 0.26}
    sd = {"sh_rim": 0.02, "sh_paint": 0.015, "sh_mid": 0.015, "sh_c3": 0.008, "sh_ab3": 0.02, "tov": 0.008, "fta": 0.02}
    prof = {t: {f: base[f] + sd[f] * rng.normal() for f in base} for t in range(29)}
    prof[99] = {**base, "sh_rim": 0.22, "sh_paint": 0.18}            # takes away the rim, gives up the paint
    out = DT.classify(prof)
    assert len(out) == 30 and out[99]["type"] == "rim_protector"
    assert "allows the fewest shots at the rim" in out[99]["traits"]
    assert DT.classify({1: base}) == {}                               # too few teams to compare
    assert DT._ordinal(2) == "2nd" and DT._ordinal(11) == "11th" and DT._ordinal(23) == "23rd"
