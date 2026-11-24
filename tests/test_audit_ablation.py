import numpy as np
import polars as pl

from nba_ladders import audit_ablation as ab
from nba_ladders import spots


def _a(role: bool, sample: pl.DataFrame | None, hist: pl.DataFrame) -> dict:
    return {"sits": [{"kind": "role"}] if role else [], "sample": sample, "hist": hist,
            "opp_tab": {"BOS": {"pts": 0.9, "reb": 1.1}}, "opp_f": {"pts": 1.05, "reb": 0.95}, "opp_w": spots.OPP_W["W"]}


def test_vectorised_rungs_match_spots_anchored():
    rng = np.random.default_rng(0)
    sim = {"pts": rng.poisson(12, 2000), "reb": rng.poisson(5, 2000), "ast": rng.poisson(3, 2000)}
    hist = pl.DataFrame({"season_id": [spots.SEASON] * 4 + ["22025"] * 6, "pts": [10, 14, 8, 20, 12, 9, 15, 11, 7, 18],
                         "reb": [4, 6, 3, 8, 5, 5, 2, 7, 4, 6], "ast": [2, 3, 1, 5, 2, 4, 3, 2, 1, 3], "3pm": [1] * 10})
    sample = pl.DataFrame({"opponent": ["BOS", "NYK", "BOS"], "pts": [14, 9, 18], "reb": [7, 4, 5], "lw": [1.0, 0.5, 0.25]})
    stat = np.array(["pts", "pts", "reb", "pts+reb", "ast"])
    k = np.array([10.0, 15.0, 6.0, 20.0, 3.0])
    for role in (False, True):
        a = _a(role, sample if role else None, hist)
        if role:
            stat_, k_ = stat[:4], k[:4]  # the matching sample here has no assists column
        else:
            stat_, k_ = stat, k
        ps = ab.sim_p(sim, stat_, k_)
        hr = ab._hist_rate(hist, spots.SEASON, stat_, k_)
        got = ab.anchored_p(a, ps, hr, stat_, k_)
        want = [spots.anchored(a, sim, [(s, int(x))])[0] for s, x in zip(stat_, k_)]
        assert np.allclose(got, want, atol=1e-12)


def test_conversion_substitution_keeps_missing_tracking_missing():
    df = pl.DataFrame({"ast": [3, 0], "reb": [5, 0], "potential_ast": [7, None], "reb_chances": [9, None]})
    out = ab._conv_frames(df)
    assert out["potential_ast"].to_list() == [3.0, None]
    assert out["reb_chances"].to_list() == [5.0, None]


def test_boot_diff_zero_when_identical():
    x = np.arange(10, dtype=float)
    m, lo, hi = ab.boot_diff(x, x, np.array(list("aabbccddee")))
    assert m == lo == hi == 0.0
