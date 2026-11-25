import numpy as np

from nba_ladders import lachy


def _a(**kw):
    rng = np.random.default_rng(0)
    sim = {"minutes": rng.normal(28, 4, 4000), "pts": rng.poisson(12, 4000), "reb": rng.poisson(7, 4000), "ast": rng.poisson(2, 4000)}
    mk = {("pts", 10): 0.6, ("reb", 6): 0.55, ("reb", 8): 0.3}
    books = {"au_median": {("pts", 10): 1.6, ("reb", 6): 1.75, ("reb", 8): 3.5}}
    base = {"pid": 1, "proj_min": 28.0, "base_min": 22.0, "n_comp": 0, "key_new": {2}, "opp_f": {"reb": 1.06},
            "sits": [{"kind": "role", "text": "X out"}], "sim": sim, "mk_books": (mk, books)}
    return base | kw


def test_triggers_role_backup_big_and_matchup():
    score, why = lachy.triggers(_a(), {1: "B", 2: "B"})
    assert score == 3 + 1 + 3 + 1 and any("backup big" in w for w in why)
    assert lachy.triggers(_a(sits=[]), {1: "W", 2: "W"}) == (0.0, [])  # no role trigger, no Lachy spot


def test_price_shape_needs_both_legs_and_range():
    a = _a()
    s = lachy.price_shape(a, (("pts", 10), ("reb", 8)))
    assert s is not None and lachy.EST_RANGE[0] <= s["est"] <= lachy.EST_RANGE[1] and 0 < s["p"] < 1
    assert lachy.price_shape(a, (("pts", 15), ("reb", 8))) is None  # unpriced leg


def test_pra_shapes_stay_near_his_projection_with_real_assist_legs():
    sh = lachy.pra_shapes({"pts": 18.0, "reb": 5.0, "ast": 7.0})
    assert (("pts", 18), ("reb", 5), ("ast", 7)) in sh
    assert all(13.5 <= p <= 23.4 and 3.75 <= r <= 6.5 and 5.25 <= a <= 9.1 for (_, p), (_, r), (_, a) in sh)


def test_no_assist_legs_for_non_creators():
    big = {"ast36": 2.4, "reb36": 12.0}
    assert all(len(x) == 2 and x[1][0] == "reb" for x in lachy.shapes(big, "B", {"pts": 12, "reb": 11, "ast": 2.4}))
    creator = {"ast36": 7.4, "reb36": 6.4}
    sh = lachy.shapes(creator, "G", {"pts": 20, "reb": 4.7, "ast": 8.1})
    assert any(len(x) == 3 for x in sh) and all(k >= 3 for x in sh for s, k in x if s == "ast")
