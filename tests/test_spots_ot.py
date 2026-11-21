import math

import polars as pl

from nba_ladders.spots import scale_tracking_ot


def test_ot_scaling_keeps_zero_minute_games_finite():
    """Kolek 10 Feb 2026: 0 min in an OT game gave potential_ast 0/0 = NaN and crashed the 21 Nov conditional build."""
    df = pl.DataFrame({"ot": [True, True, False], "minutes": [0.0, 30.0, 20.0], "_raw_min": [0.0, 33.0, 20.0],
                       "potential_ast": [0, 11, 5], "reb_chances": [0, 9, 4]})
    out = scale_tracking_ot(df)
    assert all(math.isfinite(v) for v in out["potential_ast"].to_list() + out["reb_chances"].to_list())
    assert out["potential_ast"].to_list()[0] == 0
    assert out["potential_ast"].to_list()[1] == round(11 * 30 / 33, 1)
