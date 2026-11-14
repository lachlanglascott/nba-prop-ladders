from datetime import date

import pytest

from nba_ladders import shot_profile as sp
from nba_ladders.sources import shot_profile as src

ZONE_NAMES = ["Restricted Area", "In The Paint (Non-RA)", "Mid-Range", "Left Corner 3", "Right Corner 3",
              "Above the Break 3", "Backcourt", "Corner 3"]


def _zone_payload(rows):
    cols = ["TEAM_ID", "TEAM_NAME"] + [c for _ in ZONE_NAMES for c in ("FGM", "FGA", "FG_PCT")]
    return {"resultSets": {"headers": [{"name": "SHOT_CATEGORY", "columnsToSkip": 2, "columnSpan": 3, "columnNames": ZONE_NAMES},
                                       {"name": "columns", "columnNames": cols}],
                           "rowSet": rows}}


def test_parse_zones_merges_corners_and_skips_extra_zones():
    vals = []
    for fgm, fga in ((10, 20), (5, 15), (4, 10), (2, 6), (3, 8), (9, 30), (0, 1), (5, 14)):
        vals += [fgm, fga, fgm / fga]
    d = src.parse("opp_zones", _zone_payload([[1, "A"] + vals])).sort("zone")
    got = dict(zip(d["zone"], d["fga"]))
    assert got == {"atb3": 30, "c3": 14, "mid": 10, "paint": 15, "ra": 20}  # 'Corner 3' total not double-counted


def test_snapshot_dates_are_mondays_inside_season():
    ds = src.snapshot_dates("2025-26", until=date(2025, 12, 1))
    assert ds[0] >= date(2025, 11, 3) and all(d.weekday() == 0 for d in ds) and ds[-1] <= date(2025, 12, 1)


def test_snapshot_for_is_strictly_before_the_day():
    s, d = src.snapshot_for(date(2025, 11, 25))
    assert s == "2025-26" and d < date(2025, 11, 25) and d.weekday() == 0


def test_factors_corner_shooter_vs_corner_denial():
    d = {"v_c3": 0.8, "v_atb3": 1.1, "v_cs": 1.0, "v_oth": 1.0, **{f"s_{z}": 1.0 for z in sp.ZONES}}
    corner = {"c3": 0.6, "cs": 0.9, **{f"p_{z}": 0.2 for z in sp.ZONES}}
    pullup = {"c3": 0.05, "cs": 0.2, **{f"p_{z}": 0.2 for z in sp.ZONES}}
    assert sp.factors(corner, d)["f3_zone"] == pytest.approx(0.6 * 0.8 + 0.4 * 1.1)
    assert sp.factors(pullup, d)["f3_zone"] > 1.0 > sp.factors(corner, d)["f3_zone"]
    assert sp.factors(corner, d)["fpts"] == pytest.approx(1.0)


def test_factors_unknown_is_neutral():
    assert sp.factors(None, {"v_c3": 2})["f3"] == 1.0


def test_add_shot_line_only_where_relevant():
    from nba_ladders.spots import add_shot_line
    from nba_ladders.spots_html import _shot_chips

    a = {"shot": {"f3": 1.12, "fpts": 1.01, "note3": "shot profile 1.12x on 3PA", "note_pts": "shot profile 1.01x on points"},
         "opp_line": "SAC vs wings"}
    bets = [{"kind": "single", "bet": "3+ 3pm"}, {"kind": "single", "bet": "15+ pts"}]
    add_shot_line(a, bets)
    a["bets"] = bets
    assert bets[0]["shot"] == "shot profile 1.12x on 3PA" and "shot" not in bets[1]  # pts factor too small to show
    assert "1.12x on 3PA" in a["opp_line"] and "points" not in a["opp_line"]
    assert "3PA +12%" in _shot_chips(a) and "pts" not in _shot_chips(a)
