from datetime import date

import polars as pl

from nba_ladders.sources.injury_report import player_key
from nba_ladders.status_calibration import calibrate, outcomes


def test_outcomes_match_listed_players_to_box_scores():
    d = date(2026, 3, 15)
    report = pl.DataFrame({
        "game_date": [d, d, d, d],
        "team_name": ["BostonCeltics"] * 4,
        "player": ["Queta,Neemias", "Garza,Luka", "White,Derrick", None],
        "player_key": ["neemiasqueta", "garzaluka", "derrickwhite", None],
        "status": ["Questionable", "Questionable", "Out", "Not submitted"],
        "reason": ["Injury/Illness-Ankle", "Injury/Illness-Knee", "Rest", None],
    })
    box = pl.DataFrame({"team": ["BOS", "BOS"], "player_name": ["Neemias Queta", "Jaylen Brown"],
                        "minutes": [24, 35]})
    o = outcomes(report, box, d)
    assert o.height == 3  # the not-submitted row is dropped
    played = dict(zip(o["player"], o["played"], strict=True))
    assert played == {"Queta,Neemias": True, "Garza,Luka": False, "White,Derrick": False}
    cal = calibrate(o).filter(pl.col("status") == "Questionable").row(0, named=True)
    assert cal["listed"] == 2 and cal["p_sits"] == 0.5


def test_outcomes_match_suffix_glued_names():
    """17 Nov fix: the PDF glues suffixes onto surnames; pre-fix these counted as 'sat'."""
    d = date(2026, 11, 10)
    names = ["MurphyIII,Trey", "JacksonJr.,Jaren"]
    report = pl.DataFrame({
        "game_date": [d, d], "team_name": ["NewOrleansPelicans", "MemphisGrizzlies"], "player": names,
        "player_key": [player_key(n) for n in names], "status": ["Probable", "Questionable"],
        "reason": ["Injury/Illness-Knee", "Injury/Illness-Toe"],
    })
    box = pl.DataFrame({"team": ["NOP", "MEM"], "player_name": ["Trey Murphy III", "Jaren Jackson Jr."],
                        "minutes": [33, 30]})
    assert outcomes(report, box, d)["played"].to_list() == [True, True]


def test_p_out_stays_inside_the_thresholds_that_use_it():
    """Recalibrated 24 Nov (docs/audits/status_recalibration.md): Questionable must stay a
    conditional ('if he sits') teammate, on the board, and not flip to out or unsafe."""
    from nba_ladders.board import BOARD_P
    from nba_ladders.sheet import P_OUT
    from nba_ladders.spots import OUT_P, SAFE_P

    q = P_OUT["Questionable"]
    assert 0.15 <= q < OUT_P and q >= BOARD_P and q < SAFE_P
    assert P_OUT["Out"] >= OUT_P and P_OUT["Doubtful"] >= OUT_P
    assert P_OUT["Probable"] < 0.15  # never conditional / board (unchanged from 0.12)
    assert list(P_OUT.values()) == sorted(P_OUT.values(), reverse=True)
