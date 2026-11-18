from datetime import date, timedelta

import polars as pl
import pytest

from nba_ladders import board


def test_source():
    assert board.source("Out", "B2B rest (not on report): sat 4 of 6") == "b2b"
    assert board.source("Questionable", "Carry-forward: missed 1") == "carry"
    assert board.source("Questionable", "Injury/Illness - Ankle") == "report"


def test_likely_absences_skips_official_out_and_low_risk():
    status = {1: ("Out", 0.65, "B2B rest (not on report): sat 4 of 6"),  # predicted: on the board
              2: ("Out", 0.999, "Injury/Illness - Knee"),  # official: priced, off the board
              3: ("Questionable", 0.55, "Ankle"),
              4: ("Questionable", 0.10, "Ankle"),  # too unlikely
              5: ("Questionable", 0.55, "Ankle")}  # bench player
    rows = board.likely_absences(status, {i: "DAL" for i in range(1, 6)}, {1: 34, 2: 30, 3: 25, 4: 30, 5: 12},
                                 {"DAL"}, {i: f"P{i}" for i in range(1, 6)})
    assert [r["pid"] for r in rows] == [1, 3]
    assert rows[0]["source"] == "b2b"


def test_blend_ev():
    assert board.blend_ev(4.0, 0.40, 0.20, 0.5) == pytest.approx(4.0 * 0.30 - 1)


def _pg():
    """Team DAL, 6 games: player 1 (the star) sits games 4-6; player 2 gets 10 more minutes then."""
    rows, d0 = [], date(2026, 11, 1)
    for g in range(6):
        out = g >= 3
        for pid, mins in ((1, 34), (2, 30 if out else 20), (3, 25)):
            if pid == 1 and out:
                continue
            rows.append({"season_id": "22026", "player_id": pid, "player_name": f"P{pid}", "team_id": 9, "team": "DAL",
                         "game_id": f"g{g}", "game_date": d0 + timedelta(days=g), "minutes": mins,
                         "pts": mins // 2, "reb": 4, "ast": 2})
    # he plays again after, so the missed games fall inside his tenure
    rows.append({"season_id": "22026", "player_id": 1, "player_name": "P1", "team_id": 9, "team": "DAL",
                 "game_id": "g6", "game_date": d0 + timedelta(days=6), "minutes": 34, "pts": 17, "reb": 4, "ast": 2})
    for pid, mins in ((2, 20), (3, 25)):
        rows.append({"season_id": "22026", "player_id": pid, "player_name": f"P{pid}", "team_id": 9, "team": "DAL",
                     "game_id": "g6", "game_date": d0 + timedelta(days=6), "minutes": mins, "pts": mins // 2,
                     "reb": 4, "ast": 2})
    return pl.DataFrame(rows)


def test_beneficiaries():
    g = board.beneficiaries(_pg(), 1, "DAL", {1: "DAL", 2: "DAL", 3: "DAL"}, ["22026"])
    assert [x["player_id"] for x in g] == [2]  # player 3's minutes don't move
    assert g[0]["d_minutes"] == pytest.approx(10.0)
    assert g[0]["n_out"] == 3


def test_beneficiaries_drops_players_who_left():
    assert board.beneficiaries(_pg(), 1, "DAL", {1: "DAL", 2: "BOS", 3: "DAL"}, ["22026"]) == []


def _bet(bet, p, p_mkt, price=4.0):
    return {"kind": "single", "bet": bet, "book": "sportsbet", "price": price, "p": p, "p_mkt": p_mkt}


def test_bets_now_questionable_uses_conditional_and_base():
    ab = {"player": "Kyrie Irving", "team": "DAL", "p": 0.5}
    mate = {"name": "Risacher", "team": "DAL", "sits": []}
    cond = [{"player": "Kyrie Irving", "team": "DAL", "bets": [(mate, _bet("10+ pts", 0.40, 0.25))]}]
    base = {"spots": [{**mate, "bets": [_bet("10+ pts", 0.28, 0.25)]}], "leans": []}
    x = board.bets_now(ab, base, cond, out_p=0.70)[0]
    assert x["p_in"] == 0.28  # his chance with Kyrie playing comes from the base slate
    assert x["ev_now"] == pytest.approx(4.0 * (0.5 * 0.40 + 0.5 * 0.28) - 1)


def test_bets_now_predicted_out_uses_base_spots_and_market():
    ab = {"player": "Kyrie Irving", "team": "DAL", "p": 0.75}
    a = {"name": "Risacher", "team": "DAL", "sits": [{"text": "Kyrie Irving out (usually plays): +5 min"}],
         "bets": [_bet("10+ pts", 0.40, 0.25)]}
    x = board.bets_now(ab, {"spots": [a], "leans": []}, [], out_p=0.70)[0]
    assert x["p_in"] == 0.25
    assert x["ev_now"] == pytest.approx(4.0 * (0.75 * 0.40 + 0.25 * 0.25) - 1)


def test_render_md_tags():
    ab = {"player": "Kyrie Irving", "team": "DAL", "p": 0.65, "mpg": 34, "source": "b2b", "reason": "sat 4 of 6",
          "gains": [], "bets": [{"name": "Risacher", "bet": "10+ pts", "book": "sportsbet", "price": 4.0,
                                 "p_out": 0.40, "p_in": 0.25, "ev_out": 0.6, "ev_now": 0.39}]}
    md = "\n".join(board.render_md([ab], min_ev=0.05))
    assert "65% to sit" in md and "**bet now**" in md


def test_b2b_calibration_flattens_over_predicted_band():
    from nba_ladders.rest import calibrated

    assert calibrated(0.29) == pytest.approx(0.27)
    assert calibrated(0.41) == pytest.approx(0.27)  # 0.35-0.5 raw sat only 26% of the time
    assert calibrated(0.33) >= board.BOARD_P  # Kyrie 15 Nov (33% raw) makes the board


def test_tag_price_led_when_good_either_way():
    x = {"price": 5.9, "p_out": 0.20, "p_in": 0.18, "ev_out": 0.18, "ev_now": 0.11}
    assert board.tag(x, 0.04) == "price-led"
    y = {"price": 3.3, "p_out": 0.34, "p_in": 0.30, "ev_out": 0.12, "ev_now": 0.11}
    assert board.tag(y, 0.04) == "bet now"


def test_tag_respects_angle_h_gate():
    x = {"price": 3.3, "p_out": 0.34, "p_in": 0.30, "ev_out": 0.12, "ev_now": 0.11, "gate": True}
    assert board.tag(x, 0.04).startswith("passed")


def test_build_board_puts_backup_big_first():
    pg = _pg()
    base = {"status": {3: ("Questionable", 0.55, "Ankle"), 1: ("Questionable", 0.55, "Knee")},
            "team_now": {1: "DAL", 2: "DAL", 3: "DAL"}, "mpg": {1: 34, 2: 22, 3: 40}, "teams": {"DAL"},
            "pid_name": {1: "P1", 2: "P2", 3: "P3"}, "spots": [], "leans": []}
    rows = board.build_board(base, [], pg, "22026", 0.70, grp={1: "B", 2: "B", 3: "G"})
    assert rows[0]["player"] == "P1" and rows[0]["backup_big"]  # P3 has the bigger expected loss but no backup big


def test_tag_needs_a_real_lift():
    x = {"price": 5.2, "p_out": 0.21, "p_in": 0.199, "ev_out": 0.09, "ev_now": 0.045}
    assert board.tag(x, 0.05) == "absence barely moves it"


def test_freed_estimate_uses_measured_effects():
    from nba_ladders.spots import freed_estimate

    id_name = {("mpg", 1): 30.0, ("grp", 1): "G", ("mpg", 2): 18.0, ("grp", 2): "B"}
    # no games for either: guard teammate's share is 25% of 30 = 7.5, capped at 6
    assert freed_estimate({1, 2}, "G", id_name, {}) == 6.0
    # Jerome measured flat over 6 games, Stewart measured -3 over 3: no guess, a small cut
    got = freed_estimate({1, 2}, "G", id_name, {1: (-0.5, 6.0), 2: (-3.0, 3.0)})
    assert got == pytest.approx(-0.5 * 6 / 9 - 3.0 * 3 / 6)


def test_absence_effect_against_each_seasons_baseline():
    from nba_ladders.spots import absence_effect

    g = pl.DataFrame({"absent": [[7], [], [], [7]], "min_reg": [26.0, 30.0, 30.0, 26.0]})
    last = pl.DataFrame({"absent": [[7], []], "min_reg": [20.0, 20.0]})  # rookie year: lower, but no effect
    d, n = absence_effect(g, last, 7)
    assert n == 2.5 and d == pytest.approx((-4.0 * 2 + 0.0 * 0.5) / 2.5)


def test_role_read_flags_steady_gainer_and_confound():
    """Star 1 sits games 3-5. Player 2 gains 10 min every time; player 4 only gains when 3 is also out."""
    rows, d0 = [], date(2026, 11, 1)
    for g in range(6):
        star_out, mate3_out = g >= 3, g == 5
        mins = {1: 34, 2: 30 if star_out else 20, 3: 25, 4: 36 if mate3_out else 20}
        for pid, m in mins.items():
            if (pid == 1 and star_out) or (pid == 3 and mate3_out):
                continue
            rows.append({"season_id": "22026", "player_id": pid, "player_name": f"P{pid}", "team": "DAL",
                         "game_id": f"g{g}", "game_date": d0 + timedelta(days=g), "minutes": m})
    pg = pl.DataFrame(rows)
    r2 = board.role_read(pg, 1, 2, "DAL", "22026", mpg={1: 34, 2: 22, 3: 25, 4: 22})
    assert r2["mins"] == [30, 30, 30] and r2["steady"] and r2["base"] == 20
    r4 = board.role_read(pg, 1, 4, "DAL", "22026", mpg={1: 34, 2: 22, 3: 25, 4: 22})
    assert not r4["steady"]
    assert "P3" in r4["confound"]


def test_role_read_ignores_confound_who_is_out_tonight():
    rows, d0 = [], date(2026, 11, 1)
    for g in range(4):
        star_out = g >= 2
        for pid, m in {1: 34, 2: 25 if star_out else 20, 3: 25}.items():
            if (pid == 1 and star_out) or (pid == 3 and star_out):
                continue
            rows.append({"season_id": "22026", "player_id": pid, "player_name": f"P{pid}", "team": "DAL",
                         "game_id": f"g{g}", "game_date": d0 + timedelta(days=g), "minutes": m})
    pg = pl.DataFrame(rows)
    r = board.role_read(pg, 1, 2, "DAL", "22026", mpg={1: 34, 2: 22, 3: 25}, tonight_out=frozenset({3}))
    assert r["confound"] == "" and not r["steady"]  # +5 every game: under the +6 average


def test_gain_line_marks_questionable_role_read_as_if_only():
    g = {"player_name": "Poeltl", "d_minutes": 10.2, "d_pts": 7.0, "d_reb": 2.4, "d_ast": 1.0, "n_out": 4,
         "mins": [31, 31, 32, 25], "base": 20, "steady": True, "confound": "", "if_only": True}
    assert "IF only" in board._gain_line(g)
    g["if_only"] = False
    assert "IF only" not in board._gain_line(g) and "role read" in board._gain_line(g)
