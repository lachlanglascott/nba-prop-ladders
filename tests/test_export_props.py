import polars as pl

from nba_ladders.export_props import slate, summary, us_date


def test_us_date_and_slate_summary():
    assert us_date("2026-11-18T04:10:00Z") == "2026-11-17"
    odds = pl.DataFrame({
        "snapshot": ["s1", "s2", "s2"], "event_id": ["e"] * 3, "commence_time": ["2026-11-18T04:10:00Z"] * 3,
        "home_team": ["LAL"] * 3, "away_team": ["CHA"] * 3, "bookmaker": ["a", "a", "b"], "market": ["m"] * 3,
        "stat": ["reb"] * 3, "alternate": [True] * 3, "player": ["Derrick Jones"] * 3, "side": ["Over"] * 3,
        "point": [9.5] * 3, "threshold": [10] * 3, "price": [2.5, 2.0, 2.2], "last_update": ["t"] * 3})
    pg = pl.DataFrame({"player_name": ["Derrick Jones Jr."], "team": ["LAC"], "game_date": ["2026-11-15"]})
    from datetime import date
    long = slate(odds, date(2026, 11, 17), pg)
    assert long.height == 2 and set(long["team"]) == {"LAC"}  # latest snapshot only; suffix-insensitive team
    s = summary(long)
    assert s["best_price"].item() == 2.2 and s["n_books"].item() == 2
