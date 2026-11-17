from nba_ladders.slate_totals import best_k_of_n
from nba_ladders.sources.odds_api import parse_totals


def test_parse_totals_reads_line_and_price():
    payload = {"timestamp": "2025-12-25T14:55:37Z", "data": [{
        "id": "e1", "commence_time": "2025-12-25T17:00:00Z", "home_team": "New York Knicks",
        "away_team": "Cleveland Cavaliers", "bookmakers": [{"key": "fanduel", "markets": [{"key": "totals", "outcomes": [
            {"name": "Over", "point": 240.5, "price": 1.91}, {"name": "Under", "point": 240.5, "price": 1.91}]}]}]}]}
    df = parse_totals(payload)
    assert df.height == 2
    assert df.filter(df["side"] == "Over")["line"].item() == 240.5


def test_all_over_probability_independent_and_correlated():
    assert abs(best_k_of_n(5, 0.5, 0.0) - 0.5 ** 5) < 1e-3
    assert best_k_of_n(9, 0.5, 0.05) > best_k_of_n(9, 0.5, 0.0)
