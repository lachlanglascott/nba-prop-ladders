from datetime import date

import numpy as np

from nba_ladders.game_totals import median_totals, poisson_fit
from nba_ladders.sources.odds_api import parse_totals


def _snap(ts: str, lines: dict[str, float], tip: str = "2025-01-11T00:30:00Z") -> dict:
    return {"timestamp": ts, "data": [{
        "id": "ev1", "commence_time": tip, "home_team": "Boston Celtics", "away_team": "Miami Heat",
        "bookmakers": [{"key": bk, "markets": [{"key": "totals", "outcomes": [
            {"name": "Over", "point": ln, "price": 1.91}, {"name": "Under", "point": ln, "price": 1.91}]}]}
            for bk, ln in lines.items()]}]}


def test_median_totals_latest_pretip_snapshot_and_et_date():
    import polars as pl

    rows = pl.concat([parse_totals(_snap("2025-01-10T15:00:00Z", {"a": 210.5, "b": 211.5})),
                      parse_totals(_snap("2025-01-10T22:00:00Z", {"a": 214.5, "b": 215.5, "c": 230.0})),
                      parse_totals(_snap("2025-01-11T01:00:00Z", {"a": 250.0}))])  # in-play: ignored
    m = median_totals(rows)
    assert m.height == 1
    r = m.row(0, named=True)
    assert r["market_total"] == 215.5 and r["n_books"] == 3
    assert r["game_date"] == date(2025, 1, 10)  # 00:30Z tip = 7:30pm ET the day before


def test_poisson_fit_recovers_slope():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.05, 20000)
    off = np.log(np.full(20000, 10.0))
    y = rng.poisson(np.exp(off + 0.02 + 0.8 * x))
    b = poisson_fit(np.c_[np.ones_like(x), x], y.astype(float), off)
    assert abs(b[1] - 0.8) < 0.1 and abs(b[0] - 0.02) < 0.01
