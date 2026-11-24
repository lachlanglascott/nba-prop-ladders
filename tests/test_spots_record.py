from datetime import UTC, date, datetime

import polars as pl

from nba_ladders import spots


def _row(**kw):
    base = {"day": "2026-11-20", "player": "A Player", "team": "AAA", "kind": "single", "bet": "10+ pts", "book": "sportsbet",
            "price": 3.0, "p": 0.3, "p_model": 0.4, "p_mkt": 0.3, "ev": 0.0, "grade": "B", "card": True, "if_sits": None}
    return base | kw


def test_pregame_rows_keeps_first_showing_and_drops_after_tip(tmp_path, monkeypatch):
    day = date(2026, 11, 20)
    tip = datetime(2026, 11, 21, 0, 10, tzinfo=UTC)
    runs = tmp_path / "runs" / str(day)
    runs.mkdir(parents=True)
    early = datetime(2026, 11, 20, 15, 0, tzinfo=UTC)
    late = datetime(2026, 11, 20, 23, 0, tzinfo=UTC)
    after = datetime(2026, 11, 21, 1, 0, tzinfo=UTC)
    pl.DataFrame([_row(price=3.4)]).with_columns(pl.lit(early).alias("saved_at")).write_parquet(runs / "a.parquet")
    pl.DataFrame([_row(price=2.9), _row(player="B Player")]).with_columns(pl.lit(late).alias("saved_at")).write_parquet(runs / "b.parquet")
    pl.DataFrame([_row(player="C Player")]).with_columns(pl.lit(after).alias("saved_at")).write_parquet(runs / "c.parquet")
    monkeypatch.setattr(spots, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(spots, "tip_times", lambda d: {"AAA": tip})
    df = spots.pregame_rows(day)
    assert sorted(df["player"].to_list()) == ["A Player", "B Player"]  # C was only shown after tip
    assert df.filter(pl.col("player") == "A Player")["price"].item() == 3.4  # first showing, not the later run
