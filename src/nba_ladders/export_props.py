"""Export one US slate's player-prop prices (latest cached snapshot per game) to CSV.

    uv run python -m nba_ladders.export_props --date 2026-11-17

Writes data/processed/exports/nba_props_<date>_long.csv (every book x player x stat x rung) and
_summary.csv (one row per player x stat x rung: books quoting, median / best / worst price, median
implied probability). Prices are what the cached Odds API snapshots hold (alternate Over ladders,
10 books); take a fresh snapshot first for current prices. No network calls here.
"""

import argparse
import re
import unicodedata
from datetime import date, datetime
from zoneinfo import ZoneInfo

import polars as pl

from nba_ladders import config
from nba_ladders.sources.odds_api import load_cached

ET = ZoneInfo("America/New_York")
OUT_DIR = config.DATA_PROCESSED / "exports"


def _key(name: str) -> str:
    n = unicodedata.normalize("NFKD", name)
    n = "".join(c for c in n if not unicodedata.combining(c)).lower()
    return "".join(t for t in re.split(r"[^a-z]+", n) if t and t not in {"jr", "sr", "ii", "iii", "iv"})


def us_date(commence_time: str) -> str:
    return datetime.fromisoformat(commence_time).astimezone(ET).date().isoformat()


def slate(odds: pl.DataFrame, day: date, player_games: pl.DataFrame) -> pl.DataFrame:
    o = odds.with_columns(game_date_et=pl.col("commence_time").map_elements(us_date, return_dtype=pl.String))
    o = o.filter(pl.col("game_date_et") == day.isoformat())
    last = o.group_by("event_id").agg(pl.col("snapshot").max().alias("_last"))
    o = o.join(last, on="event_id").filter(pl.col("snapshot") == pl.col("_last")).drop("_last")
    teams = {_key(n): t for n, t in player_games.sort("game_date").group_by("player_name")
                 .agg(pl.col("team").last()).iter_rows()}
    o = o.with_columns(team=pl.col("player").map_elements(lambda n: teams.get(_key(n)), return_dtype=pl.String))
    return o.select("game_date_et", "commence_time", "event_id", "away_team", "home_team", "player", "team", "stat",
                    "market", "alternate", "side", "point", "threshold", "bookmaker", "price", "last_update",
                    "snapshot").sort("commence_time", "player", "stat", "threshold", "bookmaker")


def summary(long: pl.DataFrame) -> pl.DataFrame:
    return (long.filter(pl.col("side") == "Over")
            .group_by("game_date_et", "commence_time", "away_team", "home_team", "player", "team", "stat", "threshold")
            .agg(pl.len().alias("n_books"), pl.col("price").median().round(3).alias("median_price"),
                 pl.col("price").max().alias("best_price"), pl.col("bookmaker").sort_by("price").last().alias("best_book"),
                 pl.col("price").min().alias("worst_price"), (1 / pl.col("price")).median().round(4).alias("median_implied_p"))
            .sort("commence_time", "player", "stat", "threshold"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=date.fromisoformat, required=True, help="US (ET) game date")
    a = ap.parse_args()
    pg = pl.read_parquet(config.DATA_PROCESSED / "player_games.parquet")
    long = slate(load_cached("live"), a.date, pg)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lp, sp = OUT_DIR / f"nba_props_{a.date}_long.csv", OUT_DIR / f"nba_props_{a.date}_summary.csv"
    long.write_csv(lp)
    s = summary(long)
    s.write_csv(sp)
    print(f"{long.height:,} prices, {s.height:,} rungs, {long['player'].n_unique()} players, "
          f"{long['event_id'].n_unique()} games, {long['bookmaker'].n_unique()} books")
    print(lp)
    print(sp)


if __name__ == "__main__":
    main()
