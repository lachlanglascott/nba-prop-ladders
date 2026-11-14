"""Shots each defence allows by zone (stats.nba.com LeagueDashTeamShotLocations, measure Opponent, By Zone).

Zones: Restricted Area, In The Paint (Non-RA), Mid-Range, Left Corner 3, Right Corner 3, Above the Break 3.
Raw responses go to data/raw/nba_stats/oppzones/<season>_<tag>_<date>.json (tag = 'all' or 'l<N>' for last N
games; one per day, never overwritten).

    uv run python -m nba_ladders.sources.opp_zones [--season 2026-27] [--last 5] [--team SAC]
"""

import argparse
import json
from datetime import date
from pathlib import Path

import polars as pl

from nba_ladders.sources.nba_stats import RAW_ROOT, _throttle

RAW_DIR = RAW_ROOT / "oppzones"
ZONES = {"Restricted Area": "ra", "In The Paint (Non-RA)": "paint", "Mid-Range": "mid",
         "Left Corner 3": "lc3", "Right Corner 3": "rc3", "Above the Break 3": "atb3"}


def _fetch(season: str, last_n: int, date_to: str = "") -> dict:
    from nba_api.stats.endpoints import leaguedashteamshotlocations

    _throttle()
    return leaguedashteamshotlocations.LeagueDashTeamShotLocations(
        season=season, distance_range="By Zone", measure_type_simple="Opponent", per_mode_detailed="Totals",
        last_n_games=str(last_n), date_to_nullable=date_to, timeout=30).get_dict()


def get(season: str, last_n: int = 0, as_of: date | None = None, raw_dir: Path = RAW_DIR, fetch=_fetch) -> dict:
    as_of = as_of or date.today()
    tag = f"l{last_n}" if last_n else "all"
    path = raw_dir / f"{season}_{tag}_{as_of.isoformat()}.json"
    if path.exists():
        return json.loads(path.read_text())
    payload = fetch(season, last_n)
    raw_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return payload


def parse(payload: dict) -> pl.DataFrame:
    """Long frame: team, zone, fga, fgm allowed. The response has a two-row header (zone, then stat)."""
    rs = payload["resultSets"]
    rs = rs[0] if isinstance(rs, list) else rs
    zones = next(h["columnNames"] for h in rs["headers"] if h["name"] == "SHOT_CATEGORY")
    span = next(h for h in rs["headers"] if h["name"] == "SHOT_CATEGORY")["columnsToSkip"]
    stats = next(h["columnNames"] for h in rs["headers"] if h["name"] == "columns")
    rows = []
    for r in rs["rowSet"]:
        team = r[stats.index("TEAM_NAME")]
        for i, z in enumerate(zones):
            if z not in ZONES:
                continue
            fgm, fga = r[span + 3 * i], r[span + 3 * i + 1]
            rows.append({"team_name": team, "zone": ZONES[z], "fgm": fgm or 0, "fga": fga or 0})
    return pl.DataFrame(rows)


def table(season: str, last_n: int = 0, as_of: date | None = None) -> pl.DataFrame:
    """Per defence and zone: FGA and FG% allowed relative to the league (1.00 = average), with ranks
    (rank 1 = fewest attempts allowed)."""
    from nba_ladders.market import TEAM_ABBR

    d = parse(get(season, last_n, as_of))
    d = d.with_columns(pl.col("team_name").replace_strict(TEAM_ABBR, default=None).alias("team"))
    lg = d.group_by("zone").agg((pl.col("fga").sum() / pl.len()).alias("lg_fga"), (pl.col("fgm").sum() / pl.col("fga").sum()).alias("lg_pct"))
    return d.join(lg, on="zone").with_columns(
        (pl.col("fga") / pl.col("lg_fga")).alias("fga_rel"), (pl.col("fgm") / pl.col("fga").clip(1) / pl.col("lg_pct")).alias("pct_rel"),
        pl.col("fga").rank("min").over("zone").cast(pl.Int32).alias("fga_rank"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--last", type=int, default=0)
    ap.add_argument("--team")
    a = ap.parse_args()
    t = table(a.season, a.last)
    wide = t.pivot(on="zone", index="team", values="fga_rel").sort("team")
    with pl.Config(tbl_rows=32, tbl_hide_column_data_types=True, float_precision=2):
        print(wide)
        if a.team:
            print(t.filter(pl.col("team") == a.team).select("zone", "fga", "fga_rel", "fga_rank", "pct_rel"))


if __name__ == "__main__":
    main()
