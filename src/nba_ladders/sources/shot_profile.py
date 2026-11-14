"""Shot profiles as at a date: what each defence allows by shot type, and each player's shot mix.

stats.nba.com aggregates over a date range, so each snapshot is season start .. `date_to` (inclusive).
Cached at data/raw/nba_stats/shotprofile/<query>/<season>_<date_to>.json; a snapshot whose date_to is
in the past never changes, so it is never re-fetched.

Queries:
    opp_zones   LeagueDashTeamShotLocations, Opponent, By Zone  (FGA/FGM allowed per zone)
    opp_cs      LeagueDashOppPtShot, Catch and Shoot             (3PA/3PM allowed)
    opp_all     LeagueDashOppPtShot, Overall
    pl_zones    LeagueDashPlayerShotLocations, Base, By Zone     (his FGA per zone)
    pl_cs       LeagueDashPlayerPtShot, Catch and Shoot          (his 3PA/3PM)
    pl_pull     LeagueDashPlayerPtShot, Pullups

    uv run python -m nba_ladders.sources.shot_profile --seasons 2024-25 2025-26 2026-27   # weekly backfill
"""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from nba_ladders.sources.nba_stats import RAW_ROOT, _throttle

RAW_DIR = RAW_ROOT / "shotprofile"
QUERIES = ("opp_zones", "opp_cs", "opp_all", "pl_zones", "pl_cs", "pl_pull")
ZONES = {"Restricted Area": "ra", "In The Paint (Non-RA)": "paint", "Mid-Range": "mid",
         "Left Corner 3": "c3", "Right Corner 3": "c3", "Above the Break 3": "atb3"}
SEASON_START = {"2024-25": date(2024, 10, 22), "2025-26": date(2025, 10, 21), "2026-27": date(2026, 10, 20)}
SEASON_END = {"2024-25": date(2025, 4, 13), "2025-26": date(2026, 4, 12), "2026-27": date(2027, 4, 11)}


def _fetch(query: str, season: str, date_to: date) -> dict:
    from nba_api.stats.endpoints import (
        leaguedashoppptshot,
        leaguedashplayerptshot,
        leaguedashplayershotlocations,
        leaguedashteamshotlocations,
    )

    _throttle()
    dt = date_to.strftime("%m/%d/%Y")
    if query == "opp_zones":
        ep = leaguedashteamshotlocations.LeagueDashTeamShotLocations(
            season=season, distance_range="By Zone", measure_type_simple="Opponent", per_mode_detailed="Totals",
            date_to_nullable=dt, timeout=60)
    elif query in ("opp_cs", "opp_all"):
        ep = leaguedashoppptshot.LeagueDashOppPtShot(
            season=season, general_range_nullable="Catch and Shoot" if query == "opp_cs" else "Overall",
            per_mode_simple="Totals", date_to_nullable=dt, timeout=60)
    elif query == "pl_zones":
        ep = leaguedashplayershotlocations.LeagueDashPlayerShotLocations(
            season=season, distance_range="By Zone", measure_type_simple="Base", per_mode_detailed="Totals",
            date_to_nullable=dt, timeout=60)
    else:
        ep = leaguedashplayerptshot.LeagueDashPlayerPtShot(
            season=season, general_range_nullable="Catch and Shoot" if query == "pl_cs" else "Pullups",
            per_mode_simple="Totals", date_to_nullable=dt, timeout=60)
    return ep.get_dict()


def path(query: str, season: str, date_to: date, raw_dir: Path = RAW_DIR) -> Path:
    return raw_dir / query / f"{season}_{date_to.isoformat()}.json"


def get(query: str, season: str, date_to: date, raw_dir: Path = RAW_DIR, fetch=_fetch, allow_fetch: bool = True) -> dict | None:
    p = path(query, season, date_to, raw_dir)
    if p.exists():
        return json.loads(p.read_text())
    if not allow_fetch:
        return None
    payload = fetch(query, season, date_to)
    if date_to < date.today():  # a snapshot through yesterday or earlier is final
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload))
    return payload


# ---------------------------------------------------------------- parsing
def _zones(payload: dict, key: str) -> pl.DataFrame:
    """Two-row-header shot-location response -> long frame (key, zone, fga, fgm); corners merged."""
    rs = payload["resultSets"]
    rs = rs[0] if isinstance(rs, list) else rs
    cat = next(h for h in rs["headers"] if h["name"] == "SHOT_CATEGORY")
    cols = next(h["columnNames"] for h in rs["headers"] if h["name"] == "columns")
    skip, zones = cat["columnsToSkip"], cat["columnNames"]
    rows = []
    for r in rs["rowSet"]:
        k = r[cols.index(key)]
        for i, z in enumerate(zones):
            if z in ZONES:
                rows.append({key.lower(): k, "zone": ZONES[z], "fgm": r[skip + 3 * i] or 0, "fga": r[skip + 3 * i + 1] or 0})
    if not rows:
        return pl.DataFrame(schema={key.lower(): pl.Int64, "zone": pl.String, "fgm": pl.Float64, "fga": pl.Float64})
    return pl.DataFrame(rows).group_by(key.lower(), "zone").agg(pl.col("fgm").sum().cast(pl.Float64), pl.col("fga").sum().cast(pl.Float64))


def _flat(payload: dict) -> pl.DataFrame:
    rs = payload["resultSets"]
    rs = rs[0] if isinstance(rs, list) else rs
    return pl.DataFrame(rs["rowSet"], schema=rs["headers"], orient="row", infer_schema_length=None)


def parse(query: str, payload: dict) -> pl.DataFrame:
    if query == "opp_zones":
        return _zones(payload, "TEAM_ID")
    if query == "pl_zones":
        return _zones(payload, "PLAYER_ID")
    d = _flat(payload)
    idc = "TEAM_ID" if query.startswith("opp") else "PLAYER_ID"
    return d.select(pl.col(idc).alias(idc.lower()), pl.col("GP").alias("gp"),
                    pl.col("FG3A").cast(pl.Float64).alias("fg3a"), pl.col("FG3M").cast(pl.Float64).alias("fg3m"))


def snapshot_dates(season: str, until: date | None = None) -> list[date]:
    """Every Monday (night before a Tuesday) from two weeks in, through the season end or `until`."""
    end = min(SEASON_END[season], until or date.today() - timedelta(days=1))
    d = SEASON_START[season] + timedelta(days=13)
    d += timedelta(days=(0 - d.weekday()) % 7)
    out = []
    while d <= end:
        out.append(d)
        d += timedelta(days=7)
    return out


def snapshot_for(day: date) -> tuple[str, date] | None:
    """The latest cached-or-fetchable weekly snapshot strictly before `day`: (season, date_to)."""
    for season in sorted(SEASON_START, reverse=True):
        if SEASON_START[season] <= day <= SEASON_END[season] + timedelta(days=1):
            ds = [d for d in snapshot_dates(season, day - timedelta(days=1)) if d < day]
            return (season, ds[-1]) if ds else None
    return None


def backfill(seasons: list[str]) -> int:
    n = 0
    for s in seasons:
        for d in snapshot_dates(s):
            for q in QUERIES:
                if not path(q, s, d).exists():
                    get(q, s, d)
                    n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="+", default=["2026-27"])
    a = ap.parse_args()
    print(f"fetched {backfill(a.seasons)} snapshots")


if __name__ == "__main__":
    main()
