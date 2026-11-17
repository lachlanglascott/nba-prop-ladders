"""Cached, throttled BoxScoreSummaryV3 from stats.nba.com: officials, tip time, NBA Cup label.

One raw JSON per game at data/raw/nba_stats/boxscoresummaryv3/<game_id>.json, fetched once and
never overwritten. Pull seasons (resumable):

    uv run python -m nba_ladders.sources.game_summary --season-ids 22024 22025 22026
"""

import argparse
import json
import time

import polars as pl

from nba_ladders import config
from nba_ladders.sources import nba_stats  # noqa: F401  (truststore injection)
from nba_ladders.sources.nba_stats import RAW_ROOT, _throttle

SUMMARY_DIR = RAW_ROOT / "boxscoresummaryv3"
BACKOFF_SECONDS = (5, 20, 60)


def fetch(game_id: str) -> dict | None:
    path = SUMMARY_DIR / f"{game_id}.json"
    if path.exists():
        return json.loads(path.read_text())
    from nba_api.stats.endpoints import boxscoresummaryv3

    for wait in (0, *BACKOFF_SECONDS):
        if wait:
            time.sleep(wait)
        _throttle()
        try:
            d = boxscoresummaryv3.BoxScoreSummaryV3(game_id=game_id, timeout=60).get_dict()
            break
        except Exception as err:  # noqa: BLE001  (network / rate limit; retry then skip)
            print(f"  {game_id}: {type(err).__name__}", flush=True)
    else:
        return None
    bs = d.get("boxScoreSummary", {})
    if bs.get("gameStatus") != 3:  # not final: don't cache
        return None
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(d))
    tmp.rename(path)
    return d


def parse(d: dict) -> dict:
    bs = d["boxScoreSummary"]
    refs = sorted(o["name"] for o in bs.get("officials") or [])
    return {
        "game_id": bs["gameId"], "game_et": bs.get("gameEt"), "game_label": bs.get("gameLabel") or "",
        "game_sublabel": bs.get("gameSubLabel") or "", "game_subtype": bs.get("gameSubtype") or "",
        "is_neutral": bool(bs.get("isNeutral")), "officials": refs,
    }


def load() -> pl.DataFrame:
    rows = [parse(json.loads(p.read_text())) for p in sorted(SUMMARY_DIR.glob("*.json"))]
    return pl.DataFrame(rows, schema={"game_id": pl.String, "game_et": pl.String, "game_label": pl.String,
                                      "game_sublabel": pl.String, "game_subtype": pl.String,
                                      "is_neutral": pl.Boolean, "officials": pl.List(pl.String)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season-ids", nargs="+", default=["22024", "22025", "22026"])
    a = ap.parse_args()
    pg = pl.read_parquet(config.DATA_PROCESSED / "player_games.parquet")
    ids = pg.filter(pl.col("season_id").is_in(a.season_ids))["game_id"].unique().sort().to_list()
    todo = [g for g in ids if not (SUMMARY_DIR / f"{g}.json").exists()]
    print(f"{len(ids)} games, {len(todo)} to fetch", flush=True)
    for i, g in enumerate(todo, 1):
        fetch(g)
        if i % 100 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
    print(f"done: {len(list(SUMMARY_DIR.glob('*.json')))} cached")


if __name__ == "__main__":
    main()
