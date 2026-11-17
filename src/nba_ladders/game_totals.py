"""Does the market's game total add to player projections beyond box-score pace x defence?

Data: pre-tip game totals (The Odds API historical snapshots, data/raw/odds_api/historical_totals/, 22:00Z on
the game date plus 15:00Z on matinee days). Per game: median Over line across books from the latest snapshot
taken before tip-off.

Player test (pts / reb / ast, player-games with 10+ min, as in opp_position): expected = his own per-minute rate
over his previous 40 games x actual minutes (isolates rate). Poisson regression with offset log(expected):

    log mu = log e + b0 + b1 log f_grp  [+ b2 log x_total]

f_grp = the as-at opponent x position factor spots uses (pace inside). Two total regressors:
    rel_lg  = market total / league-average actual total, season to date
    rel_box = market total / box-score expected total (both teams' to-date average game totals, averaged,
              shrunk to league) -- the part of the total that box scores don't already imply

Leave-one-season-out: fit on the other seasons, score Poisson deviance on the held-out one. Game-level check:
actual total on box-expected vs market total, out of sample.

    uv run python -m nba_ladders.game_totals
"""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from nba_ladders import config

TOTALS_DIR = config.DATA_RAW / "odds_api" / "historical_totals"
ET = ZoneInfo("America/New_York")
K_BOX = 10.0  # pseudo-games of league average in a team's to-date game total
STATS = ("pts", "reb", "ast")


# ---- market totals --------------------------------------------------------------------------------------------
def median_totals(rows: pl.DataFrame) -> pl.DataFrame:
    """Parsed totals rows (parse_totals, any number of snapshots) -> one row per event: latest pre-tip snapshot,
    median Over line across books, US (ET) game date."""
    if rows.is_empty():
        return pl.DataFrame(schema={"event_id": pl.String, "game_date": pl.Date, "home_team": pl.String,
                                    "away_team": pl.String, "market_total": pl.Float64, "n_books": pl.UInt32})
    r = rows.filter(pl.col("side") == "Over").with_columns(
        pl.col("snapshot").str.to_datetime(time_zone="UTC", strict=False).alias("_snap"),
        pl.col("commence_time").str.to_datetime(time_zone="UTC", strict=False).alias("_tip"))
    r = r.filter(pl.col("_snap") < pl.col("_tip"))
    r = r.filter(pl.col("_snap") == pl.col("_snap").max().over("event_id"))
    return (r.group_by("event_id", "home_team", "away_team", "_tip")
            .agg(pl.col("line").median().alias("market_total"), pl.col("bookmaker").n_unique().alias("n_books"))
            .with_columns(pl.col("_tip").dt.convert_time_zone("America/New_York").dt.date().alias("game_date"))
            .drop("_tip"))


def load_market(directory: Path = TOTALS_DIR) -> pl.DataFrame:
    from nba_ladders.market import TEAM_ABBR
    from nba_ladders.sources.odds_api import parse_totals

    frames = [parse_totals(json.loads(f.read_text())) for f in sorted(directory.glob("*.json"))]
    frames = [f for f in frames if f.height]
    m = median_totals(pl.concat(frames) if frames else pl.DataFrame())
    return m.with_columns(pl.col("home_team").replace_strict(TEAM_ABBR, default=None).alias("home"),
                          pl.col("away_team").replace_strict(TEAM_ABBR, default=None).alias("away"))


def cached_spreads(directory: Path = config.DATA_RAW / "odds_api" / "spreads") -> pl.DataFrame:
    """Live spreads snapshots already cached (2026-27 only): per team-game, the latest pre-tip spread."""
    from nba_ladders.market import TEAM_ABBR
    from nba_ladders.sources.odds_api import parse_spreads

    rows = []
    for f in sorted(directory.glob("*.json")):
        snap = datetime.strptime(f.stem, "%Y%m%dT%H%M%SZ").replace(tzinfo=ZoneInfo("UTC"))
        s = parse_spreads(json.loads(f.read_text()))
        rows.append(s.with_columns(pl.lit(snap).alias("_snap")))
    if not rows:
        return pl.DataFrame(schema={"game_date": pl.Date, "team": pl.String, "spread": pl.Float64})
    s = pl.concat(rows).with_columns(pl.col("commence_time").str.to_datetime(time_zone="UTC").alias("_tip"))
    s = s.filter(pl.col("_snap") < pl.col("_tip"))
    s = s.filter(pl.col("_snap") == pl.col("_snap").max().over("event_id", "team_name"))
    return s.select(pl.col("_tip").dt.convert_time_zone("America/New_York").dt.date().alias("game_date"),
                    pl.col("team_name").replace_strict(TEAM_ABBR, default=None).alias("team"), "spread")


# ---- box-score side --------------------------------------------------------------------------------------------
def box_games(pg: pl.DataFrame) -> pl.DataFrame:
    """One row per team-game: team pts, game total, and as-at (strictly earlier dates) league / team / opponent
    average game totals and points, this season, shrunk to league."""
    t = pg.group_by("season_id", "game_id", "game_date", "team", "opponent", "is_home").agg(pl.col("pts").sum())
    g = t.group_by("game_id").agg(pl.col("pts").sum().alias("total"))
    t = t.join(g, on="game_id").sort("game_date")
    # league to date: mean game total over earlier dates this season (previous season's mean before any)
    day = t.group_by("season_id", "game_date").agg(pl.col("total").sum().alias("s"), pl.len().alias("n")).sort(
        "game_date").with_columns(
        (pl.col("s").cum_sum().over("season_id") - pl.col("s")).alias("cs"),
        (pl.col("n").cum_sum().over("season_id") - pl.col("n")).alias("cn"))
    full = t.group_by("season_id").agg(pl.col("total").mean().alias("season_mean")).with_columns(
        (pl.col("season_id").cast(pl.Int64) + 1).cast(pl.Utf8).alias("season_id")).rename({"season_mean": "prev_mean"})
    day = day.join(full, on="season_id", how="left").with_columns(
        pl.when(pl.col("cn") >= 20).then(pl.col("cs") / pl.col("cn")).otherwise(
            pl.coalesce(pl.col("prev_mean"), pl.col("cs") / pl.col("cn"))).alias("lg_total"))
    t = t.join(day.select("season_id", "game_date", "lg_total"), on=["season_id", "game_date"])
    # team to date: its games' totals and points scored / allowed, strictly earlier, shrunk to league
    t = t.sort("game_date").with_columns(
        (pl.col("total").cum_sum().over("season_id", "team") - pl.col("total")).alias("_ct"),
        (pl.int_range(pl.len()).over("season_id", "team")).alias("_n"),
        (pl.col("pts").cum_sum().over("season_id", "team") - pl.col("pts")).alias("_cp"))
    t = t.with_columns(
        ((pl.col("_ct") + K_BOX * pl.col("lg_total")) / (pl.col("_n") + K_BOX)).alias("team_total"),
        ((pl.col("_cp") + K_BOX * pl.col("lg_total") / 2) / (pl.col("_n") + K_BOX)).alias("team_ppg"))
    t = t.with_columns((pl.col("team_total") - pl.col("team_ppg")).alias("team_papg"))
    o = t.select("game_id", pl.col("team").alias("opponent"), pl.col("team_total").alias("opp_total"),
                 pl.col("team_ppg").alias("opp_ppg"), pl.col("team_papg").alias("opp_papg"))
    t = t.join(o, on=["game_id", "opponent"])
    return t.with_columns(
        ((pl.col("team_total") + pl.col("opp_total")) / 2).alias("box_total"),
        (pl.col("team_ppg") + pl.col("opp_papg") - pl.col("lg_total") / 2).alias("box_team_pts")).drop(
        "_ct", "_n", "_cp")


def team_game_table(pg: pl.DataFrame, market: pl.DataFrame) -> pl.DataFrame:
    """Box team-games joined to the market total (by US date + home/away abbreviations)."""
    b = box_games(pg)
    home = b.filter(pl.col("is_home") == 1) if b["is_home"].dtype != pl.Boolean else b.filter(pl.col("is_home"))
    key = home.select("game_id", "game_date", pl.col("team").alias("home"), pl.col("opponent").alias("away"))
    m = key.join(market.select("game_date", "home", "away", "market_total", "n_books"),
                 on=["game_date", "home", "away"], how="inner")
    return b.join(m.select("game_id", "market_total", "n_books"), on="game_id", how="inner").with_columns(
        (pl.col("market_total") / pl.col("lg_total")).alias("rel_lg"),
        (pl.col("market_total") / pl.col("box_total")).alias("rel_box"))


# ---- fitting ---------------------------------------------------------------------------------------------------
def poisson_fit(X: np.ndarray, y: np.ndarray, offset: np.ndarray, iters: int = 30) -> np.ndarray:
    """Poisson GLM with log link and offset, by IRLS."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = np.exp(offset + X @ b)
        w = mu
        z = X @ b + (y - mu) / mu
        b_new = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * z))
        if np.max(np.abs(b_new - b)) < 1e-10:
            return b_new
        b = b_new
    return b


def cluster_se(X: np.ndarray, y: np.ndarray, offset: np.ndarray, b: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Sandwich standard errors clustered by game (players in a game share its total)."""
    mu = np.exp(offset + X @ b)
    bread = np.linalg.inv(X.T @ (X * mu[:, None]))
    sc = X * (y - mu)[:, None]
    _, inv = np.unique(groups, return_inverse=True)
    g = np.zeros((inv.max() + 1, X.shape[1]))
    np.add.at(g, inv, sc)
    return np.sqrt(np.diag(bread @ (g.T @ g) @ bread))


def deviance(y: np.ndarray, mu: np.ndarray) -> float:
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return float(2 * np.sum(t - (y - mu)))


# ---- tests -----------------------------------------------------------------------------------------------------
def player_frame(tg: pl.DataFrame) -> pl.DataFrame:
    from nba_ladders.opp_position import as_at_factors, player_games

    pg = as_at_factors(player_games())
    return pg.join(tg.select("game_id", "team", "rel_lg", "rel_box", "market_total"), on=["game_id", "team"],
                   how="inner")


def player_test(df: pl.DataFrame) -> list[dict]:
    """Leave-one-season-out Poisson deviance for each stat: engine, + rel_lg, + rel_box."""
    from nba_ladders.opp_position import OPP_W

    out = []
    seasons = sorted(df["season_id"].unique().to_list())
    for s in STATS:
        d = df.filter(pl.col(f"e_{s}") > 0, pl.col(f"f_grp_{s}").is_not_null())
        w = np.array([OPP_W.get(g, OPP_W["W"])[s] for g in d["grp"]])
        y, e = d[s].to_numpy().astype(float), d[f"e_{s}"].to_numpy()
        lf = np.log(d[f"f_grp_{s}"].to_numpy())
        eng = np.log(e) + w * lf  # the engine's projection, as spots uses it
        lg, lb = np.log(d["rel_lg"].to_numpy()), np.log(d["rel_box"].to_numpy())
        sea, gid = d["season_id"].to_numpy(), d["game_id"].to_numpy()
        one = np.ones(len(y))
        specs = {"engine": np.c_[one], "+rel_lg": np.c_[one, lg], "+rel_box": np.c_[one, lb]}
        dev = {k: 0.0 for k in specs}
        for hold in seasons:
            tr, te = sea != hold, sea == hold
            for k, X in specs.items():
                b = poisson_fit(X[tr], y[tr], eng[tr])
                dev[k] += deviance(y[te], np.exp(eng[te] + X[te] @ b))
        full = {}
        for k in ("+rel_lg", "+rel_box"):
            X = specs[k]
            b = poisson_fit(X, y, eng)
            full[k] = (b[1], cluster_se(X, y, eng, b, gid)[1])
        # does the engine's opponent weight hold up with the total alongside? (free b1 on log f)
        Xf = np.c_[one, lf, lb]
        bf = poisson_fit(Xf, y, np.log(e))
        sef = cluster_se(Xf, y, np.log(e), bf, gid)
        by_season = []
        for ss in seasons:
            m = sea == ss
            b = poisson_fit(specs["+rel_box"][m], y[m], eng[m])
            by_season.append(f"{ss}:{b[1]:+.2f}")
        out.append({"stat": s, "n": len(y), "games": len(np.unique(gid)), "b_rel_box_by_season": " ".join(by_season),
                    "dev_engine": dev["engine"], "d_rel_lg": dev["+rel_lg"] - dev["engine"],
                    "d_rel_box": dev["+rel_box"] - dev["engine"],
                    "b_rel_lg": full["+rel_lg"][0], "se_rel_lg": full["+rel_lg"][1],
                    "b_rel_box": full["+rel_box"][0], "se_rel_box": full["+rel_box"][1],
                    "free_b_f": bf[1], "free_se_f": sef[1], "free_b_box": bf[2], "free_se_box": sef[2]})
    return out


def by_bucket(df: pl.DataFrame, stat: str = "pts", col: str = "rel_box") -> pl.DataFrame:
    """Actual / engine-expected by quintile of the total ratio."""
    from nba_ladders.opp_position import OPP_W

    wcol = pl.col("grp").replace_strict({g: v[stat] for g, v in OPP_W.items()}, default=OPP_W["W"][stat])
    d = df.with_columns((pl.col(f"e_{stat}") * pl.col(f"f_grp_{stat}") ** wcol).alias("_e"))
    d = d.with_columns((pl.col(col).rank("ordinal") * 5 // (pl.len() + 1) + 1).alias("q"))
    return d.group_by("q").agg(pl.col(col).mean().alias(col), (pl.col(stat).sum() / pl.col("_e").sum()).alias("ratio"),
                               pl.len().alias("n")).sort("q")


def ols_oos(df: pl.DataFrame, y: str, specs: dict[str, list[str]]) -> dict[str, float]:
    """Leave-one-season-out RMSE for linear fits of y on each spec's columns."""
    seasons = sorted(df["season_id"].unique().to_list())
    out = {}
    for k, cols in specs.items():
        se, n = 0.0, 0
        for hold in seasons:
            tr, te = df.filter(pl.col("season_id") != hold), df.filter(pl.col("season_id") == hold)
            Xtr = np.c_[np.ones(tr.height), tr.select(cols).to_numpy()] if cols else np.ones((tr.height, 1))
            Xte = np.c_[np.ones(te.height), te.select(cols).to_numpy()] if cols else np.ones((te.height, 1))
            b, *_ = np.linalg.lstsq(Xtr, tr[y].to_numpy(), rcond=None)
            se += float(np.sum((te[y].to_numpy() - Xte @ b) ** 2))
            n += te.height
        out[k] = (se / n) ** 0.5
    return out


def main() -> None:
    pg = pl.read_parquet(config.DATA_PROCESSED / "player_games.parquet")
    market = load_market()
    tg = team_game_table(pg, market)
    days = tg["game_date"].n_unique()
    print(f"market totals: {market.height} events; matched {tg['game_id'].n_unique()} games on {days} game days "
          f"({datetime.now(ET):%Y-%m-%d %H:%M} ET)")
    print(tg.group_by("season_id").agg(pl.col("game_id").n_unique().alias("games"),
                                      pl.col("game_date").n_unique().alias("days"),
                                      pl.col("n_books").median().alias("books")).sort("season_id"))
    games = tg.filter(pl.col("is_home") == 1) if tg["is_home"].dtype != pl.Boolean else tg.filter(pl.col("is_home"))
    games = games.join(tg.group_by("game_id").agg(pl.col("box_team_pts").sum().alias("box_ppg")), on="game_id")
    print("\ngame total, leave-one-season-out RMSE:")
    for k, v in ols_oos(games, "total", {"league avg": [], "box": ["box_total"], "box ppg": ["box_ppg"],
                                          "market": ["market_total"],
                                          "box+market": ["box_ppg", "market_total"]}).items():
        print(f"  {k:12s} {v:6.2f}")
    print("team pts, leave-one-season-out RMSE:")
    for k, v in ols_oos(tg, "pts", {"box": ["box_team_pts"], "market/2": ["market_total"],
                                     "box+market/2": ["box_team_pts", "market_total"]}).items():
        print(f"  {k:12s} {v:6.2f}")
    sp = tg.join(cached_spreads(), on=["game_date", "team"], how="inner").with_columns(
        (pl.col("market_total") / 2 - pl.col("spread") / 2).alias("implied"))
    if sp.height >= 40:
        print(f"team pts with cached spreads ({sp.height} team-games, 2026-27 only), in-sample RMSE:")
        for k, cols in {"box": ["box_team_pts"], "market/2": ["market_total"], "implied": ["implied"],
                        "box+implied": ["box_team_pts", "implied"]}.items():
            X = np.c_[np.ones(sp.height), sp.select(cols).to_numpy()]
            b, *_ = np.linalg.lstsq(X, sp["pts"].to_numpy(), rcond=None)
            print(f"  {k:12s} {float(np.sqrt(np.mean((sp['pts'].to_numpy() - X @ b) ** 2))):6.2f}  coef {b[1:].round(2)}")
    df = player_frame(tg)
    print(f"\nplayer-games (10+ min, 10+ prior games): {df.height}")
    res = pl.DataFrame(player_test(df))
    with pl.Config(tbl_cols=20, tbl_width_chars=250, float_precision=4, tbl_hide_column_data_types=True):
        print(res)
        for s in STATS:
            print(f"\n{s}: actual / engine-expected by rel_box quintile")
            print(by_bucket(df, s))


if __name__ == "__main__":
    main()
