"""Edge audit: where does the model disagree most with the book, and do bigger edges pay?

    uv run python -m nba_ladders.audit_edges            # prints markdown tables (docs/audits/edge_auditor.md)
    uv run python -m nba_ladders.audit_edges --no-resim # skip re-simulating the top-20 backtest rungs

Read-only: uses market_backtest.parquet, the cached historical/live odds (data/raw/, read only), the saved
spots cards and box scores. Changes no model code and writes no data. Two datasets:

1. Backtest (Sportsbet ladder rungs ~2h before tip, 2024-25 / 2025-26, p_model as-at the game day). Adds
   Sportsbet's own two-way de-vigged probability (its Under at the same point) and a cross-book consensus.
2. Live cards (data/processed/spots/<date>.parquet), graded with spots.grade_day (which only reads).
"""

import argparse
import glob
import itertools
import os
from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from nba_ladders import config

BT = config.DATA_PROCESSED / "market_backtest.parquet"
SPOTS = config.DATA_PROCESSED / "spots"
RNG = np.random.default_rng(0)
SB_OVERROUND = 1.077  # median Sportsbet two-way overround on its ladder rungs (2025-26, where it quotes Unders)


# ------------------------------------------------------------------ helpers
def season_of(col: str = "game_date") -> pl.Expr:
    return pl.when(pl.col(col) < date(2025, 7, 1)).then(pl.lit("2024-25")).otherwise(pl.lit("2025-26")).alias("season")


def pnl_expr() -> pl.Expr:
    return pl.when(pl.col("hit")).then(pl.col("price") - 1).otherwise(-1.0).alias("pnl")


def day_boot(days: np.ndarray, pnl: np.ndarray, n_boot: int = 2000) -> tuple[float, float]:
    """90% CI of flat-stake ROI, resampling whole game days (rungs on one night are correlated)."""
    if len(pnl) == 0:
        return (np.nan, np.nan)
    u, inv = np.unique(days, return_inverse=True)
    s = np.bincount(inv, weights=pnl)
    c = np.bincount(inv).astype(float)
    idx = RNG.integers(0, len(u), (n_boot, len(u)))
    r = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(r, 5)), float(np.percentile(r, 95))


def bucket_table(df: pl.DataFrame, col: str, edges: list[float], day_col: str, imp_cols: list[str]) -> pl.DataFrame:
    labels = [f"<{edges[0]:g}"] + [f"{a:g}..{b:g}" for a, b in itertools.pairwise(edges)] + [f">={edges[-1]:g}"]
    d = df.with_columns(pl.col(col).cut(edges, labels=labels, left_closed=True).alias("bucket"))
    rows = []
    for lab in labels:
        g = d.filter(pl.col("bucket") == lab)
        if g.is_empty():
            continue
        lo, hi = day_boot(g[day_col].to_numpy(), g["pnl"].to_numpy())
        row = {"bucket": lab, "n": g.height, "days": g[day_col].n_unique(), "hit": g["hit"].mean()}
        for c in imp_cols:
            row[f"mean_{c}"] = g[c].mean()
        row["hit_minus_" + imp_cols[1]] = g["hit"].mean() - g[imp_cols[1]].mean()
        row.update(avg_price=g["price"].mean(), roi=g["pnl"].mean(), roi_lo90=lo, roi_hi90=hi)
        rows.append(row)
    return pl.DataFrame(rows)


def md(df: pl.DataFrame, digits: int = 3) -> str:
    cols = df.columns
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.iter_rows():
        cells = []
        for v in r:
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else f"{v:.{digits}f}")
            else:
                cells.append("" if v is None else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def info_test(df: pl.DataFrame, mkt: str) -> dict:
    """hit ~ a + b logit(market) + c logit(model); c > 0 = model adds information beyond the market."""
    from scipy.optimize import minimize

    y = df["hit"].to_numpy().astype(float)
    xb, xm = logit(df[mkt].to_numpy()), logit(df["p_model"].to_numpy())

    def fit(cols):
        x = np.column_stack([np.ones_like(y), *cols])
        r = minimize(lambda w: np.mean(np.logaddexp(0, x @ w) - y * (x @ w)), np.zeros(x.shape[1]), method="BFGS")
        return r.x, np.sqrt(np.diag(r.hess_inv) / len(y)), r.fun

    _, _, llb = fit([xb])
    w, se, llbm = fit([xb, xm])
    _, _, llm = fit([xm])
    return {"n": len(y), "logloss_market": round(float(llb), 5), "logloss_model": round(float(llm), 5),
            "logloss_both": round(float(llbm), 5), "coef_market": round(float(w[1]), 3), "coef_model": round(float(w[2]), 3),
            "coef_model_se": round(float(se[2]), 3)}


# ------------------------------------------------------------------ backtest
def sb_fair() -> pl.DataFrame:
    """Per (event, player, stat, threshold): Sportsbet two-way de-vig, its margin, staleness, and a cross-book
    consensus (median of each book's own two-way de-vig at that point). Read-only over data/raw."""
    from nba_ladders.sources.odds_api import load_cached

    o = load_cached("historical").filter(pl.col("point").is_not_null())
    o = o.with_columns((pl.col("point").floor() + 1).cast(pl.Int64).alias("thr"))
    two = (o.group_by("bookmaker", "event_id", "player", "stat", "thr", "side")
           .agg(pl.col("price").mean(), pl.col("price").n_unique().alias("n_px"),
                pl.col("snapshot").first(), pl.col("last_update").max(), pl.col("commence_time").first())
           .pivot(on="side", index=["bookmaker", "event_id", "player", "stat", "thr", "snapshot", "commence_time"],
                  values=["price", "n_px", "last_update"], aggregate_function="first"))
    two = two.with_columns((1 / pl.col("price_Over") / (1 / pl.col("price_Over") + 1 / pl.col("price_Under"))).alias("fair"),
                           (1 / pl.col("price_Over") + 1 / pl.col("price_Under")).alias("overround"))
    sb = two.filter(pl.col("bookmaker") == "sportsbet").select(
        "event_id", pl.col("player").alias("player_api"), "stat", pl.col("thr").alias("threshold"),
        pl.col("fair").alias("p_sb_fair"), pl.col("overround").alias("sb_overround"),
        pl.col("n_px_Over").alias("sb_dup_prices"),
        ((pl.col("snapshot").str.to_datetime("%Y-%m-%dT%H%M%SZ", time_zone="UTC")
          - pl.col("last_update_Over").str.to_datetime(time_zone="UTC")).dt.total_minutes()).alias("sb_age_min"),
        ((pl.col("commence_time").str.to_datetime(time_zone="UTC")
          - pl.col("snapshot").str.to_datetime("%Y-%m-%dT%H%M%SZ", time_zone="UTC")).dt.total_minutes()).alias("snap_to_tip_min"))
    cons = (two.filter(pl.col("fair").is_not_null())
            .group_by("event_id", "player", "stat", "thr")
            .agg(pl.col("fair").median().alias("p_cons"), pl.col("bookmaker").n_unique().alias("n_books"))
            .rename({"player": "player_api", "thr": "threshold"}))
    return sb.join(cons, on=["event_id", "player_api", "stat", "threshold"], how="left")


def load_backtest() -> pl.DataFrame:
    bt = pl.read_parquet(BT)
    bt = bt.join(sb_fair(), on=["event_id", "player_api", "stat", "threshold"], how="left")
    pg = pl.read_parquet(config.DATA_PROCESSED / "player_games.parquet").select("player_id", "game_date").unique().sort(
        "player_id", "game_date").with_columns(pl.col("game_date").shift(1).over("player_id").alias("prev_game"))
    bt = bt.join(pg, on=["player_id", "game_date"], how="left").with_columns(
        (pl.col("game_date") - pl.col("prev_game")).dt.total_days().alias("days_since_last"),
        # Sportsbet only quoted Unders from 2025-26: elsewhere de-vig proportionally by its median overround
        pl.coalesce("p_sb_fair", pl.col("p_book") / SB_OVERROUND).alias("p_fair"),
        pl.when(pl.col("p_sb_fair").is_not_null()).then(pl.lit("two-way")).otherwise(pl.lit("proportional")).alias("fair_src"))
    return bt.with_columns(
        season_of(), pnl_expr(),
        (pl.col("price") * pl.col("p_model") - 1).alias("ev_model"),
        (pl.col("p_model") - pl.col("p_book")).alias("edge_book"),
        (pl.col("p_model") - pl.col("p_fair")).alias("edge_fair"),
        # the live system's "honest" p: fair market moved 0.15 toward the model
        (pl.col("price") * (pl.col("p_fair") + 0.15 * (pl.col("p_model") - pl.col("p_fair"))) - 1).alias("ev_honest"))


def bt_quality(bt: pl.DataFrame) -> list[str]:
    from nba_ladders.sources.injury_report import player_key
    from nba_ladders.sources.odds_api import AU_BASE, load_cached

    L = ["### Backtest data quality", ""]
    n = bt.height
    L.append(f"- Rungs: {n:,}; player-games: {bt.select('event_id', 'player').n_unique():,}; days: {bt['game_date'].n_unique()}.")
    L.append(f"- `p_us` (US no-vig reference) is null on **{bt['p_us'].null_count() / n:.0%}** of rungs: the US join never matched.")
    L.append(f"- `p_book` = 1/price (includes Sportsbet's margin; it is NOT de-vigged). Sportsbet Under found at the same "
             f"point for {bt['p_sb_fair'].is_not_null().mean():.1%} of rungs; median overround there "
             f"{bt['sb_overround'].median():.3f} (p10 {bt['sb_overround'].quantile(.1):.3f}, p90 {bt['sb_overround'].quantile(.9):.3f}).")
    L.append(f"- Snapshot timing: median {bt['snap_to_tip_min'].median():.0f} min before tip "
             f"(min {bt['snap_to_tip_min'].min():.0f}, max {bt['snap_to_tip_min'].max():.0f}); Sportsbet `last_update` age at "
             f"snapshot median {bt['sb_age_min'].median():.0f} min, p99 {bt['sb_age_min'].quantile(.99):.0f}, "
             f"share >60 min {(bt['sb_age_min'] > 60).mean():.2%}. So prices are fresh as-at T-2h but miss news in the last 2h.")
    L.append(f"- Duplicate Sportsbet rows for one rung in a snapshot with different prices: {(bt['sb_dup_prices'] > 1).mean():.1%} "
             "of rungs (build() keeps an arbitrary one via `unique`; the gaps are a few cents).")
    L.append(f"- p_model exactly 0 or 1 (30k sims): {((bt['p_model'] == 0) | (bt['p_model'] == 1)).sum():,}; "
             f"p_book >= 0.95 (price <= $1.05): {(bt['p_book'] >= 0.95).sum():,}; price >= $10: {(bt['price'] >= 10).sum():,}; "
             f"price == $1.00 (p_book = 1): {(bt['price'] <= 1.0).sum():,}.")
    L.append(f"- Small samples: history_games < 20 on {(bt['history_games'] < 20).mean():.1%} of rungs "
             f"(min {bt['history_games'].min()}); season_games_before < 5 on {(bt['season_games_before'] < 5).mean():.1%}.")
    # name mismatch vs did-not-play: Sportsbet player-games that never made the backtest
    odds = load_cached("historical").filter(pl.col("bookmaker") == AU_BASE, pl.col("side") == "Over")
    sbp = odds.select("event_id", "player").unique()
    got = bt.select("event_id", pl.col("player_api").alias("player")).unique()
    miss = sbp.join(got, on=["event_id", "player"], how="anti")
    keys = set(pl.read_parquet(config.DATA_PROCESSED / "player_games.parquet")["player_name"]
               .map_elements(player_key, return_dtype=pl.String).unique().to_list())
    names = miss["player"].unique().to_list()
    never = sorted(x for x in names if player_key(x) not in keys)
    L.append(f"- Sportsbet player-games not in the backtest: {miss.height:,} of {sbp.height:,} ({miss.height / sbp.height:.1%}); "
             f"mostly DNP (void) or too little history. Names that never match any box-score name: {len(never)} "
             f"({', '.join(never[:12])}{'...' if len(never) > 12 else ''}).")
    dup_keys = (bt.select("game_date", "player", "player_api").unique()
                .group_by("game_date", "player_api").agg(pl.col("player").n_unique().alias("k")).filter(pl.col("k") > 1))
    L.append(f"- One odds name mapped to 2+ box-score players on a day (key collision): {dup_keys.height}.")
    L.append("- Look-ahead risks (not leaks of the result itself): `starter_out` / the `starter_out` angle come from the box score "
             "(starter on roster but didn't play), not the injury report; the model is NOT given it in build(), it's a tag. "
             "`positions()` and `player_groups()` (position groups for opponent multipliers) use the latest index / "
             "full-sample per-36 rates. Everything else in simulate_player filters `game_date < as_of`.")
    return L


def bt_top(bt: pl.DataFrame, sort: str, k: int = 20) -> pl.DataFrame:
    """Largest disagreements, one rung per player-game (a whole ladder otherwise floods the list)."""
    return (bt.sort(sort, descending=True).unique(["event_id", "player"], keep="first")
            .sort(sort, descending=True).head(k))


def resim(top: pl.DataFrame) -> pl.DataFrame:
    """Re-run the as-at simulation for each top rung: minutes projection and adjustments driving it."""
    from nba_ladders.market import model_p
    from nba_ladders.price import simulate_player

    pg = pl.read_parquet(config.DATA_PROCESSED / "player_games.parquet")
    out = []
    for r in top.iter_rows(named=True):
        sim = simulate_player(r["player"], opponent=r["opp"], as_of=r["game_date"], verbose=False, n=30_000)
        box = pg.filter(pl.col("player_id") == r["player_id"], pl.col("game_date") == r["game_date"]).row(0, named=True)
        prev = pg.filter(pl.col("player_id") == r["player_id"], pl.col("game_date") < r["game_date"]).sort("game_date")
        row = {"proj_min": None, "min_p10": None, "min_p90": None, "p_resim": None, "hist_kind": None, "hist_from": None,
               "opp_mult": None}
        if sim:
            st, info = sim
            m = st["minutes"]
            row.update(proj_min=float(np.mean(m)), min_p10=float(np.percentile(m, 10)), min_p90=float(np.percentile(m, 90)),
                       p_resim=model_p(st, r["stat"], r["threshold"]), hist_kind=info["kind"], hist_from=str(info["from"]),
                       opp_mult=f"reb {info['opp_reb']:.2f} pts {info['opp_pts']:.2f} ast {info['opp_ast']:.2f}")
        actual = sum(box[s] for s in r["stat"].split("+"))
        row.update(last5_min=prev.tail(5)["minutes"].mean(), last20_min=prev.tail(20)["minutes"].mean(),
                   last_game=str(prev["game_date"].max()), act_min=box["minutes"], actual=actual)
        out.append(row)
    return pl.concat([top, pl.DataFrame(out)], how="horizontal")


def bt_section(do_resim: bool) -> list[str]:
    bt = load_backtest()
    L = ["## 1. Backtest: Sportsbet ladders 2024-25 and 2025-26", ""]
    L += bt_quality(bt)
    show = ["game_date", "player", "team", "opp", "stat", "threshold", "price", "p_book", "p_fair", "p_cons", "p_model",
            "ev_model", "hit", "angle", "history_games", "season_games_before", "days_since_last", "luck_ast", "luck_reb"]
    extra = ["p_resim", "proj_min", "min_p10", "min_p90", "last5_min", "last20_min", "last_game", "act_min", "actual",
             "hist_kind", "hist_from", "opp_mult"]
    for title, col, expr in (("|p_model - p_book|", "absdiff", (pl.col("p_model") - pl.col("p_book")).abs()),
                             ("p_model - p_book (model above the book: the betting side)", "updiff",
                              pl.col("p_model") - pl.col("p_book")),
                             ("model EV at the offered price (price x p_model - 1)", "ev_model", pl.col("ev_model"))):
        t = bt_top(bt.with_columns(expr.alias(col)), col)
        if do_resim:
            t = resim(t)
        cols = show + ([c for c in extra if c in t.columns])
        L += ["", f"### Top 20 player-games by {title} (largest rung per player-game)", "", md(t.select(cols), 2)]
        L.append(f"\nHit {t['hit'].sum()}/20; flat-stake P&L {t['pnl'].sum():+.1f}u; mean p_model {t['p_model'].mean():.2f} "
                 f"vs mean p_book {t['p_book'].mean():.2f}.")
    # direction of the biggest disagreements over the whole set
    big = bt.filter((pl.col("p_model") - pl.col("p_book")).abs() >= 0.30)
    L.append(f"\nRungs with |p_model - p_book| >= 0.30: {big.height:,}; model above book on "
             f"{(big['p_model'] > big['p_book']).mean():.0%}; of those, hit {big.filter(pl.col('p_model') > pl.col('p_book'))['hit'].mean():.3f} "
             f"vs mean p_book {big.filter(pl.col('p_model') > pl.col('p_book'))['p_book'].mean():.3f} vs mean p_model "
             f"{big.filter(pl.col('p_model') > pl.col('p_book'))['p_model'].mean():.3f}.")

    L += ["", "### Does the model add information beyond the price?", ""]
    for s in ["all", "2024-25", "2025-26"]:
        g = bt if s == "all" else bt.filter(pl.col("season") == s)
        L.append(f"- {s}, vs Sportsbet fair (two-way where quoted, else proportional): {info_test(g, 'p_fair')}")
        gc = g.filter(pl.col("p_cons").is_not_null())
        if gc.height:
            L.append(f"- {s}, vs cross-book consensus (two-way de-vig median, n books>=1): {info_test(gc, 'p_cons')}")

    edges = [-0.3, -0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.3]
    evs = [0, 0.05, 0.1, 0.2, 0.5, 1.0]
    hev = [-0.1, -0.05, 0, 0.03, 0.05, 0.1]
    for s in ["all", "2024-25", "2025-26"]:
        g = bt if s == "all" else bt.filter(pl.col("season") == s)
        L += ["", f"### Buckets, {s} (backing every Over at Sportsbet's price, 1u flat; 90% CI resamples game days)", "",
              "By projected edge p_model - p_fair:", "",
              md(bucket_table(g, "edge_fair", edges, "game_date", ["p_book", "p_fair", "p_model"])),
              "", "By model EV at the offered price (price x p_model - 1):", "",
              md(bucket_table(g, "ev_model", evs, "game_date", ["p_book", "p_fair", "p_model"])),
              "", "By honest EV (live method: fair + 0.15 x (model - fair), at the offered price):", "",
              md(bucket_table(g, "ev_honest", hev, "game_date", ["p_book", "p_fair", "p_model"]))]
    # by stat for the top edge bucket, all seasons
    L += ["", "### Where the big model-above-book edges come from (ev_model >= 0.5)", ""]
    hi = bt.filter(pl.col("ev_model") >= 0.5)
    rows = []
    for lab, cond in (("back from 14+ days out", pl.col("days_since_last") >= 14),
                      ("season_games_before < 5", pl.col("season_games_before") < 5),
                      ("April (last ~2 weeks of the regular season)", pl.col("game_date").dt.month() == 4),
                      ("history_games < 40", pl.col("history_games") < 40),
                      ("none of the above", (pl.col("days_since_last").fill_null(99) < 14) & (pl.col("season_games_before") >= 5)
                       & (pl.col("game_date").dt.month() != 4) & (pl.col("history_games") >= 40))):
        g = hi.filter(cond)
        lo, hi90 = day_boot(g["game_date"].to_numpy(), g["pnl"].to_numpy())
        rows.append({"slice": lab, "n": g.height, "share": g.height / hi.height, "hit": g["hit"].mean(),
                     "mean_p_fair": g["p_fair"].mean(), "mean_p_model": g["p_model"].mean(), "roi": g["pnl"].mean(),
                     "roi_lo90": lo, "roi_hi90": hi90})
    L.append(md(pl.DataFrame(rows)))
    L += ["", "### Where the big model-below-book gaps come from (p_model - p_book <= -0.30)", ""]
    lo_ = bt.filter(pl.col("p_model") - pl.col("p_book") <= -0.30)
    rows = []
    for (m,), g in lo_.group_by([pl.col("game_date").dt.strftime("%Y-%m").alias("m")]):
        rows.append({"month": m, "n": g.height, "hit": g["hit"].mean(), "mean_p_book": g["p_book"].mean(),
                     "mean_p_model": g["p_model"].mean()})
    L.append(md(pl.DataFrame(rows).sort("month")))
    L += ["", "### p_model - p_fair >= 0.10, by stat and season", ""]
    rows = []
    for (s, st), g in bt.filter(pl.col("edge_fair") >= 0.10).group_by(["season", "stat"]):
        lo, hi = day_boot(g["game_date"].to_numpy(), g["pnl"].to_numpy())
        rows.append({"season": s, "stat": st, "n": g.height, "hit": g["hit"].mean(), "mean_p_fair": g["p_fair"].mean(),
                     "mean_p_model": g["p_model"].mean(), "roi": g["pnl"].mean(), "roi_lo90": lo, "roi_hi90": hi})
    L.append(md(pl.DataFrame(rows).sort("season", "stat")))
    return L


# ------------------------------------------------------------------ live cards
def tips() -> tuple[dict, pl.DataFrame]:
    """First tip per ET day, and each player's own tip (from the live odds cache)."""
    from nba_ladders.sources.injury_report import player_key
    from nba_ladders.sources.odds_api import load_cached

    o = load_cached("live").select("commence_time", "player").unique().with_columns(
        pl.col("commence_time").str.to_datetime(time_zone="UTC").alias("tip"))
    o = o.with_columns(pl.col("tip").dt.convert_time_zone("America/New_York").dt.date().alias("day"))
    first = {r[0]: r[1] for r in o.group_by("day").agg(pl.col("tip").min()).iter_rows()}
    per = (o.filter(pl.col("player").is_not_null())
           .with_columns(pl.col("player").map_elements(player_key, return_dtype=pl.String).alias("key"))
           .group_by("day", "key").agg(pl.col("tip").min().alias("player_tip_utc")))
    return first, per


def load_live() -> pl.DataFrame:
    from nba_ladders.sources.injury_report import player_key
    from nba_ladders.spots import LIVE_FROM, grade_day

    first, per = tips()
    frames = []
    for f in sorted(glob.glob(str(SPOTS / "*.parquet"))):
        d = date.fromisoformat(os.path.basename(f)[:10])
        before = os.path.getmtime(f)
        g = grade_day(d)
        assert os.path.getmtime(f) == before, "grade_day rewrote a card"
        if g.is_empty():
            continue
        written = datetime.fromtimestamp(before, UTC)
        tip = first.get(d)
        frames.append(g.with_columns(pl.lit(written).alias("written_utc"),
                                     pl.lit(tip, dtype=pl.Datetime("us", "UTC")).alias("first_tip_utc"),
                                     pl.lit(d >= LIVE_FROM).alias("live_window")))
    df = pl.concat(frames, how="diagonal_relaxed")
    pg = pl.read_parquet(config.DATA_PROCESSED / "player_games.parquet").select(
        pl.col("player_name").alias("player"), pl.col("game_date").alias("day"), pl.col("minutes").alias("act_min"),
        "pts", "reb", "ast")
    df = df.with_columns(pl.col("player").map_elements(player_key, return_dtype=pl.String).alias("key")).join(
        per, on=["day", "key"], how="left")
    return df.join(pg, on=["player", "day"], how="left").with_columns(
        (pl.col("written_utc") < pl.col("first_tip_utc")).alias("pregame_file"),
        (pl.col("written_utc") < pl.col("player_tip_utc")).alias("pregame_row"),
        (pl.col("p_model") - pl.col("p_mkt")).alias("edge"),
        (pl.col("price") * pl.col("p_model") - 1).alias("ev_model"),
        (1 / pl.col("price")).alias("p_book"))


def live_section() -> list[str]:
    df = load_live()
    L = ["", "## 2. Live cards (spots, 31 Oct - 23 Nov 2026)", ""]
    days = df.select("day", "written_utc", "first_tip_utc", "pregame_file", "live_window").unique().sort("day")
    L.append("### Were the saved cards written before tip-off? (file mtime vs first tip of that ET day)")
    L.append("")
    L.append(md(days.with_columns(pl.col("written_utc").dt.strftime("%m-%d %H:%M"),
                                  pl.col("first_tip_utc").dt.strftime("%m-%d %H:%M"))))
    L.append("\ngrade_day only reads the card (mtime unchanged after grading, asserted). Each file is the *last* run of its "
             "day, so if the last run was after tip it may include post-tip news or prices.")
    played = df.filter(pl.col("hit").is_not_null())
    pr = played.filter(pl.col("live_window"))
    L.append(f"\nPer bet (file time vs that player's own tip), live window: written before his tip {int(pr['pregame_row'].sum())}, "
             f"after {int((~pr['pregame_row']).sum())}, unknown {pr['pregame_row'].null_count()}; after-tip days: "
             f"{sorted({str(d) for d in pr.filter(~pl.col('pregame_row'))['day'].to_list()})}.")
    L.append(f"\nRows {df.height}; graded (played and triggered) {played.height}; void/DNP {df.height - played.height}. "
             f"Kinds: {dict(played['kind'].value_counts().iter_rows())}. Grades: {dict(played['grade'].value_counts().sort('grade').iter_rows())}.")
    unmatched = df.filter(pl.col("hit").is_null(), pl.col("act_min").is_not_null(), pl.col("if_sits").is_null())
    L.append(f"Rows voided although the exact name has a box score that day (name-key mismatch): {unmatched.height}.")
    sgm = played.filter(pl.col("kind") == "SGM")
    L.append(f"SGM rows: {sgm.height}; their p_mkt is NOT a market price: it is the product of de-vigged AU-median legs x "
             "the model's correlation lift, and price is a builder estimate (factor x book legs), not a quoted price.")
    L.append(f"Rows where offered price x p_mkt > 1.15 (book far above the de-vigged median: stale or off-market price): "
             f"{(played['price'] * played['p_mkt'] > 1.15).sum()} of {played.height}; hit "
             f"{played.filter(pl.col('price') * pl.col('p_mkt') > 1.15)['hit'].mean():.3f} vs their mean p_mkt "
             f"{played.filter(pl.col('price') * pl.col('p_mkt') > 1.15)['p_mkt'].mean():.3f}.")
    L.append(f"base_min missing on {played['base_min'].null_count()} rows; base_min < 15 on {(played['base_min'] < 15).sum()}.")
    cl = played.filter(pl.col("clv").is_not_null())
    if cl.height:
        L.append(f"CLV available on {cl.height} singles: mean {cl['clv'].mean():+.3f}, beat close {(cl['clv'] > 0).mean():.0%}, "
                 f"exactly equal to close {(cl['clv'] == 0).mean():.0%} (the 'close' is often the same snapshot the card priced off), "
                 f"worse than close {(cl['clv'] < 0).mean():.0%}, "
                 f"median close taken {cl['close_min'].median():.0f} min before tip.")

    cols = ["day", "player", "team", "kind", "bet", "book", "price", "p_book", "p_mkt", "p_model", "p", "ev", "ev_model",
            "grade", "card", "situations", "tier", "base_min", "if_sits", "act_min", "pts", "reb", "ast", "hit", "clv"]
    base = played.unique(["day", "player", "bet"], keep="first").with_columns(pnl_expr())
    for title, col in (("|p_model - p_mkt|", "absdiff"), ("model EV at the offered price", "ev_model")):
        t = base.with_columns((pl.col("p_model") - pl.col("p_mkt")).abs().alias("absdiff")).sort(col, descending=True).head(20)
        L += ["", f"### Live: top 20 by {title}", "", md(t.select(cols), 2),
              (f"\nHit {t['hit'].sum()}/20; flat-stake P&L {t['pnl'].sum():+.1f}u; "
              f"mean p_model {t['p_model'].mean():.2f}, mean p_mkt {t['p_mkt'].mean():.2f}, mean honest p {t['p'].mean():.2f}.")]

    sets = {"all graded rows (one per day/player/bet)": base,
            "live window (4 Nov on), card written before that player's tip": base.filter(pl.col("live_window"), pl.col("pregame_row")),
            "card bets + triggered IF, live window, written before tip": base.filter(
                pl.col("live_window"), pl.col("pregame_row"), pl.col("card") | pl.col("if_sits").is_not_null())}
    for lab, g in sets.items():
        L += ["", f"### Live buckets: {lab} (n={g.height})", "", "By projected edge p_model - p_mkt:", "",
              md(bucket_table(g, "edge", [0.05, 0.1, 0.15, 0.2, 0.3], "day", ["p_book", "p_mkt", "p", "p_model"])),
              "", "By honest EV at the offered price (what the card ranks on):", "",
              md(bucket_table(g, "ev", [0.04, 0.08, 0.12, 0.2], "day", ["p_book", "p_mkt", "p", "p_model"])),
              "", "By model EV at the offered price:", "",
              md(bucket_table(g, "ev_model", [0.25, 0.5, 1.0], "day", ["p_book", "p_mkt", "p", "p_model"]))]
    rows = []
    lw = base.filter(pl.col("live_window"), pl.col("pregame_row"))
    for lab, g in (("all graded rows", base), ("live window, pregame", lw),
                   ("card + triggered IF, pregame", lw.filter(pl.col("card") | pl.col("if_sits").is_not_null())),
                   ("card only, pregame", lw.filter(pl.col("card"))),
                   ("not card, not IF, pregame", lw.filter(~pl.col("card"), pl.col("if_sits").is_null())),
                   ("singles, pregame", lw.filter(pl.col("kind") == "single")), ("SGM, pregame", lw.filter(pl.col("kind") == "SGM"))):
        lo, hi = day_boot(g["day"].to_numpy(), g["pnl"].to_numpy())
        rows.append({"set": lab, "n": g.height, "hits": int(g["hit"].sum()), "exp_honest": g["p"].sum(), "exp_mkt": g["p_mkt"].sum(),
                     "exp_model": g["p_model"].sum(), "exp_book": g["p_book"].sum(), "roi": g["pnl"].mean(), "roi_lo90": lo, "roi_hi90": hi})
    L += ["", "### Live totals (1u flat at the offered price)", "", md(pl.DataFrame(rows), 2)]
    rows = []
    for (gr,), g in base.group_by(["grade"]):
        lo, hi = day_boot(g["day"].to_numpy(), g["pnl"].to_numpy())
        rows.append({"grade": gr, "n": g.height, "hit": g["hit"].mean(), "exp_honest": g["p"].mean(), "exp_mkt": g["p_mkt"].mean(),
                     "exp_model": g["p_model"].mean(), "roi": g["pnl"].mean(), "roi_lo90": lo, "roi_hi90": hi})
    L += ["", "### Live by grade (all graded rows)", "", md(pl.DataFrame(rows).sort("grade"))]
    # calibration summary
    L.append(f"\nAll graded rows: hits {int(base['hit'].sum())} vs expected honest {base['p'].sum():.1f}, market {base['p_mkt'].sum():.1f}, "
             f"model {base['p_model'].sum():.1f}, book 1/price {base['p_book'].sum():.1f} (n {base.height}).")
    return L


def bet_log_section() -> list[str]:
    b = pl.read_csv(config.BET_LOG, infer_schema_length=0)
    have = b.filter(pl.col("odds").is_not_null() & (pl.col("odds") != ""))
    L = ["", "## 3. bets/bet_log.csv", "",
         (f"{b.height} rows; with odds {have.height}; with stake {b.filter(pl.col('stake').is_not_null() & (pl.col('stake') != '')).height}; "
         f"results {dict(b['result'].value_counts().iter_rows())}. No model or market probability is logged, so the log "
         "cannot be bucketed by edge; it is listed for context only.")]
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-resim", action="store_true")
    args = ap.parse_args()
    L = ["# Edge audit tables (generated by `uv run python -m nba_ladders.audit_edges`)", ""]
    L += bt_section(not args.no_resim)
    L += live_section()
    L += bet_log_section()
    print("\n".join(L))


if __name__ == "__main__":
    main()
