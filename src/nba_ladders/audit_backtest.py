"""Backtest investigator: quick, read-only checks for misleading backtest results.

    uv run python -m nba_ladders.audit_backtest [check ...]

Checks (all offline, read existing processed/raw caches; nothing is written):
  status     starter_out (realised absence) vs what the ~5 PM injury report said (2025-26 rungs)
  starter    full-season starting-centre / tenure identity vs an as-at definition
  groups     G/W/B position groups from the latest 2 seasons vs as-at (look-ahead in angle H / usage)
  odds       snapshot timing, line staleness (last_update), books per rung, survivorship of rungs
  names      Sportsbet player names that never match a box score (silently dropped rungs)
  data       player_games duplicates, 0-minute rows, OT games, half-time boxes
  suffix     status_outcomes_22025 built before the injury-report suffix fix
  cluster    effective sample size of the headline ROI findings (rungs vs player-games), cluster CIs
  live       live spots files: written after tip-off, overwritten re-runs, CLV coverage, record CI
"""

import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from nba_ladders import config

P = config.DATA_PROCESSED


def _bt() -> pl.DataFrame:
    return pl.read_parquet(P / "market_backtest.parquet")


def _pg() -> pl.DataFrame:
    return pl.read_parquet(P / "player_games.parquet")


def _roi(df: pl.DataFrame) -> float:
    return float(np.where(df["hit"].to_numpy(), df["price"].to_numpy() - 1, -1.0).mean()) if df.height else float("nan")


def cluster_ci(df: pl.DataFrame, key: list[str], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """ROI with a 90% CI resampling whole clusters (e.g. player-game) instead of rungs or days."""
    d = df.with_columns(pl.when(pl.col("hit")).then(pl.col("price") - 1).otherwise(-1.0).alias("pnl"))
    g = d.group_by(key).agg(pl.col("pnl").sum().alias("s"), pl.len().alias("n"))
    s, n = g["s"].to_numpy(), g["n"].to_numpy()
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(s), len(s))
        boots.append(s[i].sum() / n[i].sum())
    return float(s.sum() / n.sum()), float(np.percentile(boots, 5)), float(np.percentile(boots, 95))


# ---------------------------------------------------------------- status: realised absences vs the report
def check_status() -> None:
    from nba_ladders.sources.injury_report import player_key

    bt = _bt().filter(pl.col("game_date") >= datetime(2025, 8, 1).date())
    bg = pl.read_parquet(P / "backup_big_games.parquet").select("player_id", "game_id", "starter_id", "starter_name",
                                                                "game_date", "starter_out")
    so = bt.filter(pl.col("starter_out")).join(bg.drop("starter_out"), on=["player_id", "game_date"], how="left")
    st = pl.read_parquet(P / "status_outcomes_22025.parquet")
    # re-key with the current (suffix-fixed) player_key so the check isn't hit by the old bug
    st = st.with_columns(pl.col("player").map_elements(player_key, return_dtype=pl.String).alias("k")).select(
        "game_date", "k", "status")
    so = so.with_columns(pl.col("starter_name").map_elements(player_key, return_dtype=pl.String).alias("k"))
    rep_days = st["game_date"].unique()
    so = so.filter(pl.col("game_date").is_in(rep_days.implode()))
    j = so.join(st, on=["game_date", "k"], how="left").with_columns(pl.col("status").fill_null("not listed"))
    pgame = j.unique(["player_id", "game_date"])
    print("starter_out backup-big player-games 2025-26 with a 5 PM report:", pgame.height)
    print(pgame.group_by("status").len().sort("len", descending=True))
    tails = j.filter(pl.col("price") >= 3)
    print("ROI by starter's 5 PM status (all rungs / tails >= $3):")
    for s in ["Out", "Doubtful", "Questionable", "Probable", "Available", "not listed"]:
        x, t = j.filter(pl.col("status") == s), tails.filter(pl.col("status") == s)
        if x.height:
            print(f"  {s:12s} rungs {x.height:5d} roi {_roi(x):+.3f} | tails {t.height:4d} roi {_roi(t):+.3f}")
    # the reverse: the starter was listed Out/Doubtful/Questionable but PLAYED -> backtest calls it 'starter in'
    pg = _pg().filter(pl.col("season_id") == "22025")
    starters = bg.select("starter_id", "starter_name").unique()
    sk = starters.with_columns(pl.col("starter_name").map_elements(player_key, return_dtype=pl.String).alias("k"))
    listed = st.join(sk, on="k").filter(pl.col("status").is_in(["Out", "Doubtful", "Questionable"]))
    played = pg.select(pl.col("player_id").alias("starter_id"), "game_date").with_columns(pl.lit(True).alias("pl"))
    listed = listed.join(played, on=["starter_id", "game_date"], how="left").with_columns(pl.col("pl").fill_null(False))
    print("starting centres listed at 5 PM (2025-26) -> actually played:")
    print(listed.group_by("status").agg(pl.len(), pl.col("pl").mean().alias("share_played")).sort("status"))


# ---------------------------------------------------------------- starter identity: full season vs as-at
def check_starter() -> None:
    bg = pl.read_parquet(P / "backup_big_games.parquet")
    pg = _pg().filter(pl.col("minutes") > 0)
    # as-at: did the season 'starter' have more prior-games minutes than the backup at that date?
    pg = pg.sort("game_date")
    cum = pg.select("season_id", "team_id", "player_id", "game_date", "minutes").with_columns(
        (pl.col("minutes").cum_sum().over("season_id", "team_id", "player_id") - pl.col("minutes")).alias("cum_min"),
        (pl.int_range(pl.len()).over("season_id", "team_id", "player_id")).alias("cum_gp"))
    # dates per team so we can look up 'minutes before this date' for any player
    me = bg.join(cum.select("player_id", "game_date", "cum_min", "cum_gp"), on=["player_id", "game_date"], how="left")
    st_cum = cum.select(pl.col("player_id").alias("starter_id"), "season_id", "game_date",
                        pl.col("cum_min").alias("s_cum"), pl.col("cum_gp").alias("s_gp")).sort("game_date")
    me = me.sort("game_date").join_asof(st_cum, on="game_date", by=["starter_id", "season_id"], strategy="backward")
    me = me.with_columns(pl.col("s_cum").fill_null(0), pl.col("s_gp").fill_null(0))
    so = me.filter(pl.col("starter_out"))
    print("backup-big games:", bg.height, "starter_out:", so.height)
    bad = so.filter((pl.col("s_cum") <= pl.col("cum_min")) | (pl.col("s_gp") < 3))
    print("starter_out games where, as at that date, the 'starter' had <3 prior games for the team or no more "
          f"minutes than the backup: {bad.height} ({bad.height / max(so.height, 1):.1%})")
    bt = _bt()
    bso = bt.filter(pl.col("starter_out"))
    bad_k = bad.select("player_id", "game_date").unique().with_columns(pl.lit(True).alias("lk"))
    x = bso.join(bad_k, on=["player_id", "game_date"], how="left").with_columns(pl.col("lk").fill_null(False))
    for f in (True, False):
        y = x.filter(pl.col("lk") == f)
        print(f"  market-backtest starter_out rungs, look-ahead starter={f}: {y.height} rungs, ROI {_roi(y):+.3f}, "
              f"tails {_roi(y.filter(pl.col('price') >= 3)):+.3f}")
    # teammates whose tenure ends early (traded/injured for season): 'rostered' window uses first..last game
    print("  note: tenure = first..last game for the team (with_without.tenures); games after a season-ending injury\n"
          "  are never 'starter out', games before a mid-season arrival never 'starter in'.")


# ---------------------------------------------------------------- groups: latest seasons applied to the past
def check_groups() -> None:
    from nba_ladders.absences import (
        BIG_A36_MAX,
        BIG_R36,
        BIG_R36_LOW,
        player_groups,
        position_groups,
    )
    from nba_ladders.scenarios import positions

    pg = _pg().filter(pl.col("minutes") > 0)
    now = player_groups()
    base = position_groups(positions())
    # as-at proxy: per-36 from the season itself (each season separately)
    by_season = pg.group_by("season_id", "player_id").agg(
        (pl.col("reb").sum() / pl.col("minutes").sum() * 36).alias("r36"),
        (pl.col("ast").sum() / pl.col("minutes").sum() * 36).alias("a36"), pl.col("minutes").sum().alias("m")
    ).filter(pl.col("m") >= 300)
    big = (pl.col("r36") >= BIG_R36) | ((pl.col("r36") >= BIG_R36_LOW) & (pl.col("a36") < BIG_A36_MAX))
    seas = by_season.join(base, on="player_id", how="left").with_columns(
        pl.when((pl.col("grp") == "W") & big).then(pl.lit("B")).otherwise(pl.col("grp")).alias("grp_season"))
    cmp = seas.join(now.rename({"grp": "grp_now"}), on="player_id", how="left")
    for s in ["22024", "22025"]:
        c = cmp.filter(pl.col("season_id") == s)
        diff = c.filter(pl.col("grp_now") != pl.col("grp_season"))
        print(f"{s}: player-seasons {c.height}, group differs from the production (latest-2-season) group: "
              f"{diff.height} ({diff.height / c.height:.1%})")
    print("positions(): latest listed position across all player indexes (2026-27 listing applied to 2019-25)")


# ---------------------------------------------------------------- odds: timing, staleness, coverage
def check_odds() -> None:
    from nba_ladders.sources.odds_api import load_cached

    o = load_cached("historical")
    o = o.with_columns(pl.col("snapshot").str.to_datetime(time_zone="UTC", strict=False).alias("snap"),
                       pl.col("commence_time").str.to_datetime(time_zone="UTC").alias("tip"),
                       pl.col("last_update").str.to_datetime(time_zone="UTC", strict=False).alias("upd"))
    sb = o.filter(pl.col("bookmaker") == "sportsbet", pl.col("side") == "Over")
    h = sb.select(((pl.col("tip") - pl.col("snap")).dt.total_minutes() / 60).alias("h")).unique()
    print("snapshot hours before tip (per event):", h["h"].describe().filter(pl.col("statistic").is_in(["mean", "min", "max"])).to_dicts())
    age = sb.select(((pl.col("snap") - pl.col("upd")).dt.total_minutes()).alias("age"))["age"].drop_nulls()
    print(f"Sportsbet line age at snapshot (min): median {age.median():.0f}, p90 {age.quantile(0.9):.0f}, "
          f"share > 60 min {(age > 60).mean():.1%}, > 6 h {(age > 360).mean():.1%}")
    bt = _bt()
    print("p_us (US no-vig reference) null share in market_backtest:", bt["p_us"].is_null().mean())
    pgm = bt.group_by("event_id", "player_id").agg(pl.len().alias("n"), pl.col("stat").n_unique().alias("stats"))
    print(f"rungs {bt.height:,} over {pgm.height:,} player-games ({bt.height / pgm.height:.1f} rungs each); "
          f"{bt['game_date'].n_unique()} game days")
    # survivorship: players who had a Sportsbet line but no box row (void or unmatched) are dropped
    from nba_ladders.sources.injury_report import player_key

    sbp = sb.with_columns(pl.col("tip").dt.convert_time_zone("America/New_York").dt.date().alias("d")).select(
        "player", "d").unique().with_columns(pl.col("player").map_elements(player_key, return_dtype=pl.String).alias("k"))
    pg = _pg().with_columns(pl.col("player_name").map_elements(player_key, return_dtype=pl.String).alias("k"))
    m = sbp.join(pg.select(pl.col("game_date").alias("d"), "k", "minutes"), on=["d", "k"], how="left")
    print(f"Sportsbet player-days {m.height:,}: no box row {m['minutes'].is_null().mean():.1%}, "
          f"box row with 0 min {(m['minutes'] == 0).mean():.2%}")
    nb = o.filter(pl.col("side") == "Over", pl.col("bookmaker").is_in(
        ["sportsbet", "tab", "dabble_au", "neds", "ladbrokes_au", "pointsbetau", "betr_au"]), pl.col("threshold").is_not_null())
    books = nb.group_by("event_id", "player", "stat", "threshold").agg(pl.col("bookmaker").n_unique().alias("nb"))
    print("AU books quoting each rung:", books["nb"].value_counts().sort("nb").to_dicts())


# ---------------------------------------------------------------- names
def check_names() -> None:
    from nba_ladders.sources.injury_report import player_key
    from nba_ladders.sources.odds_api import load_cached

    o = load_cached("historical").filter(pl.col("bookmaker") == "sportsbet")
    names = o.select("player").unique().with_columns(pl.col("player").map_elements(player_key, return_dtype=pl.String).alias("k"))
    keys = set(_pg().select(pl.col("player_name").map_elements(player_key, return_dtype=pl.String))["player_name"].to_list())
    miss = names.filter(~pl.col("k").is_in(list(keys)))
    rungs = o.filter(pl.col("player").is_in(miss["player"].implode())).height
    print(f"Sportsbet names never matched to any box score: {miss.height} of {names.height}, {rungs:,} raw rows")
    print(miss["player"].sort().to_list()[:40])


# ---------------------------------------------------------------- data quality
def check_data() -> None:
    pg = _pg()
    dup = pg.group_by("player_id", "game_id").len().filter(pl.col("len") > 1)
    print(f"player_games {pg.height:,}; duplicate player-game rows {dup.height}; minutes==0 rows "
          f"{(pg['minutes'] == 0).sum():,}; null minutes {pg['minutes'].is_null().sum()}")
    tm = pg.group_by("game_id", "team").agg(pl.col("minutes").sum().alias("tm"))
    print(f"team-games {tm.height:,}: OT (>250 team min) {(tm['tm'] > 250).sum():,} ({(tm['tm'] > 250).mean():.1%}); "
          f"short (<235) {(tm['tm'] < 235).sum()} (half-time / partial boxes?)")
    g = pg.group_by("game_id").agg(pl.col("team").n_unique().alias("t"))
    print(f"games with != 2 teams: {(g['t'] != 2).sum()}")
    trk = P / "tracking.parquet"
    if trk.exists():
        t = pl.read_parquet(trk)
        j = pg.filter(pl.col("minutes") > 0, pl.col("season_id").is_in(["22024", "22025", "22026"])).join(
            t.select("player_id", "game_date").unique().with_columns(pl.lit(1).alias("_t")), on=["player_id", "game_date"], how="left")
        print("player-games (min>0) 2024-27 without a tracking row:",
              j.group_by("season_id").agg(pl.col("_t").is_null().mean().round(3)).sort("season_id").to_dicts())
    bt = _bt()
    print("market_backtest: 'hit' uses the full-game box (incl. OT), as books settle; rungs in OT games:",
          bt.join(tm.join(pg.select("game_id", "team").unique(), on=["game_id", "team"]).select("team", "tm", "game_id")
                  .join(pg.select("game_id", "game_date", "team").unique(), on=["game_id", "team"]),
                  on=["team", "game_date"], how="left").filter(pl.col("tm") > 250).height)


# ---------------------------------------------------------------- suffix bug in status calibration
def check_suffix() -> None:
    from nba_ladders.sources.injury_report import player_key

    st = pl.read_parquet(P / "status_outcomes_22025.parquet")
    st = st.with_columns(pl.col("player").map_elements(player_key, return_dtype=pl.String).alias("k_new"))
    changed = st.filter(pl.col("k_new") != pl.col("player_key"))
    pg = _pg().filter(pl.col("season_id") == "22025").with_columns(
        pl.col("player_name").map_elements(player_key, return_dtype=pl.String).alias("k_new"))
    fix = changed.join(pg.select("game_date", "team", "k_new").with_columns(pl.lit(True).alias("pl_new")),
                       on=["game_date", "team", "k_new"], how="left").with_columns(pl.col("pl_new").fill_null(False))
    print(f"status_outcomes_22025: {st.height:,} listed rows; key changes with the suffix fix: {changed.height} "
          f"({changed['player'].n_unique()} players)")
    print(fix.group_by("status").agg(pl.len(), (pl.col("played") != pl.col("pl_new")).sum().alias("played_flag_flips")))
    old = st.group_by("status").agg((~pl.col("played")).mean().alias("p_sits_old"))
    new = st.join(fix.select("game_date", "team", "player", "pl_new"), on=["game_date", "team", "player"], how="left") \
        .with_columns(pl.coalesce("pl_new", "played").alias("pn")).group_by("status").agg((~pl.col("pn")).mean().alias("p_sits_new"))
    print(old.join(new, on="status").sort("status"))


# ---------------------------------------------------------------- effective n of headline findings
def check_cluster() -> None:
    bt = _bt()
    a = bt.filter(pl.col("stat") == "ast", pl.col("luck_ast") >= 1.10)
    pgames = a.select("event_id", "player_id").n_unique()
    r, lo, hi = cluster_ci(a, ["event_id", "player_id"])
    print(f"assist rungs luck>=1.10 at Sportsbet: {a.height} rungs = {pgames} player-games, {a['player_id'].n_unique()} players; "
          f"ROI {r:+.3f}, player-game cluster 90% CI {lo:+.3f}/{hi:+.3f}")
    r, lo, hi = cluster_ci(a, ["player_id"])
    print(f"   clustered by player: 90% CI {lo:+.3f}/{hi:+.3f}")
    top = a.group_by("player").agg(pl.len().alias("rungs"), pl.col("event_id").n_unique().alias("games")).sort("rungs", descending=True)
    print("   top players by rungs:", top.head(5).to_dicts())
    s = bt.filter(pl.col("starter_out"), pl.col("price") >= 3)
    r, lo, hi = cluster_ci(s, ["event_id", "player_id"])
    print(f"starter_out tails: {s.height} rungs = {s.select('event_id', 'player_id').n_unique()} player-games; "
          f"ROI {r:+.3f} CI {lo:+.3f}/{hi:+.3f}")


# ---------------------------------------------------------------- live record
def check_live() -> None:
    from nba_ladders.sources.odds_api import load_cached
    from nba_ladders.spots import LIVE_FROM, grade_day

    o = load_cached("live").select("home_team", "away_team", "commence_time").unique().with_columns(
        pl.col("commence_time").str.to_datetime(time_zone="UTC").alias("tip"))
    o = o.with_columns(pl.col("tip").dt.convert_time_zone("America/New_York").dt.date().alias("d"))
    first = o.group_by("d").agg(pl.col("tip").min().alias("first_tip"), pl.col("tip").max().alias("last_tip"))
    rows = []
    allg = []
    for f in sorted((P / "spots").glob("*.parquet")):
        d = datetime.fromisoformat(f.stem).date()
        mt = datetime.fromtimestamp(f.stat().st_mtime, UTC)
        ft = first.filter(pl.col("d") == d)
        ftip, ltip = (ft["first_tip"][0], ft["last_tip"][0]) if ft.height else (None, None)
        rows.append({"day": d, "written_utc": mt.strftime("%m-%d %H:%M"),
                     "mins_after_first_tip": round((mt - ftip).total_seconds() / 60) if ftip else None,
                     "after_last_tip": bool(ltip and mt > ltip), "live": d >= LIVE_FROM})
        try:
            g = grade_day(d)
            if g.height:
                allg.append(g.with_columns(pl.lit(d).alias("d")))
        except Exception as e:  # noqa: BLE001
            print("grade failed", d, e)
    with pl.Config(tbl_rows=40):
        print(pl.DataFrame(rows))
    g = pl.concat(allg, how="diagonal_relaxed")
    if "if_sits" not in g.columns:
        g = g.with_columns(pl.lit(None, dtype=pl.String).alias("if_sits"))
    live = g.filter(pl.col("d") >= LIVE_FROM, pl.col("hit").is_not_null(),
                    pl.col("card") | pl.col("if_sits").is_not_null()).unique(["day", "player", "bet"], keep="first")
    pnl = np.where(live["hit"].to_numpy(), live["price"].to_numpy() - 1, -1.0)
    rng = np.random.default_rng(0)
    days = live["d"].to_numpy()
    ud = np.unique(days)
    idx = {x: np.flatnonzero(days == x) for x in ud}
    boots = [np.concatenate([pnl[idx[x]] for x in rng.choice(ud, len(ud))]).sum() for _ in range(4000)]
    # simulate P&L if the honest p were true: is the result surprising?
    p, price = live["p"].to_numpy(), live["price"].to_numpy()
    sims = [(np.where(rng.random(len(p)) < p, price - 1, -1.0)).sum() for _ in range(4000)]
    print(f"live card+IF (as graded now): n {live.height}, hits {int(live['hit'].sum())}, P&L {pnl.sum():+.1f}u, "
          f"day-bootstrap 90% CI {np.percentile(boots, 5):+.1f}/{np.percentile(boots, 95):+.1f}u")
    print(f"   if honest p were true: P&L mean {np.mean(sims):+.1f}u, 90% {np.percentile(sims, 5):+.1f}/{np.percentile(sims, 95):+.1f}u; "
          f"share of sims >= actual {np.mean(np.array(sims) >= pnl.sum()):.2f}")
    iff = live.filter(pl.col("if_sits").is_not_null())
    card = live.filter(pl.col("if_sits").is_null())
    for lab, x in (("card", card), ("IF (triggered)", iff)):
        q = np.where(x["hit"].to_numpy(), x["price"].to_numpy() - 1, -1.0)
        print(f"   {lab}: n {x.height}, hits {int(x['hit'].sum())}, exp {x['p'].sum():.1f}, P&L {q.sum():+.1f}u")
    big = live.with_columns(pl.when(pl.col("hit")).then(pl.col("price") - 1).otherwise(-1.0).alias("pnl")).sort("pnl", descending=True)
    print("   top 5 winners:", big.head(5).select("day", "player", "bet", "price", "if_sits").to_dicts())
    c = live.filter(pl.col("kind") == "single")
    print(f"   CLV: singles {c.height}, with a closing price {c['close'].is_not_null().sum()}; close taken "
          f"{c['close_min'].drop_nulls().median() if c['close_min'].drop_nulls().len() else float('nan'):.0f} min before tip (median), "
          f"max {c['close_min'].drop_nulls().max() if c['close_min'].drop_nulls().len() else float('nan')}")
    cc = c.filter(pl.col("close").is_not_null(), pl.col("close_min") <= 60)
    print(f"   CLV with close <= 60 min before tip: n {cc.height}, mean clv {cc['clv'].mean() if cc.height else float('nan')}")


CHECKS = {"status": check_status, "starter": check_starter, "groups": check_groups, "odds": check_odds,
          "names": check_names, "data": check_data, "suffix": check_suffix, "cluster": check_cluster, "live": check_live}


def main() -> None:
    which = sys.argv[1:] or list(CHECKS)
    for w in which:
        print(f"\n===== {w} =====")
        CHECKS[w]()


if __name__ == "__main__":
    main()
