"""Angle K: shot profile vs defence. His shot mix x what tonight's defence allows by shot type.

Threes (his 3PA):   corner / above-the-break mix x defence's 3PA allowed per game in each (relative to league),
                    and catch-and-shoot / pull-up mix x defence's C&S / other 3PA allowed per game.
Points:             his points by zone (rim / floater / mid / corner 3 / above-break 3) x the defence's share
                    of attempts allowed in that zone (relative to league): where the scheme sends shots.

Everything is as at the weekly snapshot before the game (sources/shot_profile.py), shrunk toward last
season (regressed) and 1.0 by games played.

    uv run python -m nba_ladders.shot_profile                 # predictive test, 2024-25 .. now
    uv run python -m nba_ladders.shot_profile --team SAC      # tonight's defence profile
    uv run python -m nba_ladders.shot_profile --player "Name" --opponent SAC
"""

import argparse
from datetime import date
from functools import lru_cache

import numpy as np
import polars as pl

from nba_ladders import config
from nba_ladders.sources import shot_profile as src

ZONES = ("ra", "paint", "mid", "c3", "atb3")
ZONE_LAB = {"ra": "rim", "paint": "floater-zone", "mid": "mid-range", "c3": "corner-three", "atb3": "above-the-break three"}
ZONE_PTS = {"ra": 2, "paint": 2, "mid": 2, "c3": 3, "atb3": 3}
K_DEF = 10.0  # games: defence factor shrink
PRIOR_REGRESS = 0.5  # last season's final defence factor, regressed halfway to 1, is the early-season prior
K_PL = 60.0  # 3PA (or FGA) of last season (half-weighted) that his mix borrows when this season is thin


# ---------------------------------------------------------------- frames per snapshot
def _team_abbr() -> dict:
    pg = pl.read_parquet(config.DATA_PROCESSED / "player_games.parquet", columns=["team_id", "team"])
    return dict(pg.unique("team_id").iter_rows())


@lru_cache(maxsize=256)
def _defence_raw(season: str, date_to: date) -> pl.DataFrame | None:
    """Per team: gp, per-game attempts allowed by zone and C&S/other 3PA, each / league mean; zone share rel."""
    z, cs, al = (src.get(q, season, date_to, allow_fetch=date_to < date.today()) for q in ("opp_zones", "opp_cs", "opp_all"))
    if z is None or cs is None or al is None:
        return None
    z = src.parse("opp_zones", z)
    gp = src.parse("opp_all", al).select("team_id", "gp", pl.col("fg3a").alias("all3a"))
    c = src.parse("opp_cs", cs).select("team_id", pl.col("fg3a").alias("cs3a"))
    w = z.pivot(on="zone", index="team_id", values="fga").join(gp, on="team_id").join(c, on="team_id")
    tot = pl.sum_horizontal(*[pl.col(x) for x in ZONES])
    w = w.with_columns(*[(pl.col(x) / pl.col("gp")).alias(f"v_{x}") for x in ZONES],
                       *[(pl.col(x) / tot).alias(f"s_{x}") for x in ZONES],
                       (pl.col("cs3a") / pl.col("gp")).alias("v_cs"), ((pl.col("all3a") - pl.col("cs3a")) / pl.col("gp")).alias("v_oth"),
                       (pl.col("all3a") / pl.col("gp")).alias("v_3"))
    cols = [f"v_{x}" for x in ZONES] + [f"s_{x}" for x in ZONES] + ["v_cs", "v_oth", "v_3"]
    w = w.with_columns(*[(pl.col(c) / pl.col(c).mean()).alias(c) for c in cols])
    ab = _team_abbr()
    return w.with_columns(pl.col("team_id").replace_strict(ab, default=None).alias("team")).select("team", "gp", *cols)


def _prev_final(season: str) -> date | None:
    prev = {"2025-26": "2024-25", "2026-27": "2025-26"}.get(season)
    ds = src.snapshot_dates(prev) if prev else []
    return (prev, ds[-1]) if ds else None


@lru_cache(maxsize=256)
def defence(season: str, date_to: date) -> dict:
    """{team: {col: shrunk factor}}: this season's raw toward last season's final (regressed) and 1.0."""
    now = _defence_raw(season, date_to)
    if now is None:
        return {}
    pf = _prev_final(season)
    prev = _defence_raw(*pf) if pf else None
    pv = {r["team"]: r for r in prev.iter_rows(named=True)} if prev is not None else {}
    out = {}
    for r in now.iter_rows(named=True):
        n, p = r["gp"], pv.get(r["team"], {})
        out[r["team"]] = {c: (r[c] * n + (1 + (1 - PRIOR_REGRESS) * (p.get(c, 1.0) - 1)) * K_DEF) / (n + K_DEF)
                          for c in r if c not in ("team", "gp")}
    return out


@lru_cache(maxsize=256)
def _players_raw(season: str, date_to: date) -> pl.DataFrame | None:
    q = {k: src.get(k, season, date_to, allow_fetch=date_to < date.today()) for k in ("pl_zones", "pl_cs", "pl_pull")}
    if any(v is None for v in q.values()):
        return None
    z = src.parse("pl_zones", q["pl_zones"])
    w = z.pivot(on="zone", index="player_id", values=["fga", "fgm"])
    cs = src.parse("pl_cs", q["pl_cs"]).select("player_id", pl.col("fg3a").alias("cs3a"))
    pu = src.parse("pl_pull", q["pl_pull"]).select("player_id", pl.col("fg3a").alias("pu3a"))
    return w.join(cs, on="player_id", how="left").join(pu, on="player_id", how="left").fill_null(0.0)


@lru_cache(maxsize=256)
def players(season: str, date_to: date) -> dict:
    """{player_id: mix}: 3PA shares (c3/atb3, cs/pull), points shares by zone, and sample sizes.
    This season's counts plus last season's at half weight, capped at K_PL attempts."""
    now = _players_raw(season, date_to)
    if now is None:
        return {}
    pf = _prev_final(season)
    prev = _players_raw(*pf) if pf else None
    pv = {r["player_id"]: r for r in prev.iter_rows(named=True)} if prev is not None else {}
    out = {}
    for r in now.iter_rows(named=True):
        p = pv.get(r["player_id"], {})
        cnt = {}
        for key in [f"fga_{x}" for x in ZONES] + [f"fgm_{x}" for x in ZONES] + ["cs3a", "pu3a"]:
            cnt[key] = (r.get(key) or 0.0, p.get(key) or 0.0)
        a3_now = cnt["fga_c3"][0] + cnt["fga_atb3"][0]
        a3_prev = cnt["fga_c3"][1] + cnt["fga_atb3"][1]
        wp3 = min(0.5, K_PL / a3_prev) if a3_prev else 0.0  # last season counts half, at most K_PL attempts' worth
        fa_now = sum(cnt[f"fga_{x}"][0] for x in ZONES)
        fa_prev = sum(cnt[f"fga_{x}"][1] for x in ZONES)
        wpf = min(0.5, K_PL / fa_prev) if fa_prev else 0.0
        c = lambda k, wp, cnt=cnt: cnt[k][0] + wp * cnt[k][1]
        a3 = c("fga_c3", wp3) + c("fga_atb3", wp3)
        cp = c("cs3a", wp3) + c("pu3a", wp3)
        pts = {x: ZONE_PTS[x] * c(f"fgm_{x}", wpf) for x in ZONES}
        pt = sum(pts.values())
        out[r["player_id"]] = {"n3": a3_now, "nfga": fa_now, "c3": c("fga_c3", wp3) / a3 if a3 else None,
                               "cs": c("cs3a", wp3) / cp if cp else None,
                               **{f"p_{x}": (pts[x] / pt if pt else None) for x in ZONES},
                               **{f"a_{x}": c(f"fga_{x}", wpf) / (fa_now + wpf * fa_prev) if fa_now + wpf * fa_prev else None for x in ZONES}}
    return out


# ---------------------------------------------------------------- factors
def factors(mix: dict | None, d: dict | None) -> dict:
    """Threes and points factors for one player vs one defence. 1.0 when either side is unknown."""
    if not mix or not d:
        return {"f3_zone": 1.0, "f3_cs": 1.0, "f3": 1.0, "fpts": 1.0, "f3_vol": 1.0}
    out = {"f3_vol": d.get("v_3", 1.0)}
    out["f3_zone"] = (mix["c3"] * d["v_c3"] + (1 - mix["c3"]) * d["v_atb3"]) if mix.get("c3") is not None else 1.0
    out["f3_cs"] = (mix["cs"] * d["v_cs"] + (1 - mix["cs"]) * d["v_oth"]) if mix.get("cs") is not None else 1.0
    out["f3"] = (out["f3_zone"] * out["f3_cs"]) ** 0.5
    ps = [mix.get(f"p_{x}") for x in ZONES]
    out["fpts"] = sum(p * d[f"s_{x}"] for p, x in zip(ps, ZONES)) if all(p is not None for p in ps) else 1.0
    return out


def for_game(player_id: int, opponent: str, day: date) -> dict:
    """As-at factors (and the raw pieces for the slate note) for a player vs an opponent on `day`."""
    snap = src.snapshot_for(day)
    if snap is None:
        return {"f3": 1.0, "fpts": 1.0, "f3_zone": 1.0, "f3_cs": 1.0}
    season, dt = snap
    mix, d = players(season, dt).get(player_id), defence(season, dt).get(opponent)
    return {**factors(mix, d), "mix": mix, "def": d, "snap": dt}


def note(f: dict, opp: str, stat: str) -> str | None:
    """One line for the slate, e.g. 'SAC allow 1.38x league floater-zone shots; 31% of his points come from there'."""
    mix, d = f.get("mix"), f.get("def")
    if not mix or not d:
        return None
    if stat == "3pm":
        bits = []
        if mix.get("c3") is not None:
            bits.append(f"{mix['c3']:.0%} of his threes from the corner ({opp} corner 3PA {d['v_c3']:.2f}x, "
                        f"above-break {d['v_atb3']:.2f}x league)")
        if mix.get("cs") is not None:
            bits.append(f"{mix['cs']:.0%} catch-and-shoot ({opp} C&S 3PA {d['v_cs']:.2f}x, pull-up/other {d['v_oth']:.2f}x)")
        return f"shot profile {f['f3']:.2f}x on 3PA: " + "; ".join(bits)
    z = max(ZONES, key=lambda x: (mix.get(f"p_{x}") or 0) * abs(d[f"s_{x}"] - 1))
    return (f"shot profile {f['fpts']:.2f}x on points: {opp} allow {d[f's_{z}']:.2f}x league share of {ZONE_LAB[z]} shots; "
            f"{mix[f'p_{z}']:.0%} of his points come from there")


# ---------------------------------------------------------------- predictive test
FCOLS = ("f3_zone", "f3_cs", "f3", "fpts", "f3_vol")
SEASON_OF = {"22024": "2024-25", "22025": "2025-26", "22026": "2026-27"}


def backtest_frame() -> pl.DataFrame:
    """opp_position's player-games (as-at angle H factors, trailing-40 expectations) + expected threes + angle K."""
    df = pl.read_parquet(config.DATA_PROCESSED / "opp_position.parquet").filter(pl.col("season_id").is_in(list(SEASON_OF)))
    pg = pl.read_parquet(config.DATA_PROCESSED / "player_games.parquet").filter(pl.col("minutes") > 0).sort("player_id", "game_date")
    pg = pg.with_columns(pl.col("fg3m").rolling_sum(40, min_samples=1).shift(1).over("player_id").alias("_fg3m"))
    df = df.join(pg.select("player_id", "game_id", "_fg3m"), on=["player_id", "game_id"], how="left")
    df = df.with_columns((pl.col("_fg3a") / pl.col("_minutes") * pl.col("minutes")).alias("e_fg3a"),
                         (pl.col("_fg3m") / pl.col("_minutes") * pl.col("minutes")).alias("e_fg3m"))
    rows = []
    for (sid, pid, opp, gd) in df.select("season_id", "player_id", "opponent", "game_date").iter_rows():
        snap = src.snapshot_for(gd)
        if snap is None or snap[0] != SEASON_OF[sid]:
            rows.append(dict.fromkeys(FCOLS))
            continue
        s, dt = snap
        mx, dd = players(s, dt).get(pid), defence(s, dt).get(opp)
        rows.append(factors(mx, dd) if mx and dd else dict.fromkeys(FCOLS))
    return pl.concat([df, pl.DataFrame(rows, schema=dict.fromkeys(FCOLS, pl.Float64))], how="horizontal")


def _wls(y, X, w):
    """Weighted least squares with heteroskedasticity-robust (HC0) standard errors."""
    Xw = X * w[:, None]
    beta = np.linalg.solve(X.T @ Xw, Xw.T @ y)
    res = y - X @ beta
    meat = (X * (w * res)[:, None]).T @ (X * (w * res)[:, None])
    bread = np.linalg.inv(X.T @ Xw)
    return beta, np.sqrt(np.diag(bread @ meat @ bread))


def predictive(df: pl.DataFrame) -> pl.DataFrame:
    """Slope of (actual/expected - 1) on (factor - 1), alone and controlling for angle H's points factor.
    Slope 1.0 = the factor is fully real; 0 = noise."""
    out = []
    tests = [("fg3a", "f3_vol"), ("fg3a", "f3_zone"), ("fg3a", "f3_cs"), ("fg3a", "f3"), ("fg3m", "f3"), ("pts", "fpts")]
    for season in [None, *SEASON_OF]:
        d = df if season is None else df.filter(pl.col("season_id") == season)
        for stat, f in tests:
            e = f"e_{stat}"
            dd = d.drop_nulls([f, e, "f_grp_pts"]).filter(pl.col(e) > 0.5)
            if dd.height < 500:
                continue
            y = (dd[stat] / dd[e] - 1).to_numpy()
            w = dd[e].to_numpy()
            x = (dd[f] - 1).to_numpy()
            h = (dd["f_grp_pts"] - 1).to_numpy()
            b1, se1 = _wls(y, np.column_stack([np.ones_like(x), x]), w)
            b2, se2 = _wls(y, np.column_stack([np.ones_like(x), x, h]), w)
            sd = float(np.sqrt(np.average((x - np.average(x, weights=w)) ** 2, weights=w)))
            out.append({"season": season or "all", "stat": stat, "factor": f, "n": dd.height, "sd_f": sd,
                        "slope": b1[1], "se": se1[1], "slope_ctrl_H": b2[1], "se_ctrl": se2[1], "H_slope": b2[2]})
    return pl.DataFrame(out)


def buckets(df: pl.DataFrame, stat: str = "fg3m", f: str = "f3") -> pl.DataFrame:
    """Actual / expected by factor bucket (the spot thresholds)."""
    e = f"e_{stat}"
    return (df.drop_nulls([f, e]).filter(pl.col(e) > 0.5)
            .with_columns(pl.col(f).cut([0.85, 0.90, 0.95, 1.05, 1.10, 1.15]).alias("bucket"))
            .group_by("bucket").agg(pl.len().alias("n"), (pl.col(stat).sum() / pl.col(e).sum()).alias("act_over_exp"))
            .sort("bucket"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team")
    ap.add_argument("--player")
    ap.add_argument("--opponent")
    a = ap.parse_args()
    today = date.today()
    if a.team:
        s, dt = src.snapshot_for(today)
        d = defence(s, dt)[a.team]
        print(f"{a.team} as at {dt}: " + ", ".join(f"{k} {v:.2f}" for k, v in d.items()))
        return
    if a.player:
        from nba_ladders.market import player_key
        from nba_ladders.screens import parse_player_index
        from nba_ladders.sources.nba_stats import get_player_index

        idx = parse_player_index(get_player_index("2026-27"))
        pid = next(p for p, n in idx.select("player_id", "player_name").iter_rows() if player_key(n) == player_key(a.player))
        f = for_game(pid, a.opponent, today)
        print({k: v for k, v in f.items() if k.startswith("f")})
        for st in ("3pm", "pts"):
            print(note(f, a.opponent, st))
        return
    df = backtest_frame()
    df.write_parquet(config.DATA_PROCESSED / "shot_profile_bt.parquet")
    with pl.Config(tbl_rows=40, tbl_hide_column_data_types=True, float_precision=3, tbl_width_chars=200):
        print(predictive(df))
        for st, f in (("fg3a", "f3"), ("fg3m", "f3"), ("pts", "fpts")):
            print(st, f)
            print(buckets(df, st, f))


if __name__ == "__main__":
    main()
