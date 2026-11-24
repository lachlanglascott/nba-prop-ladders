"""Model Improvement Tester: minutes blend for matching-lineup games in spots.analyse() (audit only, no deploy).

    uv run python -m nba_ladders.audit_improvement run      # replay -> data/processed/audit_min_<season>.parquet
    uv run python -m nba_ladders.audit_improvement report   # tables for docs/audits/model_improvement_tester.md

Replays the real spots.analyse() as-at every player-game where a rotation teammate (ROT_MPG, KEY_SHARE) was absent,
2024-25 / 2025-26 / 2026-27 to date, with each configuration on the same events and the same random numbers:
  - base: the engine as it is (spots.THIS_SEASON_MIN_MULT = 1, LAST_ROLE_EXP = 0)
  - A<m>: this season's matching games weigh m times more in the minutes blend
  - B<e>: last season's matching-game minutes scaled by (normal minutes now / normal minutes then) ** e
Inputs as at the game: his games this season before it (current team), last season's games on that team, teammates'
mpg / reb per 36 to date, conversions from earlier seasons. Who sat comes from the box score (stand-in for the
injury report) and the rotation lists use season mpg, as in rate_eval / backtest_context (same for every config).
Not in the replay (same for every config): usage bumps, opponent factors, spreads, own injury status, shot profile.
"""

import bisect
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl

from nba_ladders import config, spots
from nba_ladders.absences import player_groups
from nba_ladders.luck import load as load_tracking

SEASONS = ("22024", "22025", "22026")
TUNE = "22024"
CONFIGS = {"base": (1.0, 0.0), "A1.5": (1.5, 0.0), "A2": (2.0, 0.0), "A3": (3.0, 0.0), "A5": (5.0, 0.0),
           "B0.5": (1.0, 0.5), "B1": (1.0, 1.0), "AB": (None, None)}  # AB = tuned A x tuned B, filled at run time
N_SIM = 4000
RUNGS = {"pts": (10, 15, 20, 25), "reb": (4, 6, 8, 10, 12), "ast": (2, 4, 6, 8)}
PR = (15, 20, 25, 30)


class AsAt(dict):
    """id_name with mpg / r36 computed from games before the current date (season to date, all teams)."""

    def __init__(self, base: dict, cum: dict):
        super().__init__(base)
        self.cum, self.day = cum, None

    def get(self, key, default=None):
        if isinstance(key, tuple) and key[0] in ("mpg", "r36"):
            c = self.cum.get(key[1])
            if c is None:
                return default
            i = bisect.bisect_left(c["d"], self.day)
            if i == 0:
                return default
            return c["mpg"][i - 1] if key[0] == "mpg" else c["r36"][i - 1]
        return super().get(key, default)


def _cum(cur: pl.DataFrame) -> dict:
    out = {}
    for (pid,), g in cur.sort("game_date").group_by(["player_id"]):
        m, r = g["minutes"].to_numpy().astype(float), g["reb"].to_numpy().astype(float)
        cm, cr = np.cumsum(m), np.cumsum(r)
        out[pid] = {"d": g["game_date"].to_list(), "mpg": cm / np.arange(1, len(m) + 1),
                    "r36": cr / np.clip(cm, 1, None) * 36}
    return out


def _sim_stats(a: dict, seed: int) -> dict:
    spots.RNG = np.random.default_rng(seed)
    s = spots.simulate(a, N_SIM)
    out = {"mu_min": float(s["minutes"].mean())}
    for st, rs in RUNGS.items():
        out[f"mu_{st}"] = float(s[st].mean())
        for r in rs:
            out[f"p_{st}{r}"] = float((s[st] >= r).mean())
    pr = s["pts"] + s["reb"]
    for r in PR:
        out[f"p_pr{r}"] = float((pr >= r).mean())
    return out


def run_season(season: str, configs: dict) -> pl.DataFrame:
    spots.SEASON = season  # _season_weights / THIS_SEASON_ONLY read it at call time
    pg = pl.read_parquet(config.DATA_PROCESSED / "player_games.parquet")
    trk = load_tracking()
    prev = str(int(season) - 1)
    gt = spots._game_table(pg, trk, {}, season=season)
    gt_last = spots._game_table(pg, trk, {}, season=prev)
    trk_last = trk.filter(pl.col("season_id") == prev)
    ca, cr = spots._conversions(trk.filter(pl.col("season_id") < season))
    grp = dict(player_groups().iter_rows())
    cur = pg.filter(pl.col("season_id") == season)
    last_ppg = {}
    for sid in (str(int(season) - 2), prev):
        s = pg.filter(pl.col("season_id") == sid).group_by("player_id").agg(pl.col("pts").mean(), pl.len())
        last_ppg.update(dict(s.filter(pl.col("len") >= 20).select("player_id", "pts").iter_rows()))
    names = dict(pg.select("player_id", "player_name").unique("player_id").iter_rows())
    id_name = AsAt({**names, **{("grp", p): v for p, v in grp.items()}}, _cum(cur))
    mp = cur.group_by("player_id", "team").agg(pl.col("minutes").mean().alias("mpg"), pl.len().alias("gp")).filter(pl.col("gp") >= 2)
    wide = defaultdict(set)
    for p, t in mp.filter(pl.col("mpg") >= spots.LINEUP_MPG).select("player_id", "team").iter_rows():
        wide[t].add(p)
    rows, skipped = [], 0
    for (pid, team), g in gt.group_by(["player_id", "team"], maintain_order=True):
        if last_ppg.get(pid, 0) >= spots.STAR_PPG:
            continue
        g = g.sort("game_date")
        last = trk_last.filter(pl.col("player_id") == pid)
        gl = gt_last.filter(pl.col("player_id") == pid, pl.col("team") == team)
        mins = g["minutes"].to_numpy()
        for i in range(2, g.height):
            t = g.row(i, named=True)
            if not t["absent"] or t["minutes"] <= 0 or float(np.mean(mins[max(0, i - 5):i])) < spots.PRICE_MPG:
                continue
            gi = g.head(i)
            id_name.day = t["game_date"]
            tonight_out = set(t["absent"])
            t_in = wide[team] - set(t["absent_wide"]) - {pid}
            res = {}
            for cname, (mult, exp) in configs.items():
                spots.THIS_SEASON_MIN_MULT, spots.LAST_ROLE_EXP = mult, exp
                a = spots.analyse(pid, names.get(pid, ""), team, t["opponent"], gi, last, tonight_out, {}, id_name,
                                  ca.get(pid, 0.55), cr.get(pid, 0.55), {}, None, gl, {}, grp.get(pid, "W"), t_in, None, None)
                if a is None or not a["key_new"]:
                    break
                res[cname] = a
            spots.THIS_SEASON_MIN_MULT, spots.LAST_ROLE_EXP = 1.0, 0.0
            if len(res) != len(configs):
                continue
            a0 = res["base"]
            smp = a0["sample"]
            n_this = int((smp["season_id"] == season).sum()) if smp is not None else 0
            n_last = int((smp["season_id"] != season).sum()) if smp is not None else 0
            la = [set(x) for x in gl["absent"].to_list()] if gl.height else []
            lb = gl.filter(pl.Series([not (a0["key_new"] & x) for x in la], dtype=pl.Boolean)) if gl.height else gl
            last_base = float(lb["min_reg"].mean()) if lb.height >= 5 else None
            row = {"season": season, "game_date": t["game_date"], "pid": pid, "name": names.get(pid, ""), "team": team,
                   "grp": grp.get(pid, "W"), "base_min": a0["base_min"], "n_this": n_this, "n_last": n_last,
                   "n_comp": a0["n_comp"], "path": "sample" if smp is not None and smp.height else "estimate",
                   "last_base": last_base, "min": float(t["minutes"]), "min_reg": float(t["min_reg"]),
                   "pts": float(t["pts"]), "reb": float(t["reb"]), "ast": float(t["ast"])}
            seed = (int(pid) * 100_003 + t["game_date"].toordinal()) % 2**32
            if not all(np.isfinite(v) and v < 5 for a in res.values() for v in a["rate"].values()):
                skipped += 1  # degenerate per-minute rate (matching games with ~0 minutes)
                continue
            for cname, a in res.items():
                row[f"{cname}|proj_min"] = a["proj_min"]
                row[f"{cname}|min_sd"] = a["min_sd"]
                for k, v in _sim_stats(a, seed).items():
                    row[f"{cname}|{k}"] = v
            rows.append(row)
    print(f"{season}: {len(rows):,} events ({skipped} skipped: degenerate rates)", flush=True)
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- scoring
def pois_dev(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    mu = np.clip(mu, 1e-6, None)
    return 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0) - (y - mu))


def rung_cols(df: pl.DataFrame, c: str) -> list[str]:
    return [x.split("|")[1] for x in df.columns if x.startswith(f"{c}|p_")]


def long_rungs(df: pl.DataFrame, c: str) -> tuple[np.ndarray, np.ndarray]:
    """(p, hit) over every rung of every event, for config c."""
    ps, hs = [], []
    for k in rung_cols(df, c):
        st, r = k[2:], None
        for s in ("pts", "reb", "ast", "pr"):
            if st.startswith(s):
                r = float(st[len(s):])
                y = (df["pts"] + df["reb"]).to_numpy() if s == "pr" else df[s].to_numpy()
                break
        ps.append(df[f"{c}|{k}"].to_numpy())
        hs.append((y >= r).astype(float))
    return np.concatenate(ps), np.concatenate(hs)


def metrics(df: pl.DataFrame, c: str) -> dict:
    eps = 1e-3
    e = df["min_reg"].to_numpy() - df[f"{c}|proj_min"].to_numpy()
    out = {"min_mae": float(np.abs(e).mean()), "min_rmse": float(np.sqrt((e ** 2).mean())), "min_bias": float(e.mean())}
    for st in ("pts", "reb", "ast"):
        out[f"dev_{st}"] = float(pois_dev(df[st].to_numpy(), df[f"{c}|mu_{st}"].to_numpy()).mean())
    p, h = long_rungs(df, c)
    p = np.clip(p, eps, 1 - eps)
    out["rung_ll"] = float(-(h * np.log(p) + (1 - h) * np.log(1 - p)).mean())
    out["rung_brier"] = float(((p - h) ** 2).mean())
    return out


def per_event_loss(df: pl.DataFrame, c: str) -> dict[str, np.ndarray]:
    """Per-event losses (rows of df) for paired bootstrap."""
    eps = 1e-3
    e = df["min_reg"].to_numpy() - df[f"{c}|proj_min"].to_numpy()
    out = {"min_ae": np.abs(e), "min_se": e ** 2}
    for st in ("pts", "reb", "ast"):
        out[f"dev_{st}"] = pois_dev(df[st].to_numpy(), df[f"{c}|mu_{st}"].to_numpy())
    ll = np.zeros(df.height)
    ks = rung_cols(df, c)
    for k in ks:
        st = next(s for s in ("pts", "reb", "ast", "pr") if k[2:].startswith(s))
        r = float(k[2 + len(st):])
        y = (df["pts"] + df["reb"]).to_numpy() if st == "pr" else df[st].to_numpy()
        h = (y >= r).astype(float)
        p = np.clip(df[f"{c}|{k}"].to_numpy(), eps, 1 - eps)
        ll += -(h * np.log(p) + (1 - h) * np.log(1 - p))
    out["rung_ll"] = ll / len(ks)
    return out


def paired_boot(df: pl.DataFrame, c: str, ref: str = "base", n: int = 2000, seed: int = 0) -> dict:
    """Mean difference (c - ref) per event and a 90% CI, resampling players (clusters)."""
    lc, lr = per_event_loss(df, c), per_event_loss(df, ref)
    pids = df["pid"].to_numpy()
    uniq, inv = np.unique(pids, return_inverse=True)
    rng = np.random.default_rng(seed)
    out = {}
    for k in lc:
        d = lc[k] - lr[k]
        s_d = np.bincount(inv, weights=d, minlength=len(uniq))
        s_n = np.bincount(inv, minlength=len(uniq)).astype(float)
        bs = []
        for _ in range(n):
            ix = rng.integers(0, len(uniq), len(uniq))
            bs.append(s_d[ix].sum() / s_n[ix].sum())
        if k == "min_se":  # report RMSE difference
            continue
        out[k] = (float(d.mean()), float(np.percentile(bs, 5)), float(np.percentile(bs, 95)))
    return out


def calib_table(df: pl.DataFrame, c: str) -> pl.DataFrame:
    p, h = long_rungs(df, c)
    b = np.minimum((p * 10).astype(int), 9)
    return (pl.DataFrame({"bin": b, "p": p, "h": h}).group_by("bin")
            .agg(pl.len().alias("n"), pl.col("p").mean().round(3).alias("pred"), pl.col("h").mean().round(3).alias("obs"))
            .sort("bin"))


def load_all() -> pl.DataFrame:
    fs = [config.DATA_PROCESSED / f"audit_min_{s}.parquet" for s in SEASONS]
    df = pl.concat([pl.read_parquet(f) for f in fs if f.exists()], how="diagonal_relaxed")
    ratio = (df["base_min"] / df["last_base"]).fill_null(1.0)
    return df.with_columns(
        ratio.alias("role_ratio"),
        pl.when(pl.col("n_this") > 0).then(pl.lit("this-season matches")).when(pl.col("n_last") > 0)
        .then(pl.lit("last-season only")).when(pl.col("path") == "sample").then(pl.lit("this-season matches"))
        .otherwise(pl.lit("no matches (estimate)")).alias("matches"),
        pl.when(pl.col("last_base").is_null()).then(pl.lit("n/a")).when(ratio < 0.9).then(pl.lit("shrunk <0.9"))
        .when(ratio > 1.1).then(pl.lit("grew >1.1")).otherwise(pl.lit("flat")).alias("role"),
        pl.col("game_date").dt.strftime("%Y-%m").alias("month"),
    )


def report() -> None:
    df = load_all()
    cfgs = sorted({c.split("|")[0] for c in df.columns if "|" in c}, key=list(CONFIGS).index)
    pl.Config.set_tbl_rows(200)
    pl.Config.set_tbl_cols(30)
    pl.Config.set_tbl_width_chars(250)
    print("events by season / matches:")
    print(df.group_by("season", "matches").len().sort("season", "matches"))
    for scope, d in (("all", df), ("sample path, this-season matches", df.filter(pl.col("n_this") > 0)),
                     ("last-season matches in sample", df.filter(pl.col("n_last") > 0))):
        print(f"\n== {scope}")
        for s in SEASONS:
            ds = d.filter(pl.col("season") == s)
            if not ds.height:
                continue
            rows = [{"config": c, "n": ds.height, **{k: round(v, 4) for k, v in metrics(ds, c).items()}} for c in cfgs]
            print(s)
            print(pl.DataFrame(rows))
    # paired bootstrap on holdout and on tune, per config vs base
    for scope, d in (("A on events with this-season matches", df.filter(pl.col("n_this") > 0)),
                     ("B on events with last-season matches", df.filter(pl.col("n_last") > 0)),
                     ("all events", df)):
        print(f"\n== bootstrap (c - base, mean per event, 90% CI, player clusters): {scope}")
        for s in (*SEASONS, "holdout"):
            ds = d.filter(pl.col("season").is_in(["22025", "22026"])) if s == "holdout" else d.filter(pl.col("season") == s)
            if ds.height < 30:
                continue
            for c in cfgs:
                if c == "base":
                    continue
                b = paired_boot(ds, c)
                print(f"{s} n={ds.height} {c}: " + "  ".join(f"{k} {m:+.4f} [{lo:+.4f},{hi:+.4f}]" for k, (m, lo, hi) in b.items()))
    print("\n== subgroups (holdout 2025-26 + 2026-27): min MAE, rung log loss, base vs configs")
    ho = df.filter(pl.col("season").is_in(["22025", "22026"]))
    for by in ("matches", "role", "grp", "season"):
        rows = []
        for (k,), d in ho.group_by([by]):
            r = {by: k, "n": d.height}
            for c in cfgs:
                m = metrics(d, c)
                r[f"{c} mae"] = round(m["min_mae"], 3)
                r[f"{c} bias"] = round(m["min_bias"], 2)
                r[f"{c} ll"] = round(m["rung_ll"], 5)
            rows.append(r)
        print(pl.DataFrame(rows).sort(by))
    print("\n== by month (all seasons), min MAE diff vs base and rung ll diff")
    rows = []
    for (k,), d in df.group_by(["month"]):
        r = {"month": k, "n": d.height}
        mb = metrics(d, "base")
        for c in cfgs:
            if c == "base":
                continue
            m = metrics(d, c)
            r[f"{c} dMAE"] = round(m["min_mae"] - mb["min_mae"], 3)
            r[f"{c} dLL"] = round(1e3 * (m["rung_ll"] - mb["rung_ll"]), 2)
        rows.append(r)
    print(pl.DataFrame(rows).sort("month"))
    print("\n== calibration (holdout), base vs best configs")
    for c in cfgs:
        print(c)
        print(calib_table(ho, c).transpose(include_header=True))


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "run":
        seasons = sys.argv[2:] or list(SEASONS)
        cfg = {k: v for k, v in CONFIGS.items() if v[0] is not None}
        if len(sys.argv) > 2 and sys.argv[2] == "--ab":  # add the tuned combination: --ab MULT EXP seasons...
            cfg["AB"] = (float(sys.argv[3]), float(sys.argv[4]))
            seasons = sys.argv[5:] or list(SEASONS)
        os.environ.setdefault("POLARS_MAX_THREADS", "2")
        with ProcessPoolExecutor(len(seasons)) as ex:
            for s, df in zip(seasons, ex.map(run_season, seasons, [cfg] * len(seasons))):
                df.write_parquet(config.DATA_PROCESSED / f"audit_min_{s}.parquet")
    else:
        report()


if __name__ == "__main__":
    main()
