"""Confidence checker: calibration audit of saved, pre-event probabilities (read-only; changes nothing).

    uv run python -m nba_ladders.audit_calibration            # prints markdown tables (report appendix)

Datasets
- backtest: data/processed/market_backtest.parquet (Sportsbet ladder rungs 2024-25, 2025-26). p_model is the
  as-at simulator (data before the game day only); p_book = 1/price (NOT de-vigged: overs only, no pair to strip);
  p_mkt = 1/price x spots.market_ratio(price) (the live "market's real probability"; that table was fit on both
  backtest seasons, so on the backtest it is in-sample); honest = p_mkt + 0.15 (p_model - p_mkt) as live.
- live: data/processed/spots/<day>.parquet, graded by spots.grade_day (DNP / untriggered IF = void). Only
  days whose file was last written before that row's tip-off count as pre-event (file mtime vs odds-cache
  commence_time); the rest are reported as excluded.

Every correction is fit on 2024-25 only and scored on 2025-26 and live. Nothing is saved or applied.
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from nba_ladders import config
from nba_ladders.spots import CONF_FLAT, LIVE_FROM, MKT_PRICE, MKT_RATIO, grade_day

EPS = 1e-4
SPLIT = date(2025, 8, 1)
BUCKETS = [i / 10 for i in range(11)]  # 0-10 ... 90%+ (90-100 includes 1.0)
PRICE_BANDS = [1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 1e9]
SMALL_N, SMALL_GAMES = 100, 30  # flag a bucket with fewer rows / independent player-games than this
Z = 1.96


# ---------- metrics ----------

def _clip(p):
    return np.clip(np.asarray(p, float), EPS, 1 - EPS)


def logit(p):
    p = _clip(p)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p, float) - y) ** 2))


def log_loss(p, y) -> float:
    p = _clip(p)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def wilson(k: float, n: int) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    d = 1 + Z**2 / n
    c = (ph + Z**2 / (2 * n)) / d
    h = Z * np.sqrt(ph * (1 - ph) / n + Z**2 / (4 * n * n)) / d
    return (c - h, c + h)


def bucket_of(p) -> np.ndarray:
    return np.minimum((np.asarray(p, float) * 10).astype(int), 9)


def reliability(p, y, groups=None) -> pl.DataFrame:
    """Per 10-point bucket: n, independent player-games, mean predicted, actual, Wilson 95% CI, flag."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    b = bucket_of(p)
    rows = []
    for i in range(10):
        m = b == i
        n = int(m.sum())
        if n == 0:
            continue
        k = float(y[m].sum())
        lo, hi = wilson(k, n)
        mp, act = float(p[m].mean()), k / n
        ng = len(np.unique(groups[m])) if groups is not None else n
        if mp > hi:
            fl = "OVER (predicts too high)"
        elif mp < lo:
            fl = "UNDER (predicts too low)"
        else:
            fl = "ok"
        if n < SMALL_N or ng < SMALL_GAMES:
            fl += "; SMALL n"
        rows.append({"bucket": f"{i * 10}-{i * 10 + 10}%" if i < 9 else "90%+", "n": n, "player_games": ng,
                     "mean_pred": mp, "actual": act, "ci_lo": lo, "ci_hi": hi, "gap": act - mp, "flag": fl})
    return pl.DataFrame(rows)


def recal_slope(p, y) -> tuple[float, float]:
    """logit(hit) ~ a + b logit(p). b < 1: predictions too extreme (overconfident); b > 1: too timid."""
    x = logit(p)

    def nll(w):
        z = w[0] + w[1] * x
        return np.mean(np.logaddexp(0, z) - y * z)
    r = minimize(nll, [0.0, 1.0], method="BFGS")
    return float(r.x[0]), float(r.x[1])


def scores(preds: dict[str, np.ndarray], y, ref: str) -> pl.DataFrame:
    """Brier, log loss, Brier skill vs `ref` and vs the base-rate baseline (must be in preds as 'base_rate')."""
    out = []
    bref, bbase = brier(preds[ref], y), brier(preds["base_rate"], y)
    for k, p in preds.items():
        bs = brier(p, y)
        a, b = recal_slope(p, y) if k != "base_rate" else (np.nan, np.nan)
        out.append({"predictor": k, "n": len(y), "mean_pred": float(np.mean(p)), "actual": float(np.mean(y)),
                    "brier": bs, "log_loss": log_loss(p, y), f"BSS_vs_{ref}": 1 - bs / bref,
                    "BSS_vs_base": 1 - bs / bbase, "slope_b": b, "intercept_a": a})
    return pl.DataFrame(out)


def day_bootstrap_bss(p, q, y, days, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Brier skill of p vs q with a 90% CI resampling whole game days (rungs on one night are correlated)."""
    uniq, inv = np.unique(days, return_inverse=True)
    sp = np.bincount(inv, (p - y) ** 2)
    sq = np.bincount(inv, (q - y) ** 2)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        bs.append(1 - (w @ sp) / (w @ sq))
    return 1 - sp.sum() / sq.sum(), float(np.percentile(bs, 5)), float(np.percentile(bs, 95))


# ---------- data ----------

def market_ratio_fit(price, hit) -> np.ndarray:
    """Refit spots.MKT_RATIO (actual / implied by price) on a training set, at the same price knots."""
    lp, knots = np.log(price), np.log(MKT_PRICE)
    edges = np.concatenate([[-np.inf], (knots[1:] + knots[:-1]) / 2, [np.inf]])
    idx = np.digitize(lp, edges) - 1
    return np.array([hit[idx == i].mean() / (1 / price[idx == i]).mean() for i in range(len(knots))])


def p_market(price, ratio=MKT_RATIO) -> np.ndarray:
    return np.minimum(np.interp(np.log(price), np.log(MKT_PRICE), ratio) / price, 0.99)


def load_backtest() -> pl.DataFrame:
    df = pl.read_parquet(config.DATA_PROCESSED / "market_backtest.parquet")
    price = df["price"].to_numpy()
    pm = p_market(price)
    honest = pm + CONF_FLAT * (df["p_model"].to_numpy() - pm)
    return df.with_columns(
        pl.when(pl.col("game_date") < SPLIT).then(pl.lit("2024-25")).otherwise(pl.lit("2025-26")).alias("season"),
        pl.Series("p_mkt", pm), pl.Series("honest", honest),
        pl.col("hit").cast(pl.Float64).alias("y"),
        (pl.col("player_id").cast(pl.String) + "_" + pl.col("event_id")).alias("pg"))


def _tips() -> pl.DataFrame:
    """Tip-off (UTC) per ET game day and team, from the cached live odds."""
    from nba_ladders.market import TEAM_ABBR
    from nba_ladders.sources.odds_api import load_cached

    o = load_cached("live").select("commence_time", "home_team", "away_team").unique()
    o = o.with_columns(pl.col("commence_time").str.to_datetime(time_zone="UTC").alias("tip"))
    o = o.with_columns(pl.col("tip").dt.convert_time_zone("America/New_York").dt.date().alias("day"))
    rows = []
    for t, d, h, a in o.select("tip", "day", "home_team", "away_team").iter_rows():
        for team in (h, a):
            rows.append({"day": d, "team": TEAM_ABBR.get(team, team), "tip": t})
    return pl.DataFrame(rows).group_by("day", "team").agg(pl.col("tip").min())


def _stat(kind: str, bet: str) -> str:
    if kind == "SGM":
        return "SGM"
    return bet.split("+ ", 1)[1]


def load_live() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Graded live rows saved before their tip-off; and a per-day provenance table."""
    tips = _tips()
    played_to = pl.read_parquet(config.DATA_PROCESSED / "player_games.parquet")["game_date"].max()
    frames, prov = [], []
    for f in sorted((config.DATA_PROCESSED / "spots").glob("*.parquet")):
        d = date.fromisoformat(f.stem)
        mtime = datetime.fromtimestamp(f.stat().st_mtime, tz=UTC)
        t = tips.filter(pl.col("day") == d)
        first = t["tip"].min() if t.height else None
        info = {"day": d, "saved_utc": mtime.strftime("%m-%d %H:%M"),
                "first_tip_utc": first.strftime("%m-%d %H:%M") if first else "-", "rows": 0, "graded": 0,
                "pre_event": 0, "status": ""}
        g = pl.read_parquet(f)
        info["rows"] = g.height
        if d < LIVE_FROM:
            info["status"] = "replay (before LIVE_FROM)"
            prov.append(info)
            continue
        if d > played_to:
            info["status"] = "no results yet"
            prov.append(info)
            continue
        g = grade_day(d)
        if "if_sits" not in g.columns:
            g = g.with_columns(pl.lit(None, dtype=pl.String).alias("if_sits"))
        g = g.filter(pl.col("hit").is_not_null()).join(t, on="team", how="left")
        info["graded"] = g.height
        g = g.with_columns(pl.lit(mtime).alias("saved"))
        pre = g.filter(pl.col("tip").is_not_null() & (pl.col("saved") < pl.col("tip")))
        info["pre_event"] = pre.height
        info["status"] = ("all pre-event" if pre.height == g.height else
                          "saved after every tip: excluded" if pre.height == 0 else "partly after tip")
        prov.append(info)
        frames.append(pre.select("day", "player", "team", "kind", "bet", "book", "price", "p", "p_model", "p_mkt",
                                 "grade", "card", "if_sits", "hit"))
    live = pl.concat(frames, how="diagonal_relaxed")
    live = live.unique(["day", "player", "bet"], keep="first", maintain_order=True)  # same bet at 2 books counts once
    live = live.with_columns(
        pl.struct("kind", "bet").map_elements(lambda r: _stat(r["kind"], r["bet"]), return_dtype=pl.String).alias("stat"),
        pl.col("hit").cast(pl.Float64).alias("y"),
        (pl.col("player") + "_" + pl.col("day").cast(pl.String)).alias("pg"))
    return live, pl.DataFrame(prov)


# ---------- corrections (fit on train only) ----------

def platt_fit(p, y):
    return recal_slope(p, y)


def platt_apply(p, w):
    return sig(w[0] + w[1] * logit(p))


def pav_fit(p, y, n_bins: int = 200):
    """Isotonic (pool-adjacent-violators) on quantile bins of p; returns knots for interpolation."""
    order = np.argsort(p)
    ps, ys = p[order], y[order]
    chunks = np.array_split(np.arange(len(ps)), n_bins)
    x = np.array([ps[c].mean() for c in chunks])
    v = [ys[c].mean() for c in chunks]
    w = [len(c) for c in chunks]
    blocks = [[v[i], w[i], [i]] for i in range(len(v))]
    out = []
    for b in blocks:
        out.append(b)
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            b2, b1 = out.pop(), out.pop()
            tw = b1[1] + b2[1]
            out.append([(b1[0] * b1[1] + b2[0] * b2[1]) / tw, tw, b1[2] + b2[2]])
    fit = np.empty(len(v))
    for val, _, idx in out:
        fit[idx] = val
    return x, fit


def pav_apply(p, knots):
    return np.clip(np.interp(p, knots[0], knots[1]), EPS, 1 - EPS)


def blend2_fit(pb, pm, y):
    x = np.column_stack([np.ones_like(y), logit(pb), logit(pm)])

    def nll(w):
        z = x @ w
        return np.mean(np.logaddexp(0, z) - y * z)
    return minimize(nll, [0.0, 1.0, 0.0], method="BFGS").x


def blend2_apply(pb, pm, w):
    return sig(w[0] + w[1] * logit(pb) + w[2] * logit(pm))


C_GRID = np.round(np.arange(0, 0.51, 0.025), 3)


def best_conf(pmk, pmod, y, grid=C_GRID):
    ll = [(log_loss(pmk + c * (pmod - pmk), y), c) for c in grid]
    return min(ll)[1], ll


# ---------- report ----------

def md(df: pl.DataFrame, digits: int = 3) -> str:
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.iter_rows():
        cells = []
        for v in r:
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else f"{v:.{digits}f}" if abs(v) < 100 else f"{v:,.0f}")
            else:
                cells.append(f"{v:,}" if isinstance(v, int) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def price_band(price) -> np.ndarray:
    labels = np.array(["<1.50", "1.50-2", "2-3", "3-5", "5-10", "10+"])
    return labels[np.digitize(price, PRICE_BANDS[1:-1])]


def _base_rates(train: pl.DataFrame) -> dict:
    return dict(train.group_by("stat").agg(pl.col("y").mean()).iter_rows())


def run(out=sys.stdout) -> None:
    P = lambda *a: print(*a, file=out)
    bt = load_backtest()
    tr, te = bt.filter(pl.col("season") == "2024-25"), bt.filter(pl.col("season") == "2025-26")
    base = _base_rates(tr)
    all_base = float(tr["y"].mean())
    bt = bt.with_columns(pl.col("stat").replace_strict(base, default=all_base).alias("base_rate"),
                         pl.Series("band", price_band(bt["price"].to_numpy())))
    names = {"p_model": "raw model", "p_book": "book 1/price (vigged)", "p_mkt": "market (ratio-calibrated)",
             "honest": "honest (0.15 to model)"}

    P("## A. Backtest (Sportsbet rungs, 2024-26)\n")
    P(f"{bt.height:,} rungs, {bt['pg'].n_unique():,} player-games, {bt['game_date'].n_unique()} days. "
      f"Base rate per stat (2024-25, used as the naive baseline for both seasons): "
      + ", ".join(f"{k} {v:.3f}" for k, v in sorted(base.items())) + ".\n")
    P("### A1. Reliability by 10-point bucket (both seasons pooled)\n")
    for k, lab in names.items():
        P(f"**{lab}** (`{k}`)\n")
        P(md(reliability(bt[k].to_numpy(), bt["y"].to_numpy(), bt["pg"].to_numpy())))
        P("")
    P("### A2. Scores by season (BSS = Brier skill score, 1 - Brier / Brier_ref; slope b < 1 = too extreme)\n")
    for s in ("2024-25", "2025-26"):
        d = bt.filter(pl.col("season") == s)
        P(f"**{s}** (n={d.height:,})\n")
        P(md(scores({k: d[k].to_numpy() for k in [*names, "base_rate"]}, d["y"].to_numpy(), "p_mkt"), 4))
        P("")
    P("### A3. By stat (2025-26 = out-of-sample season for the base rate)\n")
    rows = []
    for s in sorted(bt["stat"].unique()):
        for season in ("2024-25", "2025-26"):
            d = bt.filter(pl.col("stat") == s, pl.col("season") == season)
            y = d["y"].to_numpy()
            r = {"stat": s, "season": season, "n": d.height, "actual": float(y.mean())}
            for k in names:
                r[f"mean_{k}"] = float(d[k].mean())
            for k in ("p_model", "p_book", "p_mkt", "honest", "base_rate"):
                r[f"brier_{k}"] = brier(d[k].to_numpy(), y)
            r["slope_model"] = recal_slope(d["p_model"].to_numpy(), y)[1]
            rows.append(r)
    P(md(pl.DataFrame(rows), 4))
    P("\nBy stat, reliability of the raw model (pooled seasons):\n")
    for s in sorted(bt["stat"].unique()):
        d = bt.filter(pl.col("stat") == s)
        P(f"*{s}*\n")
        P(md(reliability(d["p_model"].to_numpy(), d["y"].to_numpy(), d["pg"].to_numpy()).select(
            "bucket", "n", "mean_pred", "actual", "ci_lo", "ci_hi", "flag")))
        P("")
    P("### A4. By rung price band (pooled)\n")
    rows = []
    for b in ["<1.50", "1.50-2", "2-3", "3-5", "5-10", "10+"]:
        d = bt.filter(pl.col("band") == b)
        y = d["y"].to_numpy()
        lo, hi = wilson(y.sum(), len(y))
        rows.append({"price": b, "n": d.height, "actual": float(y.mean()), "ci_lo": lo, "ci_hi": hi,
                     **{f"mean_{k}": float(d[k].mean()) for k in names},
                     "brier_model": brier(d["p_model"].to_numpy(), y), "brier_mkt": brier(d["p_mkt"].to_numpy(), y),
                     "brier_honest": brier(d["honest"].to_numpy(), y)})
    P(md(pl.DataFrame(rows), 4))
    P("\n### A5. The rungs the live process would list (honest EV >= 4% at Sportsbet's price)\n")
    sel = bt.filter(pl.col("price") * pl.col("honest") - 1 >= 0.04)
    P(f"n={sel.height:,} ({sel['pg'].n_unique():,} player-games).\n")
    for k in ("p_model", "p_mkt", "honest"):
        P(f"**{names[k]}**\n")
        P(md(reliability(sel[k].to_numpy(), sel["y"].to_numpy(), sel["pg"].to_numpy())))
        P("")
    P(md(scores({k: sel[k].to_numpy() for k in [*names, "base_rate"]}, sel["y"].to_numpy(), "p_mkt"), 4))
    P("")

    # ---------- live ----------
    live, prov = load_live()
    live = live.with_columns(pl.col("stat").replace_strict(base, default=None).alias("base_rate"))
    own = dict(live.group_by("stat").agg(pl.col("y").mean()).iter_rows())  # in-sample fallback (3pm, SGM)
    live = live.with_columns(pl.coalesce("base_rate", pl.col("stat").replace_strict(own)).alias("base_rate"),
                             (1 / pl.col("price")).alias("p_book"))
    P("## B. Live slates (saved before tip-off)\n")
    P(md(prov))
    P(f"\n{live.height} graded pre-event bets ({live['pg'].n_unique()} player-days, "
      f"{live['day'].n_unique()} days); stat mix: "
      + ", ".join(f"{k} {v}" for k, v in sorted(live.group_by('stat').len().iter_rows())) + ".\n")
    lnames = {"p_model": "raw model (anchored)", "p_book": "bet price 1/price", "p_mkt": "market (AU median, ratio)",
              "p": "honest p"}
    for k, lab in lnames.items():
        P(f"**{lab}** (`{k}`)\n")
        P(md(reliability(live[k].to_numpy(), live["y"].to_numpy(), live["pg"].to_numpy())))
        P("")
    y = live["y"].to_numpy()
    P(md(scores({k: live[k].to_numpy() for k in [*lnames, "base_rate"]}, y, "p_mkt"), 4))
    P("\nLive by stat / kind:\n")
    rows = []
    for s in sorted(live["stat"].unique()):
        d = live.filter(pl.col("stat") == s)
        yy = d["y"].to_numpy()
        rows.append({"stat": s, "n": d.height, "hits": int(yy.sum()), "exp_model": float(d["p_model"].sum()),
                     "exp_mkt": float(d["p_mkt"].sum()), "exp_honest": float(d["p"].sum()),
                     "brier_model": brier(d["p_model"].to_numpy(), yy), "brier_mkt": brier(d["p_mkt"].to_numpy(), yy),
                     "brier_honest": brier(d["p"].to_numpy(), yy)})
    P(md(pl.DataFrame(rows), 3))
    P("\nLive by grade (card/IF/etc.):\n")
    rows = []
    for g in sorted(live["grade"].unique()):
        d = live.filter(pl.col("grade") == g)
        rows.append({"grade": g, "n": d.height, "hits": int(d["y"].sum()), "exp_model": float(d["p_model"].sum()),
                     "exp_mkt": float(d["p_mkt"].sum()), "exp_honest": float(d["p"].sum())})
    P(md(pl.DataFrame(rows), 1))
    P("")

    # ---------- corrections ----------
    P("## C. Candidate corrections: fit on 2024-25 only, scored on 2025-26 and live (nothing applied)\n")
    yt, ye = tr["y"].to_numpy(), te["y"].to_numpy()
    ratio_tr = market_ratio_fit(tr["price"].to_numpy(), yt)
    P("Market ratio refit on 2024-25 (vs the in-use table fit on both seasons): "
      + ", ".join(f"${a:.2f} {b:.3f}/{c:.3f}" for a, b, c in zip(MKT_PRICE, ratio_tr, MKT_RATIO)) + "\n")
    pmk_tr, pmk_te = p_market(tr["price"].to_numpy(), ratio_tr), p_market(te["price"].to_numpy(), ratio_tr)
    pm_tr, pm_te = tr["p_model"].to_numpy(), te["p_model"].to_numpy()
    pb_tr, pb_te = tr["p_book"].to_numpy(), te["p_book"].to_numpy()
    w_pl = platt_fit(pm_tr, yt)
    knots = pav_fit(pm_tr, yt)
    w_st = {s: platt_fit(pm_tr[tr["stat"].to_numpy() == s], yt[tr["stat"].to_numpy() == s]) for s in base}
    w_b2 = blend2_fit(pb_tr, pm_tr, yt)
    c_best, c_curve = best_conf(pmk_tr, pm_tr, yt)
    hon_tr = pmk_tr + CONF_FLAT * (pm_tr - pmk_tr)
    w_hon = platt_fit(hon_tr, yt)
    from nba_ladders import blend

    w_full = blend.fit(tr)
    luck = np.where(te["stat"].to_numpy() == "ast", te["luck_ast"].to_numpy(), te["luck_reb"].to_numpy())
    p_full = blend.predict(pb_te, pm_te, te["stat"].to_numpy(), luck >= 1.10, te["starter_out"].to_numpy(), w_full)
    st_te = te["stat"].to_numpy()
    p_st = np.empty_like(pm_te)
    for s, w in w_st.items():
        p_st[st_te == s] = platt_apply(pm_te[st_te == s], w)
    P(f"Fitted on 2024-25: Platt model a={w_pl[0]:.3f} b={w_pl[1]:.3f}; Platt honest a={w_hon[0]:.3f} "
      f"b={w_hon[1]:.3f}; 2-feature blend [1, logit book, logit model] = {np.round(w_b2, 3).tolist()}; "
      f"confidence minimising 2024-25 log loss = {c_best}; per-stat Platt "
      + ", ".join(f"{s} ({w[0]:.2f}, {w[1]:.2f})" for s, w in sorted(w_st.items())) + "\n")
    hon_te = pmk_te + CONF_FLAT * (pm_te - pmk_te)
    cand = {
        "C0 raw model": pm_te, "C0 book 1/price": pb_te, "C0 market (ratio 24-25)": pmk_te,
        "C0 market (ratio in use, in-sample)": te["p_mkt"].to_numpy(),
        "C0 honest c=0.15 (ratio 24-25)": hon_te,
        "C1 Platt(model)": platt_apply(pm_te, w_pl), "C2 Platt(model) per stat": p_st,
        "C3 isotonic(model)": pav_apply(pm_te, knots),
        f"C4 honest c={c_best} (fit 24-25)": pmk_te + c_best * (pm_te - pmk_te),
        "C5 Platt(honest)": platt_apply(hon_te, w_hon),
        "C6 blend logit(book)+logit(model)": blend2_apply(pb_te, pm_te, w_b2),
        "C7 blend.py design (fit 24-25; uses hindsight starter_out)": p_full,
    }
    rows = []
    days = te["game_date"].to_numpy()
    for k, p in cand.items():
        bss, lo, hi = day_bootstrap_bss(p, pmk_te, ye, days)
        rows.append({"candidate": k, "brier": brier(p, ye), "log_loss": log_loss(p, ye),
                     "BSS_vs_mkt": bss, "ci90_lo": lo, "ci90_hi": hi, "slope_b": recal_slope(p, ye)[1],
                     "max_bucket_gap": float(np.abs(reliability(p, ye)["gap"]).max())})
    P(f"**2025-26 (out of sample), n={len(ye):,}; BSS vs the 2024-25-ratio market, 90% CI by resampling game days**\n")
    P(md(pl.DataFrame(rows), 4))
    P("\nConfidence curve on 2024-25 (log loss by c): "
      + ", ".join(f"{c}: {v:.5f}" for v, c in c_curve[::2]) + "\n")
    te_curve = [(log_loss(pmk_te + c * (pm_te - pmk_te), ye), c) for _, c in c_curve]
    P("Same curve on 2025-26 (test): " + ", ".join(f"{c}: {v:.5f}" for v, c in te_curve[::2])
      + f"; best c on test = {min(te_curve)[1]}\n")
    P("Reliability of C1 Platt(model) on 2025-26:\n")
    P(md(reliability(platt_apply(pm_te, w_pl), ye, te["pg"].to_numpy())))
    P("\nReliability of C0 honest (c=0.15, 2024-25 ratio) on 2025-26:\n")
    P(md(reliability(hon_te, ye, te["pg"].to_numpy())))

    # selected-subset test: rungs a c=0.15 honest EV >= 4% would list, 2025-26
    m = te["price"].to_numpy() * hon_te - 1 >= 0.04
    rows = []
    for k in ("C0 raw model", "C0 market (ratio 24-25)", "C0 honest c=0.15 (ratio 24-25)", "C1 Platt(model)",
              f"C4 honest c={c_best} (fit 24-25)", "C5 Platt(honest)", "C6 blend logit(book)+logit(model)"):
        p = cand[k][m]
        rows.append({"candidate": k, "n": int(m.sum()), "mean_pred": float(p.mean()), "actual": float(ye[m].mean()),
                     "brier": brier(p, ye[m]), "log_loss": log_loss(p, ye[m])})
    P("\n**2025-26 rungs a c=0.15 honest EV >= 4% would list (selection bias test)**\n")
    P(md(pl.DataFrame(rows), 4))
    px, dm = te["price"].to_numpy()[m], days[m]
    bss, lo, hi = day_bootstrap_bss(hon_te[m], pmk_te[m], ye[m], dm)
    P(f"\nSelected rungs: avg price ${px.mean():.2f}, flat-stake ROI {np.mean(ye[m] * px - 1):+.3f}; honest vs market "
      f"Brier skill {bss:+.4f} (90% CI {lo:+.4f} to {hi:+.4f}, by game day)\n")

    # live
    lm, lmk, ly = live["p_model"].to_numpy(), live["p_mkt"].to_numpy(), live["y"].to_numpy()
    single = (live["kind"] == "single").to_numpy()
    rows = []
    lcand = {"raw model": lm, "market (in-use ratio)": lmk, "honest p (as saved)": live["p"].to_numpy(),
             "C1 Platt(model)": platt_apply(lm, w_pl), "C3 isotonic(model)": pav_apply(lm, knots),
             f"C4 honest c={c_best}": lmk + c_best * (lm - lmk), "C5 Platt(honest as saved)": platt_apply(live["p"].to_numpy(), w_hon),
             "c=0 (market only)": lmk, "c=0.10": lmk + 0.10 * (lm - lmk), "c=0.25": lmk + 0.25 * (lm - lmk)}
    for k, p in lcand.items():
        for lab, mm in (("all", np.ones_like(single)), ("singles", single)):
            rows.append({"candidate": k, "subset": lab, "n": int(mm.sum()), "exp_hits": float(p[mm].sum()),
                         "hits": int(ly[mm].sum()), "brier": brier(p[mm], ly[mm]), "log_loss": log_loss(p[mm], ly[mm])})
    P("\n**Live 2026-27 (pre-event rows only; corrections fit on 2024-25; SMALL SAMPLE)**\n")
    P(md(pl.DataFrame(rows), 4))


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if path:
        with path.open("w") as f:
            run(f)
        print(f"wrote {path}")
    else:
        run()


if __name__ == "__main__":
    main()
