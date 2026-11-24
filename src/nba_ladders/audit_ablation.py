"""Feature Eliminator: remove one group of model inputs at a time and score out of sample (audit only).

    uv run python -m nba_ladders.audit_ablation run --season 22024 --part 0 --nparts 2   # replay -> data/processed/audit_ablation/
    uv run python -m nba_ladders.audit_ablation report                                   # tables for docs/audits/feature_eliminator.md

Replays the real spots.analyse() + spots.simulate() as-at for every 2024-25 / 2025-26 player-game of a candidate
(played, 12+ mpg over his last 5, not a star), with each input group removed in turn, on the same random numbers.
Nothing in src/nba_ladders/spots.py is changed: groups are removed through analyse()'s own inputs (usage_fn=None,
opp_f={}, shot={}, substituted columns) or by post-processing its output (minutes, rates), see VARIANTS.

As-at: his games this season before the game (current team), last season's games, usage / opponent / shot-profile
tables from earlier games only, conversions refreshed monthly from earlier tracking. Same as the sibling audits:
who sat comes from the box score (a stand-in for the injury report) and the rotation lists use full-season mpg
(identical for every variant). No historical spreads exist for 2024-26, so simulate() runs with spread=None.

Scored on (1) stat outcomes: Poisson deviance of the simulated means (pts, reb, ast, 3PM), minutes MAE; and
(2) Sportsbet rungs (data/processed/market_backtest.parquet): log loss of the honest blend
p = p_mkt + 0.15 (p_model - p_mkt), log loss of a cross-season fitted logistic blend, and ROI at the offered price
of singles the live rules would list (EV >= 4%, $2.50-$10, reb/ast 4+).
"""

import argparse
import bisect
import functools
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from nba_ladders import config, shot_profile, spots
from nba_ladders.absences import player_groups
from nba_ladders.luck import load as load_tracking

OUT_DIR = config.DATA_PROCESSED / "audit_ablation"
ALL_SEASONS = ("22024", "22025", "22026")
SEASONS = ("22024", "22025")  # Sportsbet rungs exist for these; 22026 (to date, with spreads) is a stat-only check
N_SIM = 4000
CONF = 0.15  # spots.CONF_FLAT
STATS = ("pts", "reb", "ast", "3pm")
RUNG_STATS = ("pts", "reb", "ast", "pts+reb")

# variant -> what is removed. "call" = analyse() inputs; "post" = applied to analyse()'s output.
VARIANTS = {
    "full": {},
    "-lineup_min": {"post": {"lineup_min"}},  # minutes = his last-10 min_reg mean (no matching games / role / freed)
    "-freed": {"post": {"freed"}},  # no game yet without them: normal-lineup minutes, no freed-minutes estimate
    "-lineup_rate": {"post": {"lineup_rate"}},  # per-minute volume from all his games (+ last season), not matching ones
    "-usage": {"call": {"usage"}},  # usage.py multipliers off
    "-conversion": {"call": {"conversion"}},  # raw ast / reb per minute instead of potentials x career conversion
    "-opp_pos": {"call": {"opp_pos"}},  # angle H factors (and de-opponenting of matching games) off
    "-shot": {"call": {"shot"}},  # angle K shot profile off (3PA and pts factor)
    "-opp_bigs": {"post": {"opp_bigs"}},  # opponent key bigs out multiplier off
    "-min_reg": {"call": {"min_reg"}},  # history minutes not de-blowouted (raw minutes)
    "-status": {"post": {"status"}},  # own injury-status minutes cut off (2025-26 listings only)
    "-anchor": {"post": {"anchor"}},  # rung p = simulation only (no 40% own hit-rate anchor)
    "-spread": {"post": {"spread"}},  # blowout minutes from tonight's spread off (spreads exist from Nov 2026 only)
    "naive": {"call": {"usage", "conversion", "opp_pos", "shot", "min_reg"},
              "post": {"lineup_min", "lineup_rate", "opp_bigs", "status", "anchor", "spread"}},
}


# ---------------------------------------------------------------- as-at helpers
class AsAt(dict):
    """id_name with mpg / r36 from games before the current date (season to date, all teams)."""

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
        out[pid] = {"d": g["game_date"].to_list(), "mpg": cm / np.arange(1, len(m) + 1), "r36": cr / np.clip(cm, 1, None) * 36}
    return out


def _no_fetch() -> None:
    """Shot-profile snapshots from the cache only (no network in the replay)."""
    src = shot_profile.src
    if getattr(src.get, "_audit", False):
        return
    orig = src.get

    @functools.wraps(orig)
    def get(*a, **k):
        k["allow_fetch"] = False
        return orig(*a, **k)
    get._audit = True
    src.get = get


def _conv_frames(df: pl.DataFrame) -> pl.DataFrame:
    """-conversion: the 'volume' columns become the counts themselves (with ca = cr = 1 the rate is raw per minute)."""
    # same games as the tracking columns (null where tracking is missing, e.g. DNPs), so only the stat changes
    return df.with_columns(pl.when(pl.col("potential_ast").is_not_null()).then(pl.col("ast").cast(pl.Float64)).alias("potential_ast"),
                           pl.when(pl.col("reb_chances").is_not_null()).then(pl.col("reb").cast(pl.Float64)).alias("reb_chances"))


def _raw_min(df: pl.DataFrame | None) -> pl.DataFrame | None:
    return None if df is None else df.with_columns(pl.col("minutes").cast(pl.Float64).alias("min_reg"))


# ---------------------------------------------------------------- post-hoc removals (mirror analyse's formulas)
def _per36(df: pl.DataFrame, col: str) -> float | None:
    d = df.drop_nulls(col)
    return float(d[col].sum() / d["minutes"].sum() * 36) if d.height and d["minutes"].sum() > 0 else None


def _blend(df: pl.DataFrame, col: str, prior: float | None) -> float | None:
    v, n = _per36(df, col), df.drop_nulls(col).height
    if v is None:
        return prior
    return v if prior is None else (v * n + prior * 3) / (n + 3)


def compose_rates(a: dict, g: pl.DataFrame, last: pl.DataFrame, um: dict | None, shot: dict,
                  pot36: float | None = None, rc36: float | None = None) -> dict:
    """analyse()'s rate block with per-minute volume from all his games (no matching-game sample). With pot36 /
    rc36 given, those are used instead (self-check: reproduces analyse's ast / reb rates)."""
    ca, cr, opp_f, ow = a["ca"], a["cr"], a["opp_f"], a["opp_w"]
    lp = (lambda c: _per36(last, c) if last.height >= 10 else None)
    if pot36 is None:
        pot36, rc36, pts36 = (_blend(g, c, lp(c)) for c in ("potential_ast", "reb_chances", "pts"))
        if um is not None:
            pot36, rc36, pts36 = (None if x is None else x * um[s] for x, s in ((pot36, "ast"), (rc36, "reb"), (pts36, "pts")))
        pot36 = pot36 if pot36 is not None else float(g["ast"].sum() / g["minutes"].sum() * 36) / max(ca, 0.3)
        rc36 = rc36 if rc36 is not None else float(g["reb"].sum() / g["minutes"].sum() * 36) / max(cr, 0.3)
        pts36 = pts36 if pts36 is not None else float(g["pts"].sum() / g["minutes"].sum() * 36)
    else:
        pts36 = None
    rate = {"ast": pot36 * ca / 36 * opp_f.get("ast", 1.0) ** ow["ast"], "reb": rc36 * cr / 36 * opp_f.get("reb", 1.0) ** ow["reb"]}
    if pts36 is not None:
        rate["pts"] = pts36 / 36 * opp_f.get("pts", 1.0) ** ow["pts"] * shot.get("fpts", 1.0) ** spots.PROFILE_PTS_W
        t36 = float(g["fg3a"].sum() / max(g["minutes"].sum(), 1) * 36)
        if last.height >= 10:
            t36 = (t36 * g.height + float(last["fg3a"].sum() / max(last["minutes"].sum(), 1) * 36) * 3) / (g.height + 3)
        if um is not None:
            t36 *= um["pts"]
        rate["fg3a"] = t36 / 36 * shot.get("f3", 1.0)
    return rate


def post(a: dict, ctx: dict, off: set) -> dict:
    """A copy of analyse()'s output with post-hoc groups removed, plus opponent-bigs and own-status (as build())."""
    a = {**a, "rate": dict(a["rate"])}
    if "spread" in off:
        a["spread"] = None
    g = ctx["g_used"]
    if "lineup_rate" in off:
        a["rate"] = compose_rates(a, g, ctx["last_used"], ctx["um"], ctx["shot_used"])
    if "lineup_min" in off:
        a["proj_min"] = float(g["min_reg"].tail(10).mean())
        a["min_sd"] = max(4.0, float(g.tail(8)["min_reg"].std() or 0.0))
    elif "freed" in off and a["why_sample"].startswith("no game yet with this lineup"):
        a["proj_min"] = a["base_min"]
    if "opp_bigs" not in off and ctx["grp"] == "B" and ctx["f_big"] > 1.0:
        a["rate"]["pts"] *= ctx["f_big"]
        a["rate"]["reb"] *= ctx["f_big"]
    if "status" not in off and ctx["cut"]:
        a["proj_min"] -= ctx["cut"]
    return a


# ---------------------------------------------------------------- rung probabilities (vectorised spots._p / anchored)
def sim_p(sim: dict, stat: np.ndarray, k: np.ndarray) -> np.ndarray:
    out = np.empty(len(k))
    for s in np.unique(stat):
        arr = np.sort(sum(sim[x] for x in s.split("+")))
        ix = stat == s
        out[ix] = 1 - np.searchsorted(arr, k[ix], side="left") / len(arr)
    return out


def _hist_rate(hist: pl.DataFrame, season: str, stat: np.ndarray, k: np.ndarray) -> np.ndarray:
    """spots.hit_rate for single-stat (or summed) rungs: this season counts double. NaN if no history."""
    if hist is None or hist.is_empty():
        return np.full(len(k), np.nan)
    cur = (hist["season_id"] == season).to_numpy()
    w = np.where(cur, 2.0, 1.0)
    out = np.empty(len(k))
    for s in np.unique(stat):
        v = sum(hist[x].to_numpy().astype(float) for x in s.split("+"))
        ix = np.flatnonzero(stat == s)
        out[ix] = [(w * (v >= kk)).sum() / w.sum() for kk in k[ix]]
    return out


def anchored_p(a: dict, ps: np.ndarray, hr: np.ndarray, stat: np.ndarray, k: np.ndarray) -> np.ndarray:
    """spots.anchored for single-stat rungs, vectorised. hr = his hit rates (same for every variant)."""
    w_h = spots.HIST_W
    if any(x["kind"] == "role" for x in a["sits"]):
        s = a.get("sample")
        if s is not None and s.height >= 3:
            tab, tonight, w = a.get("opp_tab", {}), a.get("opp_f", {}), a.get("opp_w", spots.OPP_W["W"])
            lw = s["lw"].to_numpy() if "lw" in s.columns else np.ones(s.height)
            opps = s["opponent"].to_list()
            out = np.empty(len(k))
            for st in np.unique(stat):
                tot = np.zeros(s.height)
                for x in st.split("+"):
                    game_f = np.array([tab.get(o, {}).get(x, 1.0) for o in opps])
                    tot += s[x].to_numpy() * (tonight.get(x, 1.0) / game_f) ** w.get(x, 1.0)
                ix = np.flatnonzero(stat == st)
                rate = np.array([((tot >= kk - 0.5) * lw).sum() / lw.sum() for kk in k[ix]])
                out[ix] = (1 - w_h) * ps[ix] + w_h * rate
            return out
        return ps
    return np.where(np.isnan(hr), ps, (1 - w_h) * ps + w_h * np.nan_to_num(hr))


# ---------------------------------------------------------------- the replay
def _status_cuts(season: str) -> dict:
    """{(team, player_key, date): minutes cut} from the 2025-26 injury reports (players listed who then played)."""
    p = config.DATA_PROCESSED / f"status_outcomes_{season}.parquet"
    if not p.exists():
        return {}
    s = pl.read_parquet(p).filter(pl.col("played"))
    out = {}
    for t, k, st, rs, d in s.select("team", "player_key", "status", "reason", "game_date").iter_rows():
        c = spots.own_status_cut(st or "", rs or "")
        if c:
            out[(t, k, d)] = c
    return out


def run(season: str, part: int, nparts: int, check: int = 30, pids: set | None = None, debug=None) -> pl.DataFrame:
    """Replay one part of a season. pids: only these players; debug(env, built): called per player-game."""
    from nba_ladders import usage
    from nba_ladders.opp_position import STATS as H_STATS
    from nba_ladders.opp_position import player_games as h_player_games
    from nba_ladders.opp_position import table as h_table
    from nba_ladders.sources.injury_report import player_key

    _no_fetch()
    spots.SEASON = season  # _season_weights / hit_rate / THIS_SEASON_ONLY / _conversions read it at call time
    pg = pl.read_parquet(config.DATA_PROCESSED / "player_games.parquet")
    trk = load_tracking()
    prev = str(int(season) - 1)
    gt = spots._game_table(pg, trk, {}, season=season)
    gt_last = spots._game_table(pg, trk, {}, season=prev)
    trk_last = trk.filter(pl.col("season_id") == prev)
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
    opp_bigs_pool = defaultdict(set)  # team -> its bigs (any mpg; 24+ checked as at the day)
    for p, t in mp.select("player_id", "team").iter_rows():
        if grp.get(p, "W") == "B":
            opp_bigs_pool[t].add(p)
    absent_by = {(t, gid): set(a) for t, gid, a in gt.select("team", "game_id", "absent").unique(["team", "game_id"]).iter_rows()}
    cuts = _status_cuts(season)
    mk = pl.read_parquet(config.DATA_PROCESSED / "market_backtest.parquet").filter(pl.col("stat").is_in(list(RUNG_STATS)))
    rungs = {k: d for k, d in mk.group_by(["player_id", "game_date"])}
    h_pg = h_player_games()
    conv_cache, h_cache, spread_cache = {}, {}, {}

    def spread_for(day: date, team: str):
        if season < "22026":
            return None
        if day not in spread_cache:
            spread_cache[day] = spots._spreads(day)
        return spread_cache[day].get(team)

    def conv(day: date):
        key = (day.year, day.month)
        if key not in conv_cache:
            conv_cache[key] = spots._conversions(trk.filter(pl.col("game_date") < date(day.year, day.month, 1)))
        return conv_cache[key]

    def opp_h(day: date) -> dict:
        if day not in h_cache:
            t = h_table(day, season_id=season, pg=h_pg).unique(["opponent", "grp"])
            h_cache[day] = {(r["opponent"], r["grp"]): {s: r[f"f_grp_{s}"] for s in H_STATS} for r in t.iter_rows(named=True)}
        return h_cache[day]

    groups = [k for i, k in enumerate(sorted(gt.select("player_id", "team").unique().iter_rows())) if i % nparts == part
              and (pids is None or k[0] in pids)]
    by_key = {k: d for k, d in gt.group_by(["player_id", "team"])}
    rows, rung_rows, skipped, n_checked = [], [], [], 0
    for gi_, (pid, team) in enumerate(groups):
        if last_ppg.get(pid, 0) >= spots.STAR_PPG:
            continue
        g_all = by_key[(pid, team)].sort("game_date")
        last = trk_last.filter(pl.col("player_id") == pid)
        gl = gt_last.filter(pl.col("player_id") == pid, pl.col("team") == team)
        last_c = _conv_frames(last)
        gl_r = _raw_min(gl) if gl.height else gl
        mins = g_all["minutes"].to_numpy()
        gme = grp.get(pid, "W")
        for i in range(2, g_all.height):
            t = g_all.row(i, named=True)
            if t["minutes"] <= 0 or float(np.mean(mins[max(0, i - 5):i])) < spots.PRICE_MPG:
                continue
            day, opp = t["game_date"], t["opponent"]
            gi = g_all.head(i)
            id_name.day = day
            tonight_out = set(t["absent"])
            t_in = wide[team] - set(t["absent_wide"]) - {pid}
            ca_d, cr_d = conv(day)
            ca, cr = ca_d.get(pid, 0.55), cr_d.get(pid, 0.55)
            hh = opp_h(day)
            opp_f = hh.get((opp, gme), {})
            opp_tab = {o: f for (o, gg), f in hh.items() if gg == gme}
            shot = shot_profile.for_game(pid, opp, day)
            ures_box = {}

            def usage_fn(p, out, _day=day, _box=ures_box):
                if "r" not in _box:
                    _box["r"] = usage.tonight(p, set(out), _day)
                return _box["r"]
            n_big = sum(1 for m in absent_by.get((opp, t["game_id"]), set()) & opp_bigs_pool[opp]
                        if id_name.get(("mpg", m), 0.0) >= spots.OPP_BIG_MPG)
            f_big = spots.opp_bigs_factor(n_big)
            cut = cuts.get((team, player_key(names.get(pid, "")), day), 0.0)

            env = {"pid": pid, "name": names.get(pid, ""), "team": team, "opp": opp, "g": gi, "gl": gl, "gl_r": gl_r,
                   "last": last, "last_c": last_c, "ca": ca, "cr": cr, "shot": shot, "usage_fn": usage_fn, "out": tonight_out,
                   "id_name": id_name, "opp_f": opp_f, "opp_tab": opp_tab, "spread": spread_for(day, team), "grp": gme,
                   "t_in": t_in, "f_big": f_big, "cut": cut, "box": ures_box, "day": day}
            call = functools.partial(_call, env)

            base, ctx0 = call(set())
            if base is None:
                continue
            used_usage = "r" in ures_box
            seed = (int(pid) * 100_003 + day.toordinal()) % 2**32
            rg = rungs.get((pid, day))
            if rg is not None:
                rst, rk = rg["stat"].to_numpy(), rg["threshold"].to_numpy().astype(float)
                hr = _hist_rate(base["hist"], season, rst, rk)
            row = {"season": season, "game_date": day, "game_id": t["game_id"], "pid": pid, "team": team, "grp": gme,
                   "min": float(t["minutes"]), "min_reg": float(t["min_reg"]), "pts": float(t["pts"]), "reb": float(t["reb"]),
                   "ast": float(t["ast"]), "3pm": float(t["fg3m"]), "key_new": len(base["key_new"]), "n_comp": base["n_comp"],
                   "fresh": bool(base["key_new"]) and base["n_comp"] == 0, "role": any(x["kind"] == "role" for x in base["sits"]),
                   "base_min": base["base_min"], "used_usage": used_usage, "n_opp_big": n_big, "cut": cut,
                   "shot_f3": shot.get("f3", 1.0), "shot_fpts": shot.get("fpts", 1.0)}
            calls = {frozenset(): (base, ctx0)}
            built = {}
            for vname, spec in VARIANTS.items():
                c_off = frozenset(spec.get("call", set()))
                p_off = set(spec.get("post", set()))
                if c_off == {"usage"} and not used_usage:
                    c_off = frozenset()  # identical inputs: no usage call happened
                if c_off not in calls:
                    calls[c_off] = call(set(c_off))
                a0, ctx = calls[c_off]
                built[vname] = (a0, ctx, p_off, post(a0, ctx, p_off))
            if debug is not None:
                debug(env, built)
            bad = [v for v, (*_, a) in built.items() if not all(np.isfinite(x) for x in a["rate"].values())]
            if bad:  # e.g. a matching sample of 0-minute games only: 0/0 rates (the live engine would crash too)
                skipped.append({"season": season, "game_date": day, "pid": pid, "variants": ",".join(bad)})
                continue
            r0 = len(rung_rows)
            for vname, (a0, ctx, p_off, a) in built.items():
                spots.RNG = np.random.default_rng(seed)
                sim = spots.simulate(a, N_SIM)
                row[f"{vname}|min"] = float(sim["minutes"].mean())
                for s in STATS:
                    row[f"{vname}|{s}"] = float(sim[s].mean())
                if rg is not None:
                    ps = sim_p(sim, rst, rk)
                    pa = ps if "anchor" in p_off else anchored_p(a, ps, hr, rst, rk)
                    if n_checked < check and vname == "full":  # self-check against the real spots.anchored
                        for j in range(min(len(rk), 6)):
                            ref = spots.anchored(a, sim, [(rst[j], int(rk[j]))])[0]
                            assert abs(ref - pa[j]) < 1e-9, (pid, day, rst[j], rk[j], ref, pa[j])
                        chk = compose_rates(a0, ctx["g_used"], ctx["last_used"], ctx["um"], ctx["shot_used"], a0["pot36"], a0["rc36"])
                        assert abs(chk["ast"] - a0["rate"]["ast"]) < 1e-12 and abs(chk["reb"] - a0["rate"]["reb"]) < 1e-12
                        n_checked += 1
                    for j in range(len(rk)):
                        if vname == "full":
                            rung_rows.append({"season": season, "game_date": day, "pid": pid, "stat": rst[j], "k": rk[j],
                                              "price": float(rg["price"][j]), "hit": bool(rg["hit"][j]),
                                              "key_new": row["key_new"], "fresh": row["fresh"], "role": row["role"],
                                              "grp": gme, "base_min": row["base_min"]})
                        rung_rows[r0 + j][f"{vname}|p"] = float(pa[j])
            rows.append(row)
        if gi_ % 50 == 0:
            print(f"{season} part {part}: {gi_}/{len(groups)} player-teams, {len(rows):,} games, {len(rung_rows):,} rungs", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_parquet(OUT_DIR / f"games_{season}_{part}.parquet")
    if rung_rows:
        pl.DataFrame(rung_rows, infer_schema_length=None).write_parquet(OUT_DIR / f"rungs_{season}_{part}.parquet")
    if skipped:
        pl.DataFrame(skipped).write_parquet(OUT_DIR / f"skipped_{season}_{part}.parquet")
    print(f"{season} part {part}: done, {df.height:,} games, {len(rung_rows):,} rungs, {len(skipped)} skipped (non-finite rates)", flush=True)
    return df


def _call(e: dict, off: set) -> tuple[dict | None, dict]:
    """spots.analyse() for one player-game with the 'call' groups in `off` removed from its inputs."""
    g_ = _raw_min(e["g"]) if "min_reg" in off else e["g"]
    gl_ = e["gl_r"] if "min_reg" in off else e["gl"]
    last_, ca_, cr_ = e["last"], e["ca"], e["cr"]
    if "conversion" in off:
        g_, last_, ca_, cr_ = _conv_frames(g_), e["last_c"], 1.0, 1.0
        gl_ = _conv_frames(gl_) if gl_.height else gl_
    shot_ = {} if "shot" in off else e["shot"]
    uf = None if "usage" in off else e["usage_fn"]
    opp_pos_off = "opp_pos" in off
    a = spots.analyse(e["pid"], e["name"], e["team"], e["opp"], g_, last_, e["out"], {}, e["id_name"], ca_, cr_,
                      {} if opp_pos_off else e["opp_f"], e["spread"], gl_ if gl_.height else None,
                      {} if opp_pos_off else e["opp_tab"], e["grp"], e["t_in"], uf, shot_)
    um = None
    if uf is not None and a is not None and (a["key_new"] - _est(a, g_)):
        um = (e["box"].get("r") or {}).get("mult")
    return a, {"g_used": g_, "last_used": last_, "shot_used": shot_, "grp": e["grp"], "f_big": e["f_big"], "cut": e["cut"], "um": um}


def _est(a: dict, g: pl.DataFrame) -> set:
    """Key absences already established (3+ straight games): analyse() leaves usage off for those."""
    sets = [set(x) for x in g["absent"].to_list()]
    return {m for m in a["key_new"] if spots._streak(sets, m) >= spots.ESTABLISHED}


# ---------------------------------------------------------------- scoring
def pois_dev(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    mu = np.clip(mu, 1e-6, None)
    return 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0) - (y - mu))


def logloss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _fit_logit(X: np.ndarray, y: np.ndarray, iters: int = 30) -> np.ndarray:
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        z = np.clip(X @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(X.shape[1])
        w = w + np.linalg.solve(H, X.T @ (y - p))
    return w


def p_market(price: np.ndarray) -> np.ndarray:
    return np.minimum(np.array([spots.market_ratio(x) for x in price]) / price, 0.99)


def boot_diff(loss_v: np.ndarray, loss_f: np.ndarray, clusters: np.ndarray, n: int = 2000, seed: int = 0):
    """Mean of (variant - full) with a 90% CI, resampling clusters (game days)."""
    d = loss_v - loss_f
    uniq, inv = np.unique(clusters, return_inverse=True)
    s_d, s_n = np.bincount(inv, weights=d), np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    b = []
    for _ in range(n):
        ix = rng.integers(0, len(uniq), len(uniq))
        b.append(s_d[ix].sum() / s_n[ix].sum())
    return float(d.mean()), float(np.percentile(b, 5)), float(np.percentile(b, 95))


def load(kind: str) -> pl.DataFrame:
    """All parts; a variant missing from a part (no effect there, e.g. -spread before Nov 2026) is copied from full."""
    fs = sorted(OUT_DIR.glob(f"{kind}_*.parquet"))
    parts = []
    for f in fs:
        d = pl.read_parquet(f)
        for v in VARIANTS:
            miss = [c for c in d.columns if c.startswith("full|") and c.replace("full|", f"{v}|") not in d.columns]
            d = d.with_columns(*[pl.col(c).alias(c.replace("full|", f"{v}|")) for c in miss])
        parts.append(d)
    return pl.concat(parts, how="diagonal_relaxed")


def _verdict(m: float, lo: float, hi: float, better_low: bool = True) -> str:
    """'helps' if removing the group makes the loss worse (CI above 0), 'hurts' if better (CI below 0)."""
    if lo > 0:
        return "helps" if better_low else "hurts"
    if hi < 0:
        return "hurts" if better_low else "helps"
    return "noise"


def stat_table(g: pl.DataFrame, label: str) -> pl.DataFrame:
    """Per variant: change in mean Poisson deviance (x1000 per player-game) per stat and in minutes MAE vs full."""
    clusters = g["game_date"].cast(pl.Utf8).to_numpy()
    out = []
    for v in VARIANTS:
        if v in ("full", "-anchor"):
            continue
        r = {"subset": label, "variant": v, "n": g.height}
        for s in (*STATS, "min"):
            y = g["min_reg" if s == "min" else s].to_numpy()
            if s == "min":
                lf, lv = np.abs(y - g["full|min"].to_numpy()), np.abs(y - g[f"{v}|min"].to_numpy())
            else:
                lf, lv = pois_dev(y, g[f"full|{s}"].to_numpy()), pois_dev(y, g[f"{v}|{s}"].to_numpy())
            m, lo, hi = boot_diff(lv, lf, clusters)
            sc = 1.0 if s == "min" else 1000.0
            r[f"d_{s}"] = round(m * sc, 2)
            r[f"ci_{s}"] = f"[{lo * sc:+.2f}, {hi * sc:+.2f}]"
            r[f"v_{s}"] = _verdict(m, lo, hi)
            for sea in ALL_SEASONS:
                gs = g.filter(pl.col("season") == sea)
                if gs.height:
                    ys = gs["min_reg" if s == "min" else s].to_numpy()
                    if s == "min":
                        dd = np.abs(ys - gs[f"{v}|min"].to_numpy()) - np.abs(ys - gs["full|min"].to_numpy())
                    else:
                        dd = pois_dev(ys, gs[f"{v}|{s}"].to_numpy()) - pois_dev(ys, gs[f"full|{s}"].to_numpy())
                    r[f"{s}_{sea}"] = round(float(dd.mean()) * sc, 2)
        out.append(r)
    return pl.DataFrame(out)


def rung_table(r: pl.DataFrame, label: str) -> pl.DataFrame:
    """Per variant on Sportsbet rungs: honest-blend log loss change, cross-season fitted-blend log loss change,
    model coefficient, and ROI of the singles the live rule lists."""
    y = r["hit"].to_numpy().astype(float)
    pm = p_market(r["price"].to_numpy())
    price = r["price"].to_numpy()
    clusters = r["game_date"].cast(pl.Utf8).to_numpy()
    sea = r["season"].to_numpy()
    single = (np.isin(r["stat"].to_numpy(), ["pts", "reb", "ast"]) & (price >= spots.SINGLE_RANGE[0]) & (price <= spots.SINGLE_RANGE[1])
              & ~((np.isin(r["stat"].to_numpy(), ["reb", "ast"])) & (r["k"].to_numpy() < spots.SINGLE_MIN_LINE)))
    ll_mkt = logloss(pm, y)

    def fitted(p):
        """Out-of-season logistic blend hit ~ logit(p_mkt) + logit(p_model): fit on one season, score the other."""
        X = np.column_stack([np.ones_like(y), _logit(pm), _logit(p)])
        out, coef = np.empty(len(y)), []
        for s in SEASONS:
            tr, te = sea != s, sea == s
            if tr.sum() < 100 or te.sum() == 0:
                tr = te  # one season only: in-sample
            w = _fit_logit(X[tr], y[tr])
            coef.append(w[2])
            out[te] = 1 / (1 + np.exp(-(X[te] @ w)))
        return out, float(np.mean(coef))

    base = {}
    for v in VARIANTS:
        p = r[f"{v}|p"].to_numpy()
        ph = pm + CONF * (p - pm)
        pf, coef = fitted(p)
        ev = price * ph - 1
        bet = single & (ev >= spots.MIN_EV)
        pnl = np.where(y > 0, price - 1, -1.0)
        base[v] = {"ll_h": logloss(ph, y), "ll_f": logloss(pf, y), "ll_m": logloss(p, y), "coef": coef, "bet": bet, "pnl": pnl}
    out = []
    f = base["full"]
    for v, b in base.items():
        m_h, lo_h, hi_h = boot_diff(b["ll_h"], f["ll_h"], clusters)
        m_f, lo_f, hi_f = boot_diff(b["ll_f"], f["ll_f"], clusters)
        bets = b["bet"]
        roi = float(b["pnl"][bets].mean()) if bets.any() else float("nan")
        # day-bootstrap ROI CI
        rng = np.random.default_rng(1)
        days = clusters[bets]
        pn = b["pnl"][bets]
        uniq, inv = np.unique(days, return_inverse=True)
        sd, sn = np.bincount(inv, weights=pn), np.bincount(inv).astype(float)
        bs = [sd[ix].sum() / sn[ix].sum() for ix in (rng.integers(0, len(uniq), len(uniq)) for _ in range(1000))] if len(uniq) else [np.nan]
        out.append({"subset": label, "variant": v, "rungs": len(y),
                    "ll_model_only": round(float(b["ll_m"].mean()), 5), "ll_market": round(float(ll_mkt.mean()), 5),
                    "d_ll_honest_x1e4": round(m_h * 1e4, 2), "ci_honest": f"[{lo_h * 1e4:+.2f}, {hi_h * 1e4:+.2f}]",
                    "d_ll_fitted_x1e4": round(m_f * 1e4, 2), "ci_fitted": f"[{lo_f * 1e4:+.2f}, {hi_f * 1e4:+.2f}]",
                    "v_fitted": _verdict(m_f, lo_f, hi_f), "model_coef": round(b["coef"], 3),
                    **{f"honest_{x}": round(float((b["ll_h"] - f["ll_h"])[sea == x].mean()) * 1e4, 2) for x in SEASONS if (sea == x).any()},
                    **{f"fitted_{x}": round(float((b["ll_f"] - f["ll_f"])[sea == x].mean()) * 1e4, 2) for x in SEASONS if (sea == x).any()},
                    "bets": int(bets.sum()), "roi": round(roi, 4),
                    "roi_ci90": f"[{np.nanpercentile(bs, 5):+.3f}, {np.nanpercentile(bs, 95):+.3f}]"})
    return pl.DataFrame(out)


def md(df: pl.DataFrame) -> str:
    """A polars frame as a markdown table."""
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in df.iter_rows()]
    return "\n".join(lines)


def _stat_md(t: pl.DataFrame) -> pl.DataFrame:
    return t.select("variant", *[pl.format("{} {}", pl.col(f"d_{s}"), pl.col(f"ci_{s}")).alias(s) for s in (*STATS, "min")])


def report() -> None:
    g, r = load("games"), load("rungs")
    print(f"{g.height:,} player-games ({g.group_by('season').len().sort('season').rows()}), {r.height:,} Sportsbet rungs")
    subsets = {"all": pl.lit(True), "key absence": pl.col("key_new") > 0, "fresh": pl.col("fresh"),
               "bigs": pl.col("grp") == "B"}
    for lab, cond in subsets.items():
        gs = g.filter(cond)
        print(f"\n### Stat outcomes: {lab} (n={gs.height:,})\nvariant - full: Poisson deviance x1000 per player-game "
              "[90% CI, game-day bootstrap]; min = minutes MAE change. Positive = removing the group makes it worse.\n")
        t = stat_table(gs, lab)
        print(md(_stat_md(t)))
        print("\nBy season (mean change):\n")
        print(md(t.select("variant", *[c for s in (*STATS, "min") for sea in ALL_SEASONS if (c := f"{s}_{sea}") in t.columns])))
    sub = {"all": pl.lit(True), "key absence": pl.col("key_new") > 0, "fresh": pl.col("fresh"),
           "role player, key absence (<24 min)": (pl.col("key_new") > 0) & (pl.col("base_min") < spots.FRESH_MPG)}
    for lab, cond in sub.items():
        rs = r.filter(cond)
        if rs.height < 500:
            continue
        print(f"\n### Sportsbet rungs: {lab} (n={rs.height:,}, {rs.select('pid', 'game_date').n_unique():,} player-games)\n"
              "d_ll x1e4 per rung, variant - full (positive = removing the group makes it worse)\n")
        print(md(rung_table(rs, lab).drop("subset", "rungs")))
    print("\n### Where each group acts (stat outcomes, that variant vs full)\n")
    acts = {"-usage": pl.col("used_usage"), "-opp_bigs": (pl.col("grp") == "B") & (pl.col("n_opp_big") > 0),
            "-status": pl.col("cut") > 0, "-freed": pl.col("fresh"), "-shot": (pl.col("shot_f3") - 1).abs() >= 0.05,
            "-spread": pl.col("season") == "22026"}
    rows = []
    for v, cond in acts.items():
        gs = g.filter(cond)
        if gs.height:
            t = _stat_md(stat_table(gs, v).filter(pl.col("variant") == v))
            rows.append(t.with_columns(pl.lit(gs.height).alias("n")))
    print(md(pl.concat(rows)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--season", default="22024")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None, help="output directory (default data/processed/audit_ablation)")
    a = ap.parse_args()
    global OUT_DIR
    OUT_DIR = a.out or OUT_DIR
    run(a.season, a.part, a.nparts) if a.cmd == "run" else report()


if __name__ == "__main__":
    main()
