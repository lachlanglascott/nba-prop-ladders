"""The Lachy slate: the user's own selection style, player-agnostic, as rules.

    uv run python -m nba_ladders.lachy --date 2026-11-25      # -> docs/slates/<date>-lachy.{md,html}

Profile from bets/bet_log.csv (20 situations, 26 Oct - 24 Nov 2026; 18 W / 7 L graded):
  - who: role players, not stars (median 9 ppg, 24.5 mpg before the bet), rebounders (median 8.4 reb/36);
    bigs 9, wings/forwards 6, guards 5
  - why: a role change from a teammate's absence (13), a new starter / backup big with the starter out (3),
    a soft matchup (3); the market still on his old role ("bench prices once named starting")
  - shape: 2-leg SGMs at moderate rungs, $4-15 (median ~$7.50): P+R for bigs and wings (10/5, 10/6, 10/8, 15/10),
    R+A for playmaking forwards (7/5, 8/6, 7/7), P/R/A triples (8/3/3, 15/5/5, Lendeborg 20/7/3): shown for everyone
Profile check (thresholds below): 19 of the 20 past situations pass (LaRavia's matchup bet doesn't). The rules
below select those situations from the engine's own projections (spots.build with KEEP_SIM). Prices are
builder estimates from the AU-median legs: compare with the real SGM quote ("take at"). Honest p = market combo
(legs' de-vigged chances x the model's correlation) moved 0.15 toward the model, the same as the card.
"""

import argparse
from datetime import date
from itertools import product

import numpy as np
import polars as pl

from nba_ladders import config, spots
from nba_ladders.absences import player_groups

STAR_PPG = 19.0  # Lendeborg 18.7, Black 17.1 were bets
MIN_RANGE = (5.0, 35.0)  # his normal minutes (Kenrich Williams ~7 before his role)
REB36_MIN, RA36_MIN = 7.0, 9.5  # a rebounder, or all-round (reb + ast per 36: Martin 9.8, Edgecombe 10.1, Proctor 10.5)
GAIN_MIN = 3.0  # projected minutes over normal for a role change
EST_RANGE = (4.0, 15.0)
PR_RUNGS = {"pts": (8, 10, 12, 15), "reb": (4, 5, 6, 7, 8, 10)}
RA_RUNGS = {"reb": (4, 5, 6, 7, 8), "ast": (3, 4, 5, 6, 7)}
PRA_RUNGS = {"pts": (8, 10, 12, 15, 18, 20), "reb": (3, 4, 5, 6, 7, 8, 10), "ast": (3, 4, 5, 6, 7)}  # P/R/A triples
AST_MIN_LEG = 3  # user, 25 Nov: no assist leg under 3, and only for players who create (Castle yes, Diabaté/Walker no)
AST_RELEVANT = (3.0, 4.5)  # projected assists, or assists per 36, at or above these
PRA_WINDOW = (0.75, 1.3)  # each leg within this share of his projected mean (Proctor 8/3/3 $7.50, Fears 15/5/5 $15)
STAKE_U = 0.25  # hand-style bets: small, and one stake per game


def profile(pg: pl.DataFrame, pid: int, day: date) -> dict:
    p = pg.filter(pl.col("player_id") == pid, pl.col("game_date") < day, pl.col("minutes") > 0).sort("game_date")
    s = p.filter(pl.col("season_id") == spots.SEASON)
    d = s if s.height >= 3 else p.tail(20)
    m = float(d["minutes"].sum()) or 1.0
    return {"ppg": float(d["pts"].mean()) if d.height else 0.0, "mpg": float(d["minutes"].mean()) if d.height else 0.0,
            "reb36": 36 * float(d["reb"].sum()) / m, "ast36": 36 * float(d["ast"].sum()) / m, "games": d.height}


def triggers(a: dict, grp: dict) -> tuple[float, list[str]]:
    """Score the situation the way the user picks them; returns (score, reasons). No role trigger = 0."""
    kinds = {x["kind"] for x in a["sits"]}
    gain = a["proj_min"] - a["base_min"]
    me = grp.get(a["pid"], "W")
    score, why = 0.0, []
    if "role" in kinds and gain >= GAIN_MIN:
        score += 3 + (1 if a.get("n_comp", 0) == 0 else 0)
        why.append(f"role change {gain:+.1f} min" + (" (first game without them)" if a.get("n_comp", 0) == 0 else ""))
    big_out = [m for m in a.get("key_new", set()) if grp.get(m) == "B"]
    if me == "B" and big_out:
        score += 3
        why.append("backup big: starting big out")
    if any(x.get("news") and x["kind"] == "role" for x in a["sits"]):
        score += 2
        why.append("starting tonight (news)")
    if not score:
        return 0.0, []
    f_reb = (a.get("opp_f") or {}).get("reb", 1.0)
    if f_reb >= 1.05:
        score += 1
        why.append(f"soft on {me} rebounds ({f_reb:.2f})")
    return score, why


def ast_relevant(prof: dict, means: dict) -> bool:
    return means.get("ast", 0.0) >= AST_RELEVANT[0] or prof["ast36"] >= AST_RELEVANT[1]


def shapes(prof: dict, me: str, means: dict | None = None) -> list[tuple]:
    means = means or {}
    out = [(("pts", p), ("reb", r)) for p, r in product(*PR_RUNGS.values())]
    if ast_relevant(prof, means):
        out += [(("reb", r), ("ast", x)) for r, x in product(*RA_RUNGS.values()) if x >= AST_MIN_LEG]
        out += pra_shapes(means)
    return out


def pra_shapes(means: dict) -> list[tuple]:
    """P/R/A triples with every leg at a moderate rung for him: within PRA_WINDOW of his projection on each leg
    (keeps 10/8/2 for a big and 8/3/3 for a guard, drops 20/3/2-style shapes)."""
    def ok(stat, k):
        m = means.get(stat)
        return m is None or PRA_WINDOW[0] * m <= k <= max(PRA_WINDOW[1] * m, 2)
    return [(("pts", p), ("reb", r), ("ast", x)) for p, r, x in product(*PRA_RUNGS.values())
            if x >= AST_MIN_LEG and ok("pts", p) and ok("reb", r) and ok("ast", x)]


def price_shape(a: dict, legs: tuple) -> dict | None:
    mk, books = a["mk_books"]
    med = books.get("au_median", {})
    px = [med.get((s, k)) for s, k in legs]
    if any(p is None for p in px) or any((s, k) not in mk for s, k in legs):
        return None
    est = spots.builder_factor(px, {s for s, _ in legs}) * float(np.prod(px))
    if not (EST_RANGE[0] <= est <= EST_RANGE[1]):
        return None
    sim = a["sim"]
    p_joint = spots._p(sim, legs)
    p_ind = float(np.prod([spots._p(sim, [leg]) for leg in legs])) or 1e-9
    m_combo = min(float(np.prod([mk[leg] for leg in legs])) * p_joint / p_ind, 0.95)
    honest = m_combo + spots.CONF_FLAT * (p_joint - m_combo)
    return {"legs": legs, "est": est, "p_model": p_joint, "p_mkt": m_combo, "p": honest, "ev": est * honest - 1,
            "take_at": 1.05 / honest if honest > 0 else None}


def label(legs: tuple) -> str:
    return "/".join(f"{k}{s[0]}" for s, k in legs)


def lachy(day: date) -> list[dict]:
    spots.KEEP_SIM = True
    res = spots.build(day)
    pg = pl.read_parquet(config.DATA_PROCESSED / "player_games.parquet")
    grp = dict(player_groups().iter_rows())
    out = []
    for a in res.get("kept", []):
        if a.get("own_p", 0) >= 0.3 or not a.get("sim"):
            continue
        prof = profile(pg, a["pid"], day)
        if prof["ppg"] >= STAR_PPG or not (MIN_RANGE[0] <= a["base_min"] <= MIN_RANGE[1]):
            continue
        if prof["reb36"] < REB36_MIN and prof["reb36"] + prof["ast36"] < RA36_MIN:
            continue
        score, why = triggers(a, grp)
        if not score:
            continue
        me = grp.get(a["pid"], "W")
        means = {k: float(np.mean(a["sim"][k])) for k in ("pts", "reb", "ast")}
        priced = [x for x in (price_shape(a, lg) for lg in shapes(prof, me, means)) if x and x["p"] >= 0.08]
        if not priced:
            continue
        priced.sort(key=lambda x: -x["ev"])
        top = priced[:3]
        pra = next((x for x in priced if len(x["legs"]) == 3), None)
        if pra is not None and pra not in top:
            top = priced[:2] + [pra]  # always show his best P/R/A
        out.append({"name": a["name"], "team": a["team"], "opp": a["opp"], "grp": me, "score": score, "why": why,
                    "prof": prof, "base_min": a["base_min"], "proj_min": a["proj_min"],
                    "p10_90": (float(np.percentile(a["sim"]["minutes"], 10)), float(np.percentile(a["sim"]["minutes"], 90))),
                    "means": means, "shapes": top,
                    "spread": a.get("spread"), "rank": score + (a["proj_min"] - a["base_min"]) / 3 + 5 * priced[0]["ev"]})
    out.sort(key=lambda x: -x["rank"])
    spots.KEEP_SIM = False
    return out, res


def render_md(day: date, rows: list[dict], res: dict) -> str:
    intro = (f"Injury report {res.get('report_time')} · odds snapshot {res.get('snapshot')}. Your own selection style as rules "
             f"(src/nba_ladders/lachy.py): role players (under {STAR_PPG:.0f} ppg, {MIN_RANGE[0]:.0f}-{MIN_RANGE[1]:.0f} normal minutes) who "
             f"rebound ({REB36_MIN:.0f}+ reb/36, or {RA36_MIN}+ reb+ast/36), with a role trigger tonight (teammate out and +{GAIN_MIN:.0f} min, "
             "backup big with the starting big out, or named starting), priced as 2-3 leg SGMs at moderate rungs "
             f"(${EST_RANGE[0]:.0f}-{EST_RANGE[1]:.0f}). **Prices are builder estimates after the news: the edge is getting a quote at or "
             "above 'take at', usually before the book moves.** Honest p = market moved 0.15 toward the model. Stake small "
             f"({STAKE_U}u each, one game at a time).")
    L = [f"# Lachy slate: {day} (US Eastern)", "", intro, ""]
    if not rows:
        L.append("_No situations match tonight (re-run after the 5 PM ET report)._")
        return "\n".join(L)
    games = {}
    for r in rows:
        games.setdefault(tuple(sorted((r["team"], r["opp"]))), []).append(r["name"])
    L += ["| # | Player | Why | Profile | Projection | Best shapes (est. price · honest chance · EV · take at) |", "|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        p = r["prof"]
        sh = "<br>".join(f"**{label(s['legs'])}** ${s['est']:.2f} · {s['p']:.0%} · EV {s['ev']:+.0%} · ≥ ${s['take_at']:.2f}" for s in r["shapes"])
        same = [n for n in games[tuple(sorted((r["team"], r["opp"])))] if n != r["name"]]
        L.append(f"| {i} | **{r['name']}** ({r['team']} vs {r['opp']}, {r['grp']}) | {'; '.join(r['why'])}"
                 + (f" · same game as {', '.join(same)}" if same else "") + f" | {p['ppg']:.1f} ppg · {p['reb36']:.1f} reb/36 · "
                 f"{p['ast36']:.1f} ast/36 · {r['base_min']:.0f} mpg | {r['proj_min']:.0f} min ({r['p10_90'][0]:.0f}–{r['p10_90'][1]:.0f}) · "
                 f"{r['means']['pts']:.1f}p / {r['means']['reb']:.1f}r / {r['means']['ast']:.1f}a | {sh} |")
    return "\n".join(L)


def render_html(md_rows: list[dict], day: date, res: dict) -> str:
    def esc(s):
        return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    css = (":root{--bg:#f5f6f3;--card:#fff;--ink:#1b1e23;--muted:#646b76;--line:#e1e4e8;--accent:#1f6f8b;--good:#18794e;--bad:#b42318}"
           "@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#121418;--card:#1c1f25;--ink:#e8eaed;--muted:#9aa2ad;--line:#2d323a;--accent:#7cc4dd;--good:#5fd39a;--bad:#ff8a80;color-scheme:dark}}"
           ":root[data-theme=dark]{--bg:#121418;--card:#1c1f25;--ink:#e8eaed;--muted:#9aa2ad;--line:#2d323a;--accent:#7cc4dd;--good:#5fd39a;--bad:#ff8a80;color-scheme:dark}"
           "body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;"
           "padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}"
           "main{max-width:1000px;margin:0 auto;padding-block:26px 60px}h1{font-size:26px;margin:0}.sub{color:var(--muted);max-width:75ch}"
           ".card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin:12px 0;display:grid;gap:6px}"
           ".name{font-weight:700;font-size:17px}.meta{color:var(--muted);font-size:13.5px}.why{font-size:14px}"
           "table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left}"
           "th{font-size:12px;color:var(--muted)}td.n{text-align:right;font-variant-numeric:tabular-nums}.pos{color:var(--good)}.neg{color:var(--bad)}"
           ".wrap{overflow-x:auto}")
    head = (f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>Lachy Slate {day}</title><style>{css}</style><body><main>")
    sub = (f"<h1>Lachy slate · {day}</h1><p class=sub>Your selection style as rules: role players who rebound, with a role trigger "
           "tonight, as 2–3 leg SGMs at moderate rungs. Prices are builder estimates after the news: the edge is a quote at or "
           f"above <b>take at</b>, usually before the book moves. Stake small ({STAKE_U}u each). Report {esc(res.get('report_time'))}.</p>")
    H = [head, sub]
    if not md_rows:
        H.append("<p>No situations match tonight. Re-run after the 5 PM ET report.</p>")
    for i, r in enumerate(md_rows, 1):
        p = r["prof"]
        H.append(f"<div class=card><div class=name>{i}. {esc(r['name'])} <span class=meta>{esc(r['team'])} vs {esc(r['opp'])} · {esc(r['grp'])}</span></div>"
                 f"<div class=why>{esc('; '.join(r['why']))}</div>"
                 f"<div class=meta>{p['ppg']:.1f} ppg · {p['reb36']:.1f} reb/36 · {p['ast36']:.1f} ast/36 · normal {r['base_min']:.0f} min → "
                 f"projected {r['proj_min']:.0f} ({r['p10_90'][0]:.0f}–{r['p10_90'][1]:.0f}) · {r['means']['pts']:.1f}p / {r['means']['reb']:.1f}r / {r['means']['ast']:.1f}a</div>"
                 "<div class=wrap><table><tr><th>Shape</th><th class=n>Est. price</th><th class=n>Honest chance</th><th class=n>EV</th><th class=n>Take at</th></tr>"
                 + "".join(f"<tr><td><b>{label(s['legs'])}</b></td><td class=n>${s['est']:.2f}</td><td class=n>{s['p']:.0%}</td>"
                           f"<td class='n {'pos' if s['ev'] > 0 else 'neg'}'>{s['ev']:+.0%}</td><td class=n>${s['take_at']:.2f}</td></tr>" for s in r["shapes"])
                 + "</table></div></div>")
    H.append("<p class=meta>Personal model, public data. Analysis, not financial advice · Gambling Help 1800 858 858</p></main></body></html>")
    return "".join(H)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=date.fromisoformat, required=True)
    a = ap.parse_args()
    rows, res = lachy(a.date)
    out = config.ROOT / "docs" / "slates" / f"{a.date}-lachy.md"
    out.write_text(render_md(a.date, rows, res))
    out.with_suffix(".html").write_text(render_html(rows, a.date, res))
    print(render_md(a.date, rows, res)[:4000])
    print(f"wrote {out} and .html")


if __name__ == "__main__":
    main()
