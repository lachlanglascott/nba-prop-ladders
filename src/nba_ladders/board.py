"""Who might miss: the first section of the slate (docs/plans/2026-11-16-thesis-first-slate-design.md).

The engine already knows who's likely to sit before the report says so (B2B rest pattern, carry-forward
of missed games, Questionable status), but used it only for "if he sits" bets, which wait for the news.
By then the book has moved. The board puts each likely absence first, in plain words, with the
teammates who gain (his past games without him) and their EV *now*, blending "he sits" and "he plays":

    EV now = price x (P(sits) x p_if_out + (1 - P(sits)) x p_if_in) - 1

15 Nov: Risacher 10p/5r $9.50 before Kyrie and Aldama were ruled out on a B2B (the user's bet, not ours).
"""

import re

import polars as pl

from nba_ladders.with_without import with_without

BOARD_P = 0.25  # P(sits) worth a line on the board
BOARD_MPG = 20.0  # only absences that change a rotation
BEN_N = 4  # teammates listed per absence
BEN_MIN_UPLIFT = 1.5  # minutes gained (his games without him) to count as a beneficiary
BEN_MIN_GAMES = 2  # games without him, this season and last
BETS_PER_ABSENCE = 3
MIN_LIFT = 1.10  # his chance if the teammate sits / if he plays: below this the absence isn't the reason (Amen 21% vs 20%)
SOURCE_LABEL = {"b2b": "B2B rest pattern", "carry": "missed his last game", "report": "injury report",
                "news": "late news"}


def source(status: str, reason: str) -> str:
    """Where the P(sits) comes from: our prediction (b2b, carry) or the official report."""
    r = reason or ""
    if r.startswith("B2B rest"):
        return "b2b"
    if r.startswith("Carry-forward"):
        return "carry"
    if (status or "").startswith("Out (news)"):
        return "news"
    return "report"


def likely_absences(status: dict, team_now: dict, mpg: dict, teams: set, pid_name: dict,
                    min_p: float = BOARD_P, min_mpg: float = BOARD_MPG) -> list[dict]:
    """Rotation players with P(sits) >= min_p who aren't officially Out/Doubtful (those the book has priced).
    status: {pid: (status, p_sits, reason)} as built by spots.build. Biggest expected loss of minutes first."""
    out = []
    for pid, (st, p, reason) in status.items():
        team = team_now.get(pid)
        if team not in teams or mpg.get(pid, 0.0) < min_mpg or p < min_p:
            continue
        src = source(st, reason)
        if src == "report" and (st or "").startswith(("Out", "Doubtful")):
            continue
        out.append({"pid": pid, "player": pid_name.get(pid, str(pid)), "team": team, "p": p,
                    "mpg": mpg.get(pid, 0.0), "source": src, "status": st, "reason": reason or ""})
    return sorted(out, key=lambda r: -(r["p"] * r["mpg"]))


def beneficiaries(pg: pl.DataFrame, pid: int, team: str, team_now: dict, seasons: list[str],
                  n: int = BEN_N, min_uplift: float = BEN_MIN_UPLIFT, min_games: int = BEN_MIN_GAMES) -> list[dict]:
    """Teammates still on `team` whose minutes go up when `pid` sits: games-weighted with/without
    uplift over `seasons` (with_without.py), most minutes gained first."""
    sub = pg.filter(pl.col("team") == team, pl.col("season_id").is_in(seasons))
    if sub.is_empty():
        return []
    ww = with_without(sub, min_games_out=min_games).filter(pl.col("mate_id") == pid)
    if ww.is_empty():
        return []
    w = pl.col("games_mate_out")
    agg = ww.group_by("player_id", "player_name").agg(
        w.sum().alias("n_out"),
        *[((pl.col(f"{s}_uplift") * w).sum() / w.sum()).alias(f"d_{s}") for s in ("minutes", "pts", "reb", "ast")])
    keep = [p for p in agg["player_id"].to_list() if team_now.get(p) == team]
    return (agg.filter(pl.col("player_id").is_in(keep), pl.col("d_minutes") >= min_uplift)
            .sort("d_minutes", descending=True).head(n).to_dicts())


ROLE_STEADY_MIN = 4.0  # a "role read": the mate gains at least this many minutes in EVERY game without him
ROLE_STEADY_MEAN = 6.0  # ... and this many on average
ROLE_CONFOUND_MPG = 20.0  # other absentees worth naming as a confound


def role_read(pg: pl.DataFrame, pid: int, mate_id: int, team: str, season: str, mpg: dict,
              tonight_out: frozenset = frozenset()) -> dict:
    """This season, game by game: the mate's minutes when `pid` sat vs his normal, whether he gained in every
    game (steady), and which other rotation players were also out in those games (the confound).
    17 Nov: Poeltl 31/31/32/25 without Barnes (20 normally) with or without Quickley = a real read; Shead's
    16-assist games were also Quickley-out games, so not a Barnes read."""
    sub = pg.filter(pl.col("team") == team, pl.col("season_id") == season, pl.col("minutes") > 0)
    games = sub.select("game_id", "game_date").unique().sort("game_date")
    played = {p: set(sub.filter(pl.col("player_id") == p)["game_id"]) for p in sub["player_id"].unique()}
    out_games = [g for g in games["game_id"] if g not in played.get(pid, set())]
    mate = dict(sub.filter(pl.col("player_id") == mate_id).select("game_id", "minutes").iter_rows())
    mins = [mate[g] for g in out_games if g in mate]
    with_him = [m for g, m in mate.items() if g in played.get(pid, set())]
    base = round(sum(with_him) / len(with_him)) if with_him else None
    names = dict(sub.select("player_id", "player_name").unique().iter_rows())
    conf = []
    for p, m in mpg.items():
        if p in (pid, mate_id) or p in tonight_out or m < ROLE_CONFOUND_MPG or p not in played:
            continue
        k = sum(1 for g in out_games if g in mate and g not in played[p])
        if k:
            conf.append(f"{names.get(p, p)} also out in {k} of {len(mins)}")
    steady = (base is not None and len(mins) >= 2 and min(mins) - base >= ROLE_STEADY_MIN
              and sum(mins) / len(mins) - base >= ROLE_STEADY_MEAN)
    return {"mins": mins, "base": base, "steady": steady, "confound": "; ".join(conf)}


def blend_ev(price: float, p_out: float, p_in: float, p_sit: float) -> float:
    return price * (p_sit * p_out + (1 - p_sit) * p_in) - 1


def bets_now(ab: dict, base: dict, cond: list[dict], out_p: float) -> list[dict]:
    """His teammates' bets that exist because he sits, priced now. Below out_p the engine has him playing,
    so the 'if out' bets come from the conditional build and 'if in' from the base slate (else the market);
    at out_p or more the engine already has him out, and 'if in' is the market's honest chance."""
    if ab["p"] < out_p:
        c = next((c for c in cond if c["player"] == ab["player"] and c["team"] == ab["team"]), None)
        pairs = c["bets"] if c else []
    else:
        pairs = [(a, b) for a in base["spots"] + base.get("leans", []) if a["team"] == ab["team"]
                 and any(ab["player"] in x.get("text", "") for x in a["sits"]) for b in a["bets"]]
    have = {(a["name"], b["bet"]): b["p"] for a in base["spots"] + base.get("leans", []) for b in a["bets"]}
    out = []
    for a, b in pairs:
        if b.get("outlier") or b.get("alt"):
            continue
        p_in = have.get((a["name"], b["bet"]), b["p_mkt"]) if ab["p"] < out_p else b["p_mkt"]
        out.append({"name": a["name"], "bet": b["bet"], "kind": b["kind"], "book": b["book"], "price": b["price"],
                    "gate": b.get("h") == "gate",
                    "p_out": b["p"], "p_in": p_in, "ev_out": b["price"] * b["p"] - 1,
                    "ev_now": blend_ev(b["price"], b["p"], p_in, ab["p"])})
    best = {}
    for x in sorted(out, key=lambda x: -x["ev_now"]):
        best.setdefault(x["name"], x)  # one per teammate
    return list(best.values())[:BETS_PER_ABSENCE]


def build_board(base: dict, cond: list[dict], pg: pl.DataFrame, season: str, out_p: float,
                grp: dict | None = None) -> list[dict]:
    """Every likely absence tonight with who gains and what to bet now. A big out with a big among the
    gainers is the headline (the user's core skill: starting centre out -> his backup's P/R), so it goes first."""
    seasons = [season, str(int(season) - 1)]
    grp = grp or {}
    rows = []
    tonight_out = frozenset(p for p, v in base["status"].items() if v[1] >= 0.5)
    for ab in likely_absences(base["status"], base["team_now"], base["mpg"], base["teams"], base["pid_name"]):
        ab["gains"] = [g for g in beneficiaries(pg, ab["pid"], ab["team"], base["team_now"], seasons)
                       if g["player_id"] not in tonight_out]  # out tonight himself (17 Nov: Krejci for Avdija)
        for g in ab["gains"]:
            g["backup_big"] = grp.get(ab["pid"]) == "B" and grp.get(g["player_id"]) == "B"
            g.update(role_read(pg, ab["pid"], g["player_id"], ab["team"], season, base["mpg"],
                               tonight_out - {ab["pid"]}))
            g["if_only"] = ab["p"] < out_p  # only Questionable: a role read is an IF bet (Poeltl 17 Nov, Barnes played)
        ab["backup_big"] = any(g["backup_big"] for g in ab["gains"])
        ab["bets"] = bets_now(ab, base, cond, out_p)
        rows.append(ab)
    return sorted(rows, key=lambda r: not r["backup_big"])  # stable: otherwise biggest expected loss first


def _gain_line(g: dict) -> str:
    line = (f"{g['player_name']}{' (backup big)' if g.get('backup_big') else ''} {g['d_minutes']:+.1f} min ({g['d_pts']:+.1f}p {g['d_reb']:+.1f}r {g['d_ast']:+.1f}a, "
            f"{g['n_out']} games)")
    if g.get("mins"):
        flag = (" · **role read, IF only: wait for his status**" if g.get("if_only") else " · **role read**")
        line += (f"{flag if g.get('steady') else ''} · this season "
                 f"{'/'.join(str(m) for m in g['mins'])} min vs {g['base']} normally")
        if g.get("confound"):
            line += f" ({g['confound']})"
    return line


def tag(x: dict, min_ev: float) -> str:
    """bet now: the absence makes it a bet at today's price. price-led: good price even if he plays (16 Nov:
    Edgecombe 6+ ast 20% if Embiid sits vs 18% if he plays at $5.90): the absence isn't the edge, so not a board bet."""
    if x.get("gate"):
        return "passed (bad opposition spot, angle H)"
    if x["price"] * x["p_in"] - 1 >= min_ev:
        return "price-led"
    if x["p_out"] < MIN_LIFT * x["p_in"]:
        return "absence barely moves it"
    if x["ev_now"] >= min_ev:
        return "bet now"
    return "wait for news" if x["ev_out"] >= min_ev else "pass"


def _bet_line(x: dict, min_ev: float) -> str:
    t = tag(x, min_ev)
    tag_s = f"**{t}**" if t == "bet now" else t
    return (f"{x['name']} **{x['bet']}** ({x['book'].replace('_au', '')}) ${x['price']:.2f}: {x['p_out']:.0%} if he sits / "
            f"{x['p_in']:.0%} if he plays → EV now {x['ev_now']:+.0%} (if confirmed {x['ev_out']:+.0%}) · {tag_s}")


def render_md(board: list[dict], min_ev: float) -> list[str]:
    L = ["", "## Who might miss (before the books price it)", ""]
    if not board:
        return L + ["Nobody in a rotation is a real risk to sit beyond the official report.", ""]
    L.append("Predicted absences (B2B pattern, missed last game) are where the book is most likely behind. "
             "'Bet now' = positive EV at today's price, counting the chance he plays.")
    L.append("")
    for ab in board:
        L.append(f"- {'🔔 **Backup big** · ' if ab.get('backup_big') else ''}**{ab['player']}** ({ab['team']}, {ab['mpg']:.0f} mpg): **{ab['p']:.0%} to sit**, "
                 f"{SOURCE_LABEL[ab['source']]}. {ab['reason']}")
        if ab["gains"]:
            L.append("    - gains when he sits: " + "; ".join(_gain_line(g) for g in ab["gains"]))
        for x in ab["bets"]:
            L.append(f"    - {_bet_line(x, min_ev)}")
        if not ab["bets"]:
            L.append("    - no priced bet clears the bar yet (props may not be posted)")
    L.append("")
    return L


def render_html(board: list[dict], min_ev: float) -> list[str]:
    from html import escape as esc

    H = ['<h2>Who might miss (before the books price it)</h2>',
         ('<p class="note">Predicted absences (B2B pattern, missed last game) are where the book is most likely behind. '
          '<b>Bet now</b> = positive EV at today\'s price, counting the chance he plays.</p>')]
    if not board:
        return H + ['<p class="note">Nobody in a rotation is a real risk to sit beyond the official report.</p>']
    H.append('<div class="cond">')
    for ab in board:
        cls = "warn" if ab["source"] in ("b2b", "carry") else ""
        bb = '<span class="chip good">Backup big</span>' if ab.get("backup_big") else ""
        H.append(f'<div class="panel"><h3>{bb}{esc(ab["player"])} <span class="chip">{esc(ab["team"])} · {ab["mpg"]:.0f} min/g</span>'
                 f'<span class="chip {cls}">{ab["p"]:.0%} to sit · {SOURCE_LABEL[ab["source"]]}</span></h3>'
                 f'<p class="note">{esc(ab["reason"])}</p>')
        if ab["gains"]:
            H.append('<p><b>Gains when he sits:</b> ' + "; ".join(re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc(_gain_line(g))) for g in ab["gains"]) + "</p>")
        if ab["bets"]:
            H.append("<ul>" + "".join(f"<li>{esc(_bet_line(x, min_ev)).replace('**', '')}</li>" for x in ab["bets"]) + "</ul>")
        else:
            H.append('<p class="note">No priced bet clears the bar yet (props may not be posted).</p>')
        H.append("</div>")
    H.append("</div>")
    return H
