"""Slate-wide game totals: do whole nights go over (or under) together?

    uv run python -m nba_ladders.slate_totals            # full report
    uv run python -m nba_ladders.slate_totals --min-games 5
    uv run python -m nba_ladders.slate_totals --refs     # referees + exact NBA Cup tags

Uses cached pre-tip totals (sources.odds_api.totals-backfill) and our box scores. For each game:
the latest pre-tip snapshot, median line across books, and each side's best and median price.
A night's all-over parlay = every game on the slate (pushes void that leg). Returns are per $1.
"""

import argparse
import json
import math
from datetime import date, datetime
from zoneinfo import ZoneInfo

import polars as pl

from nba_ladders import config
from nba_ladders.sources.odds_api import RAW_DIR, parse_totals

ET = ZoneInfo("America/New_York")
TEAM_ABBR = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN", "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE", "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET", "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "Los Angeles Clippers": "LAC", "LA Clippers": "LAC", "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA", "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK", "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR", "Utah Jazz": "UTA", "Washington Wizards": "WAS",
}
# NBA Cup knockout nights (regular-season games; the final doesn't count and isn't in the game log)
CUP_KO = {date(2024, 12, 10), date(2024, 12, 11), date(2024, 12, 14), date(2025, 12, 9), date(2025, 12, 10),
          date(2025, 12, 13)}


def load_lines() -> pl.DataFrame:
    """One row per game: US date, home/away abbr, median line, median/best price per side."""
    frames = [parse_totals(json.loads(p.read_text())) for p in sorted((RAW_DIR / "historical_totals").glob("*.json"))]
    df = pl.concat([f for f in frames if f.height]) if frames else pl.DataFrame()
    if not df.height:
        return df
    df = df.filter(pl.col("snapshot") < pl.col("commence_time"))
    df = df.with_columns(
        us_date=pl.col("commence_time").map_elements(
            lambda s: datetime.fromisoformat(s).astimezone(ET).date(), return_dtype=pl.Date),
        home=pl.col("home_team").replace_strict(TEAM_ABBR, default=None),
        away=pl.col("away_team").replace_strict(TEAM_ABBR, default=None))
    last = df.group_by("event_id").agg(pl.col("snapshot").max().alias("last"))
    df = df.join(last, on="event_id").filter(pl.col("snapshot") == pl.col("last"))
    line = df.filter(pl.col("side") == "Over").group_by("event_id").agg(
        pl.col("line").median().alias("line"), pl.col("line").mode().first().alias("mode_line"))
    # prices only from books quoting the most common line (otherwise prices aren't comparable)
    at = df.join(line, on="event_id", suffix="_m").filter((pl.col("line") - pl.col("mode_line")).abs() < 0.01)
    px = at.group_by("event_id", "side").agg(pl.col("price").median().alias("med"), pl.col("price").max().alias("best"))
    px = px.pivot(on="side", index="event_id", values=["med", "best"])
    base = df.group_by("event_id").agg(pl.col("us_date").first(), pl.col("home").first(), pl.col("away").first(),
                                       pl.col("commence_time").first())
    return base.join(line.select("event_id", pl.col("mode_line").alias("line")), on="event_id").join(px, on="event_id", how="left")


def game_results() -> pl.DataFrame:
    pg = pl.read_parquet(config.DATA_PROCESSED / "player_games.parquet")
    poss = (pl.col("fga") - pl.col("oreb") + pl.col("tov") + 0.44 * pl.col("fta"))
    t = pg.group_by("game_id", "game_date", "season_id", "team", "is_home").agg(
        pl.col("pts").sum(), poss.sum().alias("poss"), pl.col("minutes").sum().alias("tmin"), pl.col("fta").sum(),
        pl.col("pf").sum())
    h = t.filter(pl.col("is_home")).rename({"team": "home", "pts": "hpts", "poss": "hposs", "fta": "hfta", "pf": "hpf"})
    a = t.filter(~pl.col("is_home")).select("game_id", pl.col("team").alias("away"), pl.col("pts").alias("apts"),
                                            pl.col("poss").alias("aposs"), pl.col("fta").alias("afta"),
                                            pl.col("pf").alias("apf"))
    g = h.join(a, on="game_id").with_columns(
        total=pl.col("hpts") + pl.col("apts"), ot=pl.col("tmin") > 245,
        pace=(pl.col("hposs") + pl.col("aposs")) / 2 * 240 / pl.col("tmin").clip(lower_bound=240),
        fta=pl.col("hfta") + pl.col("afta"), pf=pl.col("hpf") + pl.col("apf"))
    return g.select("game_id", "game_date", "season_id", "home", "away", "total", "ot", "pace", "fta", "pf")


def games() -> pl.DataFrame:
    lines = load_lines()
    g = game_results().join(lines.rename({"us_date": "game_date"}), on=["game_date", "home", "away"], how="inner")
    g = g.with_columns(
        res=pl.when(pl.col("total") > pl.col("line")).then(pl.lit("O"))
        .when(pl.col("total") < pl.col("line")).then(pl.lit("U")).otherwise(pl.lit("P")),
        resid=pl.col("total") - pl.col("line"),
        dow=pl.col("game_date").dt.strftime("%a"),
        month=pl.col("game_date").dt.strftime("%m-%b"))
    # slate size counts every game that night in the box scores, matched or not
    n_all = game_results().group_by("game_date").agg(pl.len().alias("n_slate"))
    g = g.join(n_all, on="game_date").with_columns(
        n_matched=pl.len().over("game_date"),
        xmas=(pl.col("game_date").dt.month() == 12) & (pl.col("game_date").dt.day() == 25),
        cup_ko=pl.col("game_date").is_in(list(CUP_KO)),
        # Cup group stage: Tue/Fri nights, ~Nov 1 - Dec 4 (approximate until summaries tag each game)
        cup_group_night=pl.col("game_date").dt.weekday().is_in([2, 5])
        & (pl.col("game_date").dt.ordinal_day().is_between(305, 338)
           | (pl.col("game_date").dt.month() == 11)))
    return g


def nights(g: pl.DataFrame, price: str = "med") -> pl.DataFrame:
    """One row per night with every game matched: all-over / all-under parlay outcome and payout."""
    po, pu = f"{price}_Over", f"{price}_Under"
    n = (g.filter(pl.col("n_matched") == pl.col("n_slate"))
         .group_by("game_date", "season_id").agg(
             pl.len().alias("n"), (pl.col("res") == "O").sum().alias("overs"), (pl.col("res") == "U").sum().alias("unders"),
             (pl.col("res") == "P").sum().alias("pushes"), pl.col("resid").mean().alias("mean_resid"),
             pl.col(po).log().filter(pl.col("res") != "P").sum().exp().alias("odds_over"),
             pl.col(pu).log().filter(pl.col("res") != "P").sum().exp().alias("odds_under"),
             pl.col("xmas").any(), pl.col("cup_ko").any(), pl.col("cup_group_night").any(),
             pl.col("dow").first(), pl.col("month").first()))
    return n.with_columns(
        all_over=(pl.col("overs") + pl.col("pushes") == pl.col("n")) & (pl.col("overs") > 0),
        all_under=(pl.col("unders") + pl.col("pushes") == pl.col("n")) & (pl.col("unders") > 0),
        flat_odds=1.9 ** (pl.col("n") - pl.col("pushes"))).with_columns(
        ret_over=pl.when(pl.col("all_over")).then(pl.col("odds_over")).otherwise(0.0) - 1,
        ret_under=pl.when(pl.col("all_under")).then(pl.col("odds_under")).otherwise(0.0) - 1,
        ret_over_flat=pl.when(pl.col("all_over")).then(pl.col("flat_odds")).otherwise(0.0) - 1,
        ret_under_flat=pl.when(pl.col("all_under")).then(pl.col("flat_odds")).otherwise(0.0) - 1)


def summarise(n: pl.DataFrame, by: str | None = None) -> pl.DataFrame:
    aggs = [pl.len().alias("nights"), pl.col("n").mean().round(1).alias("avg_games"),
            pl.col("all_over").sum().alias("all_O"), pl.col("all_under").sum().alias("all_U"),
            pl.col("ret_over").mean().round(3).alias("roi_O"), pl.col("ret_under").mean().round(3).alias("roi_U"),
            pl.col("ret_over_flat").mean().round(3).alias("roi_O_1.9"),
            pl.col("ret_under_flat").mean().round(3).alias("roi_U_1.9"),
            (pl.col("overs") / (pl.col("overs") + pl.col("unders"))).mean().round(3).alias("over_rate"),
            # chance of all-over if games were independent coin flips at the night's over rate
            (0.5 ** pl.col("n")).sum().round(2).alias("exp_all_if_indep")]
    return (n.group_by(by).agg(aggs).sort(by) if by else n.select(aggs))


def correlation(g: pl.DataFrame) -> dict:
    """Same-night dependence: variance of the nightly mean residual vs what independence implies."""
    s = g.filter(pl.col("n_matched") >= 3)
    sd = s["resid"].std()
    per = s.group_by("game_date").agg(pl.col("resid").mean().alias("m"), pl.len().alias("k"))
    # var(mean of k) = sd^2/k * (1 + (k-1) rho)  ->  solve for rho
    rhos = per.with_columns(r=((pl.col("m") ** 2) * pl.col("k") / sd ** 2 - 1) / (pl.col("k") - 1))
    # same-night over/over agreement
    o = s.with_columns(o=(pl.col("res") == "O").cast(pl.Int8)).filter(pl.col("res") != "P")
    pairs = o.join(o, on="game_date", suffix="_b").filter(pl.col("game_id") < pl.col("game_id_b"))
    agree = (pairs["o"] == pairs["o_b"]).mean()
    return {"games": s.height, "sd_resid": round(sd, 2), "rho_from_nightly_means": round(rhos["r"].mean(), 4),
            "pair_agreement": round(agree, 4), "pairs": pairs.height}


def momentum(n: pl.DataFrame) -> pl.DataFrame:
    """Does a big over (under) night predict the next night's over rate?"""
    n = n.sort("game_date").with_columns(prev=pl.col("mean_resid").shift(1),
                                         nxt_rate=pl.col("overs") / (pl.col("overs") + pl.col("unders")))
    return (n.drop_nulls("prev").with_columns(
        prev_bucket=pl.when(pl.col("prev") > 8).then(pl.lit("prev night +8 or more"))
        .when(pl.col("prev") < -8).then(pl.lit("prev night -8 or less")).otherwise(pl.lit("prev night within 8")))
        .group_by("prev_bucket").agg(pl.len().alias("nights"), pl.col("nxt_rate").mean().round(3).alias("over_rate")))


def pace_check(g: pl.DataFrame) -> pl.DataFrame:
    """Games between two fast (slow) teams, by season-to-date pace before the game, vs the line."""
    rg = game_results().sort("game_date")
    long = pl.concat([rg.select("game_date", "season_id", pl.col("home").alias("team"), "pace"),
                      rg.select("game_date", "season_id", pl.col("away").alias("team"), "pace")]).sort("game_date")
    long = long.with_columns(pre=pl.col("pace").cum_sum().over("season_id", "team") - pl.col("pace"),
                             k=pl.int_range(pl.len()).over("season_id", "team"))
    long = long.with_columns(pre=(pl.col("pre") / pl.col("k")).fill_nan(None)).filter(pl.col("k") >= 10)
    lg = long.group_by("season_id", "game_date").agg(pl.col("pre").mean().alias("lg"))
    long = long.join(lg, on=["season_id", "game_date"]).with_columns(rel=pl.col("pre") - pl.col("lg"))
    x = (g.join(long.select("game_date", pl.col("team").alias("home"), pl.col("rel").alias("h")), on=["game_date", "home"])
         .join(long.select("game_date", pl.col("team").alias("away"), pl.col("rel").alias("a")), on=["game_date", "away"])
         .filter(pl.col("res") != "P"))
    x = x.with_columns(b=pl.when((pl.col("h") > 1.5) & (pl.col("a") > 1.5)).then(pl.lit("both fast (+1.5)"))
                       .when((pl.col("h") < -1.5) & (pl.col("a") < -1.5)).then(pl.lit("both slow (-1.5)"))
                       .otherwise(pl.lit("other")))
    return x.group_by("b").agg(pl.len().alias("games"), (pl.col("res") == "O").mean().round(3).alias("over_rate"),
                               pl.col("resid").mean().round(2).alias("mean_resid"))


def best_k_of_n(n_games: int, p: float = 0.5, rho: float = 0.0) -> float:
    """P(all n over) under an exchangeable latent-normal model with pairwise game correlation rho (approx)."""
    from statistics import NormalDist

    nd = NormalDist()
    # integrate over the night's common factor z: legs independent given z
    steps, tot = 400, 0.0
    t = nd.inv_cdf(1 - p)
    for i in range(steps):
        z = -6 + 12 * (i + 0.5) / steps
        pz = 1 - nd.cdf((t - math.sqrt(rho) * z) / math.sqrt(1 - rho))
        tot += nd.pdf(z) * (12 / steps) * pz ** n_games
    return tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-games", type=int, default=5)
    ap.add_argument("--refs", action="store_true", help="referee and exact NBA Cup tests (needs sources.game_summary)")
    a = ap.parse_args()
    if a.refs:
        refs_main()
        return
    g = games()
    with pl.Config(tbl_rows=60, tbl_cols=30, tbl_width_chars=220, tbl_hide_column_data_types=True):
        print(f"{g.height} games matched over {g['game_date'].n_unique()} nights; pushes {(g['res'] == 'P').sum()}")
        print("game over rate:", round((g["res"] == "O").sum() / (g["res"] != "P").sum(), 4),
              "| mean total - line:", round(g["resid"].mean(), 2), "| OT games:", g["ot"].sum())
        print("by season:", g.group_by("season_id").agg(((pl.col("res") == "O").sum() / (pl.col("res") != "P").sum())
                                                         .round(3).alias("over_rate"), pl.len()).sort("season_id"))
        c = correlation(g)
        print("same-night dependence:", c)
        for price in ("med", "best"):
            n = nights(g, price)
            print(f"\n=== all-overs / all-unders by night ({price} price; roi per $1; '1.9' = flat $1.90 legs)")
            print("all nights:", summarise(n))
            print(f">= {a.min_games} games:", summarise(n.filter(pl.col("n") >= a.min_games)))
            if price == "med":
                print(summarise(n, "n"))
                print(summarise(n.filter(pl.col("n") >= a.min_games), "dow"))
                print(summarise(n.filter(pl.col("n") >= a.min_games), "month"))
                for flag in ("xmas", "cup_ko", "cup_group_night"):
                    print(flag, summarise(n.filter(pl.col(flag))))
                print("season", summarise(n, "season_id"))
                print("momentum (next night over rate):", momentum(n))
                print("night split distribution (>=5 games): share of overs",
                      n.filter(pl.col("n") >= a.min_games).with_columns(
                          sh=(pl.col("overs") / (pl.col("overs") + pl.col("unders")) * 10).round(0) / 10)
                      .group_by("sh").len().sort("sh"))
        print("\npace (season-to-date, both teams):", pace_check(g))
        print("theory, P(all over) at p=0.5:",
              {k: {r: round(best_k_of_n(k, 0.5, r), 5) for r in (0.0, c["rho_from_nightly_means"], 0.05)}
               for k in (5, 7, 9, 11)})



# --- referees and exact Cup tags (BoxScoreSummaryV3) -------------------------------------------

def with_summaries(g: pl.DataFrame) -> pl.DataFrame:
    from nba_ladders.sources.game_summary import load as load_summaries

    s = load_summaries().select("game_id", "game_label", "game_sublabel", "game_subtype", "is_neutral", "officials")
    return g.join(s, on="game_id", how="left").with_columns(
        cup=pl.col("game_subtype").str.starts_with("in-season").fill_null(False),
        cup_ko=pl.col("game_subtype").eq("in-season-knockout").fill_null(False))


def cup_table(g: pl.DataFrame) -> pl.DataFrame:
    g = g.filter(pl.col("res") != "P").with_columns(
        cup_night=pl.col("cup").any().over("game_date"),
        kind=pl.when(pl.col("cup_ko")).then(pl.lit("Cup knockout game"))
        .when(pl.col("cup")).then(pl.lit("Cup group game"))
        .when(pl.col("game_label").fill_null("").str.contains("Global|Mexico|Paris|Berlin|London"))
        .then(pl.lit("international game")).otherwise(pl.lit("other regular season")))
    by_kind = g.group_by("kind").agg(pl.len().alias("games"), (pl.col("res") == "O").mean().round(3).alias("over_rate"),
                                    pl.col("resid").mean().round(2).alias("mean_resid"))
    nights_ = (g.group_by("game_date").agg(pl.col("cup_night").first(), (pl.col("res") == "O").sum().alias("o"),
                                             pl.len().alias("k"))
               .group_by("cup_night").agg(pl.len().alias("nights"), (pl.col("o").sum() / pl.col("k").sum()).round(3)
                                          .alias("over_rate"), (pl.col("o") == pl.col("k")).sum().alias("all_over"),
                                          (pl.col("o") == 0).sum().alias("all_under")))
    return by_kind.sort("kind"), nights_


def ref_long(g: pl.DataFrame) -> pl.DataFrame:
    """One row per game x official, with that official's record BEFORE this game (season-agnostic)."""
    league_fta = g["fta"].mean()
    r = (g.filter(pl.col("officials").list.len() >= 3).select("game_id", "game_date", "resid", "fta", "res",
                                                               pl.col("officials").alias("ref")).explode("ref")
         .sort("game_date", "game_id"))
    r = r.with_columns(
        k=pl.int_range(pl.len()).over("ref"),
        prior_resid=(pl.col("resid").cum_sum().over("ref") - pl.col("resid")),
        prior_fta=(pl.col("fta").cum_sum().over("ref") - pl.col("fta")),
        prior_over=((pl.col("res") == "O").cast(pl.Int32).cum_sum().over("ref") - (pl.col("res") == "O").cast(pl.Int32)))
    return r.with_columns(prior_fta_dev=pl.col("prior_fta") - pl.col("k") * league_fta)


def ref_predictive(g: pl.DataFrame, shrink: float = 40.0, min_prior: int = 20) -> dict:
    """Crew score from prior games only (shrunk residual per ref, averaged over the crew) -> this game's result."""
    r = ref_long(g)
    r = r.with_columns(score=pl.col("prior_resid") / (pl.col("k") + shrink),
                       fta_score=pl.col("prior_fta_dev") / (pl.col("k") + shrink), ok=pl.col("k") >= min_prior)
    crew = r.group_by("game_id").agg(pl.col("score").mean(), pl.col("fta_score").mean(), pl.col("ok").all())
    x = g.join(crew, on="game_id").filter(pl.col("ok"), pl.col("res") != "P")
    out = {"games_scored": x.height}
    for col in ("score", "fta_score"):
        q = x.with_columns(qt=pl.col(col).qcut(5, labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"]))
        out[col] = (q.group_by("qt").agg(pl.len().alias("games"), (pl.col("res") == "O").mean().round(3).alias("over_rate"),
                                          pl.col("resid").mean().round(2).alias("mean_resid"),
                                          pl.col("fta").mean().round(1).alias("fta"))
                    .sort("qt"))
        out[f"corr_{col}"] = round(x.select(pl.corr(col, "resid")).item(), 4)
    # does the FTA tendency persist? (crew prior FTA deviation vs this game's FTA)
    out["corr_fta_score_vs_fta"] = round(x.select(pl.corr("fta_score", "fta")).item(), 4)
    return out


def ref_table(g: pl.DataFrame, min_games: int = 80) -> pl.DataFrame:
    r = g.filter(pl.col("res") != "P").select("resid", "res", "fta", pl.col("officials").alias("ref")).explode("ref")
    lg = g["fta"].mean()
    return (r.group_by("ref").agg(pl.len().alias("games"), (pl.col("res") == "O").mean().round(3).alias("over_rate"),
                                  pl.col("resid").mean().round(2).alias("mean_resid"),
                                  (pl.col("fta").mean() - lg).round(1).alias("fta_vs_avg"))
            .filter(pl.col("games") >= min_games).sort("mean_resid"))


def refs_main() -> None:
    g = with_summaries(games())
    with pl.Config(tbl_rows=80, tbl_cols=20, tbl_width_chars=200, tbl_hide_column_data_types=True):
        kinds, cn = cup_table(g)
        print("Cup / international (exact tags):", kinds, cn)
        print("refs with 80+ games (whole sample, in-sample):")
        t = ref_table(g)
        print(t.head(8), t.tail(8))
        print("spread of ref over rates:", t["over_rate"].std(), "binomial sd at n~", t["games"].mean(),
              (0.25 / t["games"].mean()) ** 0.5)
        p = ref_predictive(g)
        for k, v in p.items():
            print(k, v)


if __name__ == "__main__":
    main()
