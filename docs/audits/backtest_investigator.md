# Backtest investigator: where the results could be misleading (24 Nov 2026)

Scope: the market backtest (`market_backtest.py`, `angles_market_check.py`, `opp_position.py`), scenario and
absence definitions (`scenarios.py`, `with_without.py`, `spots._game_table`), live grading (`spots.save`,
`grade_day`, `record`, `closing_prices`) and the docs that report results (`docs/market_backtest_findings.md`,
`docs/opp_position.md`, `docs/optimisation-notes.md`, the 14 Nov method-review comment in `spots.py`).
I didn't change any model code. Line numbers are for the 24 Nov working tree; spots.py was being edited concurrently, so its refs can drift by ~15 lines (function names given). All checks are in `src/nba_ladders/audit_backtest.py`
(`uv run python -m nba_ladders.audit_backtest [status starter groups odds names data suffix cluster live]`). They
are read-only and use cached data only.

## Summary: top issues, ranked by how much they could mislead

| # | Issue | Direction | Size (measured where possible) |
|---|---|---|---|
| 1 | **The live record grades IF bets at pre-news prices, and SGMs at estimated prices** | flatters live P&L | IF bets are +13.0u of the +32.5u record. Queta 12+ reb $10 alone is +9u. The 4 SGM card bets (+6.7u) were never priced from a real quote. |
| 2 | **Backtests flag absences from the box score, not from the pregame report** | flatters starter-out, fresh and freed spots | 2025-26 starter-out rungs: −10.7% as flagged vs −13.9% when you keep only starters listed Out/Doubtful/unlisted. The 18 "Questionable, then sat" games run **+33%**. |
| 3 | **The headline rules can't be reproduced from the repo**: fresh-absence +15% (n=156), luck +3.7% at best AU price, the touches ROIs | unknown, likely flattering | No committed code. The rules were also picked after looking at the same 2024-26 rungs. |
| 4 | **No untouched holdout; dozens of segments and constants tuned on the same data** | flatters every reported "edge" | ≥60 segment tests on one 664k-rung set. spots.py has 84 module constants, many set from 1-3 live games. The 2023-24 props season has never been pulled. |
| 5 | **Live record survivorship**: each re-run overwrites the day's card; post-tip writes; replays use final reports and the latest odds | either way; erases bets | 16 Nov: 9 card bets across runs (0/9), but the record keeps 2. 4 Nov and 7 Nov "live" files were rewritten after the games. |
| 6 | **CLV is mostly not measured** | flatters CLV | Card singles: 36 of 48 have "close" = the same snapshot as the bet (CLV 0 by construction). The median close is 173 min before tip. Only 12 bets have a close within 60 min. |
| 7 | **Phantom absences in last season's matching games**: traded players count as "absent" for every game of their other team | noise and bias in role reads | 2025-26 table: 27.7% of absent-teammate flags (3,687) are players on another team at the time. 1,677 of 2,460 team-games are affected. |
| 8 | **The calibration for P(sits) still has the suffix bug** | over-states sits | `sheet.P_OUT` Q 0.55 / Probable 0.12 came from the pre-fix table. Re-keyed, it's Q 0.49 / Probable 0.07 / Available 0.17 (was 0.24). |
| 9 | **Full-season and latest-season definitions used as-at**: starting centre, tenure, positions, groups, OPP_W | mild flattering | 24% of starter-out games have a "starter" who wasn't established as at that date. Those games run −3.3% vs −9.2% for the rest. Groups differ for only ~1% of player-seasons. |
| 10 | **Small, clustered samples reported as rungs** | CIs too narrow / n overstated | "1,875 bets" is 434 player-games and 98 players: cluster CI −6.7% to +8.2% at Sportsbet. "+22% (83 games)" is post-hoc. Live: 79 bets is consistent with zero edge beyond the model's own claim (see 1). |

Smaller items (§11): the US no-vig reference column is 100% null; best-of-books "shopping" is the max of 1-6 noisy
prices; 12 Sportsbet names never match a box score (Claxton, Herb Jones, RJ Barrett …), which also affects live;
`matchup` silently turns off opponent factors for any as-of date before 2026-27; the market backtest parquet is from
the 30 Oct model.

---

## 1. Live record: IF bets and SGMs are graded at prices you couldn't get

**What.** `spots.record` (spots.py:1678-1699) counts card bets plus *triggered* IF bets ("only if X sits"), flat
1u at the `price` saved by the run (spots.py:1603-1608). An IF bet is priced from the pre-news snapshot. Its trigger
is resolved from the box score, and it only counts when X sat (`grade_day`, spots.py:1649-1651). In practice you
place it after the news, when the price has moved. Card SGMs are graded at `builder_factor` × leg prices
(spots.py:96-112), and that factor rests on 8 rows in `bets/sgm_quotes.csv`.

**Evidence** (`audit_backtest live`):
- Live card+IF: 79 bets, 27 hits, **+32.5u**. Card 52 bets, 18 hits, +19.5u. **IF 27 bets, 9 hits, +13.0u.**
- The biggest winner is an IF bet: Queta 12+ reb $10 at Betr "if Tatum sits" (4 Nov), +9u. It was on the pre-tip slate
  (commit 339bb8b), so it isn't fabricated, but it was priced at 55% Tatum-sits.
- Where a later snapshot exists, IF prices drifted against us after the news: Bridges 5+ ast $8.50 → $6.00, Simons
  4+ 3PM $5.20 → $3.20. Mean price/close across the 27 IF bets is +6.7%, and that understates the drift because most
  "closes" are the same snapshot as the bet.
- Card SGMs: 4 bets, 2 hits, **+6.7u**, all at estimated builder prices (e.g. Proctor 8p/3r/3a at "$7.03").
- Card singles only (real quoted prices): 48 bets, 16 hits vs 14.8 honest-expected, +12.8u.
- If the honest p were exactly right, simulated P&L is +11.7u (90% range −15.6 to +40.5u), and 12% of simulations
  match or beat +32.5u. So the live result says little beyond "not obviously worse than the model claims".

**Bias.** Up. With IF bets at post-news prices (about −7% to −30% on the price), the IF block falls from +13u to
somewhere around +3 to +8u. The SGM block is unknown.

**Fix.**
- Report three separate records: card singles at quoted prices; IF bets re-priced at the first snapshot after the
  trigger; SGMs only when a real builder quote was logged.
- Take an odds snapshot when the news lands (the news-watcher design already plans this), and grade the IF bet
  at that price.
- Grade an SGM only on a logged builder quote. Otherwise mark it "estimated" and keep it out of the headline P&L.

## 2. Realised absences instead of the pregame report (the big as-at gap)

**What.** Every historical "teammate out" flag comes from the box score:
- `scenarios.backup_big_games`: "starter_out = starter on the roster that day but didn't play" (scenarios.py:84,
  92-95, built on `with_without.teammate_status`, with_without.py:23-36).
- `market_backtest.build` copies it onto every rung (market_backtest.py:74, 85).
- `angles_market_check` "freed minutes" = absent teammates' season-average minutes (angles_market_check.py:67-72).
- usage pairs and `spots._game_table` absent sets (spots.py:292-298, usage.py:53-72) are the same.

The model then learns "his games without X" from games where X's absence was *certain*. Live, X is often
Questionable at 5 PM, and 38% of Questionable starting centres played (below).

**Evidence** (`audit_backtest status`, 2025-26 market-backtest rungs, starter's status on the 5 PM report re-keyed
with the fixed `player_key`):

| Starter's 5 PM status | player-games | rungs | ROI (all) | ROI (tails ≥ $3) |
|---|---|---|---|---|
| Out | 208 | 5,566 | −12.7% | −16.4% |
| Doubtful | 8 | 263 | −23.6% | −38.7% |
| **Questionable (then sat)** | 18 | 293 | **+33.4%** | **+33.7%** |
| Probable / Available (then sat) | 2 | 47 | +135% | |
| not listed (late scratch) | 18 | 479 | −22.2% | −27.5% |

- 15% of the backtest's starter-out games weren't knowable as Out at 5 PM. The "surprise" sits (Q/P/A) are
  strongly profitable in hindsight.
- Starter-out ROI as flagged: **−10.7%**. Using only what the 5 PM report said: **−13.9%**. That's about 3 points
  of look-ahead. In the other direction, Q-listed starting centres who played (62% of 226 listings) are "starter in"
  in the backtest; live they'd be IF bets.
- The same mechanism hits the **fresh-absence tier** (grade A, spots.py:82-91, 705-714) hardest. A "first game
  without him" is disproportionately a late or Questionable scratch, so the backtested "+15% at EV > 10%" probably
  contains exactly this +33% hindsight subset.

**Fix.**
- Rebuild the absence flags from the injury reports. 2025-26 5 PM reports are cached (154 days in
  `data/raw/injury_reports`); 2024-25 would need fetching (rate limits apply).
- Label each spot as known-Out at T−2h, Q, or surprise. Score Q spots as mixtures at P(sits), as live does.
- Until then, report starter-out and fresh results on the "Out/Doubtful at 5 PM" subset only.

## 3. Headline rules without reproducible code

**What.**
- The grade-A rule ("fresh absence for a role player, EV ≥ 10%: the backtested edge") rests on "Sportsbet 2024-26
  role proxy, 167k rungs … +15% where the model's EV > 10% (n=156, CI includes 0)" (comment, spots.py:82-88;
  commit 3fbfeb5). The commit contains no analysis script.
- The two-season "luck ≥ 1.10 at best AU price +3.7%" result (market_backtest_findings.md §6, commit fe2a257)
  is docs only. `market_blend_check.py` covers only the one-season blend.
- Touches −5 to −7% (spots.py:168-170) and opponent-big-out −12.7% (optimisation-notes 18 Nov) are the same.

**Bias.** Unknown, but each result was a filter chosen after seeing the data: n=156 rungs is probably ~30-50
player-games. None can be re-run with the 2026-27 data, or with the report-based absences from §2.

**Fix.** Commit each backtest as a function with a fixed seed, plus a small "results registry" (JSON: rule,
data window, n rungs, n player-games, ROI, cluster CI, date run). Re-run the registry whenever the model changes.

## 4. Selection, multiple testing, no holdout

**What.**
- The Sportsbet backtest covers 2024-10-28 to 2026-04-12: 1,983 games, 23,889 player-games, 664k rungs.
- §5 of the findings tested 13 angles. §6 retested them plus more. opp_position tested 3 levels × 3 stats × several
  thresholds × angles. On top of that: touches, friend's trends (assist, rebound, minutes-flat), opponent-big-out,
  fresh/measured tiers, ladder bands × variance terciles, price-play confidence grid, luck windows and thresholds.
  That is ≥60 segment-level ROI tests on the same rungs.
- Thresholds were picked post hoc and say so ("Thresholds were chosen after looking at the data", opp_position.md:72).
  Examples: angle H 1.02 / 0.97 / 1.04, luck 1.10 (≥1.15 worse: not monotone), FRESH_MPG 24, FRESH_A_EV 0.10,
  MEASURED_MIN_EV 0.08, TOUCH_MIN 1.02 / 1.04, KEY_SHARE 0.3.
- Model weights were fitted on the same seasons they're tested on:
  - `luck.BLEND` was "chosen after seeing both seasons" (luck.py:24-26).
  - `OPP_W` comes from pooled 2020-27 slopes (opp_position.py:314, opp_position.md §4), including the live season.
  - `MKT_RATIO` and the blend are fit on the backtest.
  - `CONF_FLAT = 0.15` comes from log loss on the first 152 live bets (spots.py:82-89), which are then part of
    the live record it calibrates.
- spots.py has **84** module-level constants. optimisation-notes.md shows rules changed after 1-3 games
  (Mara, Poeltl, Kalkbrenner, Achiuwa, etc.).
- The "both seasons agree" check is a weak guard. With ±10-20 point CIs per season, two noisy halves agree by chance
  often. The §5 → §6 reversal (foul spot +11.9% → −21.2%, backup-big P+R +30.2% → −10.6%) shows the false-positive
  rate in practice.

**Bias.** Up for every surviving rule. Expect the surviving edges (luck ≥ 1.10, angle H boosts, fresh tier) to
shrink toward zero out of sample.

**Fix.**
- Freeze rule definitions, then score them on data never used to choose them: pull 2023-24 props (history
  starts May 2023), and treat 2026-27 games after a freeze date as the holdout.
- Pre-register: write the rule, threshold and expected ROI in docs/angles.md before running it.
- Report Bonferroni-style or false-discovery-adjusted p-values alongside the 90% CIs. With ~60 tests, a single
  90% CI excluding 0 means little.
- Keep a count of the tests run.

## 5. Live record survivorship: overwritten re-runs, post-tip writes, hindsight replays

**What.**
- `spots.save` writes `data/processed/spots/<date>.parquet` once per run and overwrites it (end of `save`, spots.py:~1615).
  Only the last run of a day is graded.
- Re-runs after the first tip drop games already tipped ("exclude games already tipped", 8 Nov). Bets placed earlier
  that day disappear from the record.
- Replays (`spots --date` on a past day) use:
  - the latest injury report up to 23:45 ET (`report_for_date`, injury_report.py:177-181);
  - the latest cached odds snapshot (`_odds` → `latest(load_cached("live"))`, spots.py:206-211);
  - the last spreads file (spots.py:214-224);
  - the current player index / `team_now` (spots.py:1076-1077).

**Evidence** (`audit_backtest live`, file mtime vs first/last tip that ET day):
- 2026-11-04 (LIVE_FROM day, spots.py:1675) was written 411 min after the first tip and **after the last game
  ended**, so the "live" file is a post-game rebuild.
- 2026-11-07 was written after all games (the record-bug correction). 2026-11-15 was written 415 min after the
  first tip (the 8 PM re-run); 2026-11-21 was written 269 min after.
- 16 Nov: the notes say "card 0/9 across both runs", but the file has 2 card bets, so 7 losing bets aren't in the
  record. 17 Nov: "across runs 2/3", file card = 0. 18 Nov similar.
- Excluded categories: price plays 0/12 (−12u) and friend ideas (−11.9u) are graded but not in the headline record.
  That's defensible as labelled, but the scope of "the record" was decided after seeing results.

**Bias.** Mixed on P&L, because dropped bets are both winners and losers. It definitely understates the number of
bets actually placed, and replays look better than live could have been.

**Fix.**
- Make `save` append-only: write `<date>_<HHMM>.parquet` per run, as raw already does.
- Grade "every bet first shown before its game's tip, at the price when first shown", de-duplicated per
  (player, bet).
- Never let a run after a game's tip rewrite that game's bets.
- Label replays explicitly and keep them out of any calibration that's later called live.

## 6. CLV: mostly the bet's own snapshot

**What.** `closing_prices` takes each event's last cached snapshot before tip (spots.py:1618-1637). If no later
snapshot was taken, the "close" is the same snapshot the card was priced from.

**Evidence.**
- Card singles: 48 bets with a "close". **36 have close == price (CLV 0 by construction)**, 10 beat it, 2 lost.
- Median close is 173 min before tip, maximum 413 min. Only 12 card singles have a close within 60 min, and those
  average +11.7% CLV.
- The notes' "CLV 8/8" and "3/3 beat the real close" refer to the days with a real closing snapshot, but the
  automated report mixes both kinds.

**Bias.** Up: zero-CLV rows dilute the measurement, and selective reporting of the good days inflates it.

**Fix.**
- Report CLV only where `close_min ≤ 45` and the close snapshot is not the bet snapshot. Store the bet's snapshot
  id in `save`.
- Compare against the AU median or no-vig close, not one book's close.
- Count bets without a valid close as "no CLV", not 0.

## 7. Phantom absences in last season's matching games

**What.** `spots._game_table` marks as "absent" any player with 16+ mpg *for that team over the season* who isn't in
that game's box (spots.py:289-298). A player traded mid-season has a row for both teams, so he's "absent" for every
game of each team outside his stint. `gt_last` (spots.py:1088) feeds "last season's matching games" and the
`absent_wide` lineup weights.

**Evidence** (2025-26 table): **3,687 of 13,292 absent flags (27.7%)** are players who were on another team at
the time; 1,677 of 2,460 team-games carry at least one. In the 2026-27 table so far it's 1.4%.

**Bias.** Unclear direction, but material:
- Games "without X" include games where X wasn't on the roster, so the absent minutes were never his to free.
- Games get discounted by `EXTRA_OUT_BY_POS` for phantom absences.
- The `key_new` and "matching games" logic is polluted.

The Bridges/Anunoby miss (optimisation-notes 23 Nov) is the same family of problem: an older-season context
applied to a different role.

**Fix.** Build absent sets only within each player's stint with the team (tenure = first..last game for *that*
team, plus "on another team" exclusion). Ideally use the report's Out list for the current season.

## 8. The status calibration still carries the suffix bug

**What.** `data/processed/status_outcomes_22025.parquet` was built 25 Oct, before the 17 Nov `player_key` suffix
fix. `sheet.P_OUT` (sheet.py:39: Q 0.55, Probable 0.12) matches the buggy table.

**Evidence** (`audit_backtest suffix`): 885 rows (29 players) change key. 82 of 89 "Available" and 57 of 122
"Questionable" played flags flip.

| Status | P(sits) old | re-keyed |
|---|---|---|
| Questionable | 0.530 | **0.492** |
| Probable | 0.122 | **0.069** |
| Available | 0.241 | **0.169** |

- Live, P(sits) for Questionable is about 5 points too high, which over-weights "he sits" in IF bets, the board's
  EV blend and `OUT_P` gating.
- For past seasons, the report-name matching affected only the live and status code. The historical market
  backtests don't use reports at all (§2).

**Fix.** Re-run `status_calibration --season-id 22025`, check the "Available" residual (17% still sit; likely
G-League or two-way players), and update `P_OUT`. Add a test that the calibration table's keys match `player_key`.

## 9. Full-season and latest definitions applied to past games

- **Starting centre** = most season minutes among centres with 40% of team games (scenarios.py:42-76); tenure =
  first..last game (with_without.py:17-20).
  - In **24.4% of starter-out games (726 / 2,980)** the "starter" had fewer than 3 prior games for the team, or no
    more cumulative minutes than the backup, as at that date (`audit_backtest starter`).
  - Those rungs: −3.3% (tails −8.4%) vs −9.2% (−15.3%) for the rest, so the look-ahead part flatters the angle.
  - Tenure also hides absences after a season-ending injury or before a mid-season arrival.
- **Positions** = latest listed position across all indexes (scenarios.py:18-29). **Groups** add rebounding forwards
  from the latest two seasons' per-36 (absences.py:46-66). That's mild: 1.4% (2024-25) and 0.7% (2025-26) of
  player-seasons change group.
- **OPP_W** weights (opp_position.py:314) are pooled slopes including the evaluation seasons. That's in-sample, but
  they're near 1.0, so small.
- `angles_market_check` "freed minutes" use the absent teammates' full-season mpg (it says so,
  angles_market_check.py:15). Its tercile cut-offs are computed over the whole sample (:101-106).
- **Fix.**
  - Make every definition as-at: starter = most minutes among centres in games before the date, with last season as
    the prior in October.
  - Positions from the index of that season.
  - Groups from trailing per-36.

## 10. Sample sizes and uncertainty

- **Rungs ≠ independent bets.** The backtest has 27.8 rungs per player-game.
  - "Luck ≥ 1.10: 1,875 bets" = **434 player-games, 98 players**. Podziemski alone is 103 rungs.
  - At Sportsbet: +0.8%, player-game cluster 90% CI **−6.7% to +8.2%** (by player −6.8% to +8.8%).
  - The +3.7% "best AU" headline adds shopping on top (§11), with no cluster CI.
  - `market_backtest.roi` resamples by game day (market_backtest.py:144-157). That handles same-night correlation,
    but the doc tables quote rung counts as "bets".
- **Starter-out tails:** 2,651 rungs = 394 player-games, −12.8% (CI −25.5% to −0.5%).
- **"+22% on 83 games"** (luck × opp ast ≥ 1.04, opp_position.md:66-72): post-hoc threshold on a subset of a
  subset. With ~60 tests at 90%, one CI like +4% to +41% is expected by chance.
- **Live:** 79 bets, day-bootstrap CI +9.5u to +58.1u, but that CI ignores the price problems in §1. Grades don't
  order results (A 6/17 card, B 8/26, C 4/9). Tiers have n = 4-5.
- **Fix.** Report "rungs / player-games / players" for every table. Cluster the bootstrap by player-game (or
  player). Use a single bet per player-game (best EV rung) as the bettable unit.

## 11. Price and data details

- **Snapshot:** historical props are one snapshot at tip − 2h (odds_api.py:216-247; measured mean 1.89h, range
  0-4h). Sportsbet line age at snapshot is ~4-5 min, so it isn't stale, but it's not the opening or closing price.
  News between T−2h and tip (late scratches) shows up as "edge" in realised-absence backtests (§2).
- **De-vig:**
  - `p_book = 1/price` keeps the margin. That's fine for ROI.
  - `us_reference` (market.py:47-66) divides one-sided alternate prices by the main-line overround. Alternate
    ladders carry far more margin at long prices, so p_us would be biased high on tails.
  - The `p_us` column in `market_backtest.parquet` is **100% null** anyway (the docstring claims it). Nothing
    should rely on it.
  - spots' calibrated market (`MKT_RATIO`, spots.py:75-80) is fit on the same backtest rungs.
- **Best-of-books:** "+3.7% at best AU price" takes the max over up to 6 books per rung (market_blend_check.py:41-49).
  The max of noisy prices is biased up (winner's curse plus stale outliers). It also assumes no limits and that
  every book was bettable at T−2h. 76% of rungs are quoted by ≤ 2 AU books (505k by one, 206k by two). Report
  shopping ROI against the second-best price as a robustness check.
- **Survivorship of rungs:**
  - Only rungs that Sportsbet listed at T−2h enter. Pulled props (often on injury news) are absent.
  - Players with no box row are dropped as void (5.5% of Sportsbet player-days, market_backtest.py:62-64). That's
    correct for DNPs, but it also drops name mismatches.
- **Name matching:** 12 Sportsbet names never match any box score: A.J. Green, Carlton Carrington, Herb Jones,
  James Huff, K.J. Martin, Kenyon Martin Jr., Moe Wagner, Mohamed Bamba, Nicolas Claxton, R.J. Barrett, Ron Holland,
  Vincent Williams Jr (25,133 raw rows, ~2% of Sportsbet). Live 2026-27, A.J. Green, Carrington, Herb Jones,
  R.J. Barrett and Ron Holland still never match, so they can never be spots. Fix: an alias table in `player_key`
  (dotted initials, nicknames).
- **Opponent factors off for past dates:**
  - `matchup.multipliers` / `group_factors` / `opp_position.table` default to `season_id="22026"`
    (matchup.py:70, 104, 112; opp_position.py:113-121).
  - `price.simulate_player` doesn't pass a season (price.py:115-116), so for any as-of date before Oct 2026 the
    opponent pts/ast multipliers are silently 1.0 (verified: BOS 2025-01-15 → 1.0; with "22024" → 0.96/0.92).
  - Today's parquet predates this code (built 30 Oct), but **a rebuild would silently drop opponent adjustment**.
    For 2025-26 dates it would treat the partial season as "last season".
  - Fix: derive `season_id` from `as_of`.
- **Stale backtest vs live model:** `market_backtest.parquet` (30 Oct) is the plain simulator: no usage, angle H,
  OT scaling, blowout or context model. Constants tuned on it (MKT_RATIO, blend, CONF) describe an older model
  than the one now betting.
- **Data quality** (`audit_backtest data`):
  - No duplicate player-games, no short or half-time team boxes now. 645 rows with minutes == 0
    (`teammate_status` counts those players as "played").
  - 5.2% of team-games are OT. Grading uses full-game stats, which is correct for settlement. spots scales OT
    history to regulation; market_backtest's simulator history doesn't.
  - Tracking coverage 100% for 2024-26, with 3.2% of 2026-27 player-games missing. That's live staleness; the
    warning exists.

## Suggested order of fixes
1. Split the live record (singles at quoted price / IF at post-news price / SGM only with a real quote), keep every
   run's card (append-only), and set CLV only from a true late snapshot. This is cheap and changes the headline today.
2. Report-based absence flags for 2025-26 (reports cached). Re-score starter-out, fresh tier and usage on
   "known at 5 PM" only.
3. Commit the fresh-tier, luck-best-AU and touches backtests as code. Re-run with player-game clustered CIs.
4. Re-run status calibration (suffix fix) and update `P_OUT`.
5. Fix `_game_table` stints (traded players) and make `season_id` follow `as_of`.
6. Pull 2023-24 props as an untouched holdout for frozen rules; keep a test count.
