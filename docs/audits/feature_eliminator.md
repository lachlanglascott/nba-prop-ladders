# Feature Eliminator: what each input group adds, out of sample (24 Nov 2026)

This is an audit only. **No model behaviour changed:** I didn't touch `spots.py`. Every group is removed
inside the harness, by changing what goes into `spots.analyse()` or by adjusting what comes out of it.
- Harness: `src/nba_ladders/audit_ablation.py`
  - `run --season S --part i --nparts n`: replays the real `spots.analyse()` + `spots.simulate()`.
  - `report`: prints every table below.
- Tests: `tests/test_audit_ablation.py`. The vectorised rung probabilities match `spots.anchored` exactly. The
  replay also checks itself against `spots.anchored` and the rate formula as it runs.
- Results: `data/processed/audit_ablation/` (games_/rungs_/skipped_*.parquet, about 47 MB, git-ignored).

## Bottom line

1. **The model's whole edge over the market is tiny, and most groups are part of it.**
   - On 482k Sportsbet rungs, the honest blend (market + 0.15 × (model − market)) beats the de-vigged market by
     **3.1e-4 nats per rung** (90% CI 0.0 to 6.1e-4).
   - With every group removed ("naive"), the blend is **worse than the market** by 5.6e-4 (CI 2.6 to 8.4e-4).
     The model's logistic weight next to the market falls from 0.082 to 0.007.
   - So the groups matter, but only as small parts of a small edge. Each group is worth 0.2 to 1.8e-4 of rung log loss.
2. **These help, with a CI clear of zero on both rungs and stat outcomes:**
   - conversion (potentials / rebound chances × career rate): assists most of all;
   - opponent × position (angle H);
   - usage multipliers;
   - blowout de-biasing of past minutes (`min_reg`).
   - The freed-minutes estimate also helps, but only against the stale baseline it replaces (point 4).
3. **One group hurts: per-minute rates from the matching / current-role / same-lineup samples.**
   - Using his season per-36 (plus last season, times usage) instead lowers Poisson deviance on every stat, in all
     three seasons, and in every bucket of matching-game count.
   - Excluding 219 degenerate games (see Bugs), the gain is pts −125, reb −93, ast −62, 3PM −31 (×1e-3 per game).
   - On rungs it is noise overall. For role players with a key absence it **hurts**: removing it improves fitted
     log loss by 2.6e-4 (CI 0.4 to 4.8). On those bets, ROI goes from −36% to −2% (both CIs are wide).
4. **Lineup-matched minutes help only with 3+ matching games.**
   - With 0-2 matching games, a plain last-10 average of `min_reg` is more accurate. Fresh absences: MAE 5.63 vs
     5.94 (2024-25), 5.32 vs 5.75 (2025-26), 5.16 vs 5.36 (2026-27).
   - With 3+ matching games, or no absence at all, the matched minutes win: MAE 4.32 vs 4.43 at 3-7 games, 4.03 vs
     4.22 with no key absence.
5. **These are noise and look removable:**
   - opponent bigs out (`opp_bigs_factor`);
   - the 40% own hit-rate anchor (it helps the raw model's calibration but adds nothing once blended with the market);
   - the shot profile's points factor (the 3PM factor helps the 3PM projection a little: +3.3).
   - The own-status minutes cut is mixed: it helps rungs slightly but hurts rebounds where it acts.
6. **Two bugs in the live engine turned up** (not fixed; see Bugs). One can crash a slate run.

## Method

**Population.** I replayed every player-game where the player:
- played (props are void otherwise);
- averaged 12+ min over his last 5 games (`PRICE_MPG`);
- was not a star (`STAR_PPG`).

It covers **2024-25: 18,113, 2025-26: 18,758, and 2026-27 to 23 Nov: 3,268**, for 40,139 player-games in all. Nothing was
sampled. It took about 40 min on 8 processes. For 19,059 of these player-games, the 482,479 Sportsbet rungs in
`market_backtest.parquet` (pts, reb, ast, pts+reb) were also priced.

**As-at.** Every input uses only data from before the game:
- his games this season before the game (current team) and last season's games;
- usage (`usage.tonight(as_of)`, prior fit before 2024-25);
- angle H (`opp_position.table(day)`), the shot profile (the latest weekly snapshot before the day, cache only);
- conversions (refit monthly from earlier tracking);
- teammate mpg / reb36 to date.

**Same as the sibling audits (and identical for every variant):** who sat comes from the box score, not the injury
report, and the rotation lists use full-season mpg. Because of this, "key absence" covers 86% of player-games here,
far more than live. It includes departed and traded players (see `backtest_investigator.md` #7).

**Same random numbers.** Each variant reruns `spots.simulate` (4,000 draws) with the same seed per player-game.

**Scoring.**
- (a) Poisson deviance of the simulated means for pts / reb / ast / 3PM, and MAE of minutes against `min_reg`.
- (b) On Sportsbet rungs:
  - log loss of the honest p (`p_mkt` = `market_ratio(price)/price`, flat c = 0.15);
  - log loss of a fitted logistic `hit ~ logit p_mkt + logit p_model`, fitted on one season and scored on the other;
  - ROI at Sportsbet's price of singles the live rule would list (EV ≥ 4%, $2.50-$10, reb/ast 4+).
- CIs are 90%, from bootstrapping game days, on the paired difference (variant − full).

**Positive Δ means removing the group makes things worse, so the group helps.**

## Inventory of inputs and how each was removed

| Group | Inputs in the live engine | Removed by (variant) |
|---|---|---|
| Lineup minutes | `key_new` (`KEY_SHARE`, `ROT_MPG`, `LINEUP_MPG`), matching sample (+ last season ≥3 games), `_lineup_weights` (`EXTRA_OUT_BY_POS`, `AHEAD_W`, `LW_FLOOR`, `BIG_R36`), `_season_weights` (half-life 3 / `LAST_HALF` 8), shrink k=3 + `K_OLD`, `cur_role` / `ESTABLISHED`, `min_sd` | `-lineup_min`: proj = mean `min_reg` of his last 10, sd from his last 8 |
| Freed-minutes estimate | `freed_estimate` / `absence_effect` (`MEAS_K`, `FREED_CAP`), used when no game matches yet | `-freed`: proj = `base_min` |
| Lineup rates | `blend36` on the matching sample (`RATE_HALF` 10, `THIS_SEASON_ONLY`, de-opponented), `cur_role` per-36, 3PA from the same sample | `-lineup_rate`: per-36 from all his games + 3 pseudo-games of last season (× usage), 3PA likewise |
| Usage | `usage.tonight` multipliers on the rate prior (and 3PA) | `-usage`: `usage_fn=None` |
| Conversion (luck) | potentials / rebound chances × career conversion (`_conversions`, `K_CONV`, `LG_NOW_MIN`) | `-conversion`: volume columns replaced by the counts (same games), ca = cr = 1 |
| Opponent × position (H) | `opp_f ** OPP_W`, de-opponenting of matching games and of the anchor | `-opp_pos`: `opp_f = opp_tab = {}` |
| Shot profile (K) | 3PA × f3, pts × fpts^0.4 | `-shot`: `shot = {}` |
| Opponent bigs out | `opp_bigs_factor` on a big's pts/reb | `-opp_bigs` |
| Blowout, history | `min_reg` (`_min_reg`, the `blowout.side_shift` curves) | `-min_reg`: raw (OT-scaled) minutes |
| Blowout, tonight | spread → `side_shift` in `simulate` | `-spread`: 2026-27 only (no spreads before Nov 2026) |
| Own status | `own_status_cut` (Q −1.8, P/Available −0.8 min) | `-status`: 2025-26 only (`status_outcomes_22025`, 1,414 listed games) |
| Hit-rate anchor | `anchored` (`HIST_W` 0.4, matching-game hits when role) | `-anchor`: rung p = simulation only |
| Everything | all of the above | `naive` |

**Not ablated (replay can't reach them, or they are decision rules, not inputs):**
- teammate availability (P(sits), B2B rest, carry-forward, `OUT_P`, uncertainty → confidence): the replay uses who
  actually sat;
- confidence adjustments (c fixed at 0.15; see `confidence_checker.md`);
- the angle H overlay gate / boost, grades, tiers, the `plausible` / rare filters and stars-out: selection rules;
- R/A and P/R lifts: no SGM price history;
- OT scaling, 3P% shrink and lineup news: small or live-only;
- recency half-lives: tuned in `rate_eval.py` / `backtest_context.py`; recency was "the biggest single gain" there
  (`context_model.md`).

## Results: all player-games (stat outcomes, 2024-25 to 2026-27 pooled)

Δ Poisson deviance ×1e-3 per player-game [90% CI]; minutes = Δ MAE.

| variant | pts | reb | ast | 3PM | min |
|---|---|---|---|---|---|
| -lineup_min | −59.0 [−77.0, −41.8] | −17.5 [−24.3, −11.0] | −13.1 [−17.7, −8.7] | −3.5 [−6.5, −0.3] | −0.08 [−0.11, −0.06] |
| -freed | +203.4 [+178.3, +229.6] | +73.7 [+64.7, +82.9] | +48.2 [+42.0, +54.5] | +21.0 [+17.5, +24.7] | +0.27 [+0.24, +0.30] |
| -lineup_rate | −471.3 [−568.3, −380.4] | −158.8 [−193.4, −129.2] | −115.8 [−145.6, −90.0] | −57.0 [−70.1, −44.8] | 0 |
| -lineup_rate, excluding 219 degenerate games | −125.4 [−138.2, −112.0] | −93.0 [−113.0, −75.0] | −62.4 [−77.3, −49.1] | −31.1 [−37.6, −25.0] | 0 |
| -usage | +30.8 [+24.4, +37.7] | +2.9 [+2.1, +3.7] | +8.2 [+6.6, +9.8] | +2.4 [+1.3, +3.5] | 0 |
| -conversion | −0.4 [−0.9, +0.2] | +15.0 [+8.2, +21.7] | +105.4 [+81.9, +131.3] | −0.2 [−0.4, +0.1] | 0 |
| -opp_pos | +17.0 [+13.2, +20.6] | +4.3 [+2.6, +5.9] | +8.2 [+6.7, +9.8] | 0.0 [−0.2, +0.2] | 0 |
| -shot | +1.3 [+0.2, +2.4] | — | — | +3.3 [+2.4, +4.1] | 0 |
| -opp_bigs | +0.4 [−0.8, +1.5] | +0.4 [−0.3, +1.0] | — | −0.1 [−0.2, −0.0] | 0 |
| -min_reg | +3.2 [+0.9, +5.7] | +1.3 [+0.2, +2.4] | +1.3 [+0.5, +2.2] | +0.2 [−0.3, +0.8] | +0.04 [+0.03, +0.04] |
| -status | +0.2 [−0.9, +1.2] | −0.6 [−1.1, −0.1] | −0.2 [−0.6, +0.1] | +0.1 [−0.1, +0.3] | 0.00 |
| -spread | +0.6 [+0.2, +1.0] | 0.0 | 0.0 | +0.1 [+0.0, +0.2] | 0.00 |
| naive | −464.6 [−565.7, −371.7] | −165.7 [−201.7, −135.2] | −96.7 [−126.5, −69.6] | −55.1 [−69.0, −42.4] | −0.05 [−0.08, −0.02] |

### By season (mean Δ, same units)

| variant | pts 24-25 / 25-26 / 26-27 | reb | ast | 3PM |
|---|---|---|---|---|
| -lineup_min | −28.7 / −92.9 / −32.5 | −15.9 / −24.4 / +12.5 | −12.7 / −15.8 / +0.3 | −1.0 / −6.5 / +0.4 |
| -freed | +189.5 / +248.4 / +21.2 | +75.0 / +80.8 / +26.3 | +53.3 / +50.1 / +8.9 | +21.8 / +23.6 / +1.5 |
| -lineup_rate | −536.2 / −470.2 / −117.8 | −134.6 / −200.3 / −55.0 | −98.6 / −147.2 / −30.9 | −65.1 / −53.3 / −33.2 |
| -usage | +31.0 / +36.9 / −4.6 | +2.6 / +3.3 / +2.4 | +10.1 / +7.1 / +4.2 | +3.7 / +1.6 / +0.3 |
| -conversion | +0.1 / −0.8 / −0.9 | **+32.7 / +4.1 / −20.6** | +87.6 / +112.1 / +165.0 | −0.2 / −0.2 / +0.1 |
| -opp_pos | +16.6 / +17.9 / +13.6 | +2.8 / +5.6 / +5.0 | +9.2 / +8.0 / +4.5 | +0.1 / −0.1 / −0.5 |
| -shot | +1.7 / +1.2 / +0.4 | — | — | +3.3 / +3.9 / −0.6 |
| -opp_bigs | −0.1 / +1.0 / −1.1 | −1.6 / +2.5 / −1.2 | — | −0.1 / −0.1 / −0.1 |
| -min_reg | +2.4 / +4.8 / −1.9 | 0.0 / +3.0 / −1.3 | +0.8 / +1.8 / +1.9 | +0.2 / +0.2 / +0.3 |

### Where each group actually acts

The rows above average over every game, including games where the group does nothing. These rows use only the
games where it acts:

| variant | games | pts | reb | ast | 3PM | min |
|---|---|---|---|---|---|---|
| -usage (usage called) | 27,109 | +45.7 [+36.3, +55.6] | +4.3 [+3.1, +5.5] | +12.1 [+9.8, +14.5] | +3.6 [+2.0, +5.1] | 0 |
| -opp_bigs (big, 1+ opposing key big out) | 3,118 | +4.6 [−10.8, +20.1] | +4.5 [−3.7, +13.2] | — | −1.4 [−2.2, −0.5] | 0 |
| -status (listed, played; 2025-26) | 1,414 | +6.2 [−23.2, +37.4] | **−15.9 [−28.1, −3.4]** | −6.2 [−16.0, +3.3] | +3.8 [−2.0, +10.0] | +0.02 [−0.03, +0.07] |
| -freed (fresh: no matching game) | 13,529 | +603 [+536, +674] | +219 [+195, +244] | +143 [+126, +160] | +62 [+53, +73] | +0.80 [+0.73, +0.87] |
| -shot (\|f3 − 1\| ≥ 5%) | 9,126 | +2.3 [−0.1, +4.9] | — | — | +9.8 [+6.5, +13.2] | 0 |
| -spread (2026-27, spreads known) | 3,268 | +7.4 [+3.5, +11.4] | +0.1 [−1.5, +1.7] | −0.2 [−1.4, +0.9] | +1.0 [+0.2, +2.0] | +0.01 [−0.00, +0.02] |

### Minutes: matched vs a plain last-10 average, by matching-game count

| bucket | season | n | full MAE / bias | last-10 MAE / bias | no freed (`base_min`) MAE / bias |
|---|---|---|---|---|---|
| no key absence | 24-25 / 25-26 / 26-27 | 2,630 / 1,971 / 1,182 | **4.03 / 4.29 / 4.08** | 4.22 / 4.48 / 4.24 | same as full |
| fresh (0 matching) | 24-25 / 25-26 / 26-27 | 6,073 / 6,530 / 926 | 5.94 / 5.75 / 5.36 (bias +0.5 / +0.7 / −0.5) | **5.63 / 5.32 / 5.16** (+1.4 / +1.4 / +1.7) | 6.80 / 6.58 / 5.57 (+3.2 / +3.4 / +2.3) |
| 1-2 matching | 24-25 / 25-26 / 26-27 | 4,672 / 5,079 / 716 | 4.95 / 4.96 / 4.63 | **4.91 / 4.88 / 4.62** | same as full |
| 3-7 matching | 24-25 / 25-26 / 26-27 | 3,581 / 3,965 / 429 | **4.32 / 4.32 / 4.19** | 4.43 / 4.40 / 4.22 | same as full |
| 8+ matching | 24-25 / 25-26 | 1,157 / 1,213 | **4.09 / 3.93** | 4.23 / 4.09 | same as full |

Bias here is actual minus projected.

**The freed-minutes estimate helps relative to `base_min`, but `base_min` is the wrong anchor.** It is a full-season,
normal-lineup mean with no recency, and it under-projects fresh absences by about 3 min. A last-10 average beats both,
though it under-projects by about 1.4 min. In a rough check, last-10 plus the freed delta comes in at MAE 5.88 / 5.69
with bias −1.7: the freed delta double-counts once recency is in.

## Results: Sportsbet rungs (2024-25 + 2025-26)

All rungs: 482,479 in 19,059 player-games. Δ log loss ×1e-4 per rung.

| variant | Δ honest [CI] | Δ fitted [CI] | model coef | singles bets / ROI [CI] |
|---|---|---|---|---|
| full | 0 | 0 | 0.082 | 845 / +1.2% [−14.6, +18.3] |
| -lineup_min | +0.99 [−0.73, +2.72] | +0.52 [−0.66, +1.62] | 0.083 | 457 / +2.3% |
| -freed | **+3.30 [+1.59, +4.99]** | **+1.75 [+0.89, +2.60]** | 0.051 | 431 / −3.1% |
| -lineup_rate | +0.44 [−1.12, +1.83] | +0.54 [−0.63, +1.62] | 0.094 | 420 / +18.2% [−7.2, +47.3] |
| -usage | **+1.11 [+0.44, +1.76]** | **+0.56 [+0.13, +0.96]** | 0.072 | 639 / +8.4% |
| -conversion | **+1.44 [+0.70, +2.17]** | **+1.34 [+0.77, +1.93]** | 0.068 | 937 / −0.1% |
| -opp_pos | **+1.52 [+0.79, +2.18]** | **+0.90 [+0.45, +1.33]** | 0.070 | 889 / +2.8% |
| -shot | −0.05 [−0.18, +0.08] | −0.04 [−0.14, +0.05] | 0.082 | 847 / +2.8% |
| -opp_bigs | +0.10 [−0.16, +0.38] | +0.03 [−0.13, +0.19] | 0.082 | 822 / +0.2% |
| -min_reg | **+0.82 [+0.17, +1.47]** | **+0.46 [+0.06, +0.86]** | 0.076 | 799 / −0.7% |
| -status | +0.17 [+0.02, +0.32] | +0.19 [+0.09, +0.29] | 0.081 | 865 / +1.5% |
| -anchor | +0.07 [−1.26, +1.48] | −0.09 [−0.92, +0.76] | 0.078 | 1,002 / −4.4% |
| naive | **+8.69 [+5.86, +11.47]** | **+4.01 [+1.93, +5.95]** | 0.007 | 95 / +21% [−27, +75] |

Notes on the rung table:
- Log loss of the raw model alone: full 0.5998, -lineup_rate 0.5918, -lineup_min 0.5936, naive 0.5952, -anchor
  0.6052; the market alone scores 0.5660. So the lineup features make the raw model *worse calibrated* on its own,
  even though the full set adds a little information next to the market.
- The ROI CIs are ±15-30 points for every variant. No group can be told apart on ROI.

**Role players with a key absence (base < 24 min; 131,588 rungs, 6,922 player-games):**
- Full model: ROI **−35.8%** [−59.4, −11.8] on 257 bets.
- -lineup_rate: fitted Δ **−2.63 [−4.82, −0.43]** (removing it helps), honest −2.76 [−6.05, +0.39], ROI −2.1%
  on 120 bets.
- -lineup_min: fitted Δ +4.12 [+2.16, +6.19] (helps), but honest +0.42 [−4.30, +4.69] (noise).
- -freed: honest +6.8 [+2.3, +11.2] (helps).
- This is the population where grade A ("fresh role player") lives. The replay flags far more fresh absences than
  the injury report would, so read this as a direction, not a size.

## Verdict per group

| Group | Stats | Rungs | Verdict |
|---|---|---|---|
| Conversion (potentials × career rate) | ast +105 (all 3 seasons); reb +15 but unstable (+33 / +4 / −21) | +1.3 to +1.4, clear | **Keep.** Rebound conversion is the weak half (fits the `luck.md` finding). |
| Opponent × position (H) | pts +17, reb +4, ast +8, every season | +0.9 to +1.5, clear | **Keep** |
| Usage | pts +31, ast +8 (2026-27 pts −4.6, noise) | +0.6 to +1.1, clear | **Keep** |
| Blowout history (`min_reg`) | small, positive | +0.5 to +0.8, clear | **Keep** |
| Spread blowout (2026-27 only) | pts +7.4, clear | not testable | Keep (small sample) |
| Freed-minutes estimate | large vs `base_min` | +1.8 to +3.3, clear | Keep the idea; **re-anchor on recent minutes** (last-10 beats it) |
| Lineup minutes | better than last-10 with 3+ matching games, worse with 0-2 | noise; role players +4.1 fitted | **Partly removable:** use matching games only from 3+, else recent form |
| Lineup rates | **hurts** every stat, every season, every bucket | noise; role players **hurts** | **Removable:** use season per-36 × usage (plus opponent), or shrink by minutes, not games |
| Shot profile (K) | 3PM +3.3 (+9.8 where it acts); pts +1.3 | noise (no 3PM rungs) | Keep the 3PM part; the pts factor is negligible |
| Opponent bigs out | noise (where it acts: pts +4.6 [−11, +20], reb +4.5 [−4, +13]) | noise | **Removable** |
| Own status cut | reb −16 where it acts (hurts), pts noise, minutes noise | +0.2, clear | Mixed / noise. Too few listings to tune (1,414). |
| Hit-rate anchor | n/a | noise (−0.1 fitted) | **Removable** after the market blend (it does improve the raw model: 0.5998 vs 0.6052) |

## Bugs found (not fixed: model code is off-limits for this audit)

1. **Unshrunk rates when there is no baseline.**
   - In `analyse`, `blend36` returns the raw matching-sample rate when `prior is None`, even from one game. This
     happens when every game this season had one of tonight's absentees out and last season has fewer than 10 games
     (rookies, early season).
   - Example: Jamison Battle (TOR, 12 Nov 2024), one matching game with 0 pts, gave a projection of 0.0 pts in 14 min.
   - The fallback below only fires on `None`, not on 0.
   - In the replay, 219 player-games (0.5%) project less than half or more than double the season-rate version.
     They account for about 350 of the 471 pts-deviance gap above.
   - Related: rates are shrunk by *games* (`ww.sum()` vs k=3), so 0-minute and 2-minute games count as full games.
2. **0-minute matching samples give NaN rates, and `simulate` then raises.**
   - The error is `ValueError: lam value too large`. Seen for O-M. Prosper (15 Dec 2025) and Josh Dix
     (**6 Nov 2026**). In a live `build()`, this would crash the whole slate for that day.
   - The replay skips those 2 games. Fix: drop `minutes == 0` rows from `sample` / `cur_role` before the rate and
     minutes blends.

## Caveats

- Several constants (OPP_W, PROFILE_PTS_W, RATE_HALF, KEY_SHARE...) were tuned on these same seasons, which flatters
  the full model. 2026-27 is the cleanest out-of-sample season, but it is small (3,268 games, no rungs). The signs
  there agree for opponent × position, usage, conversion (ast), spread and lineup rates.
- The replay uses box-score absences and full-season rotation lists. Selection rules (grades, tiers, overlays,
  `plausible`) are not applied. The market is the Sportsbet price only (live uses the AU median). So the rung tables
  measure information, not the live card's P&L.
- `-lineup_rate` also drops the recency in rates for no-absence games (the last-6 same-lineup sample). The gain there
  (−113 pts) says that recency hurts per-minute rates too, consistent with `rate_eval`'s near-flat half-life.

## Reproduce

```bash
for s in 22024 22025 22026; do for p in 0 1 2; do
  uv run python -m nba_ladders.audit_ablation run --season $s --part $p --nparts 3 &
done; done; wait
uv run python -m nba_ladders.audit_ablation report
```
