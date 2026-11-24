# Confidence Checker: calibration audit (24 Nov 2026)

Read-only audit. No model code was changed and nothing was recalibrated. Reproduce with
`uv run python -m nba_ladders.audit_calibration` (prints the appendix tables; about 70 s). Code:
`src/nba_ladders/audit_calibration.py`.

## Bottom line

1. **The raw model (`p_model`) is miscalibrated in a consistent way, and it is overconfident on the bets we take.**
   - Across all 664k backtest rungs it predicts **too low** from 0% to 80% (actual is 1-6 points higher, and the
     gap is largest at long odds: it says 6.4% and 12.3% hits) and **too high** above 80% (it says 84.5% and 82.8%
     hits; it says 93.2% and 90.5% hits). The recalibration slope is b = 0.85-0.87 in both seasons, meaning its
     probabilities are too spread out.
   - On the rungs where it disagrees with the market enough to make a bet, it is badly **overconfident**. In the
     backtest, rungs with honest EV of 4% or more had a mean model probability of 50% and hit 25% (n=469,
     2025-26). Live, the model expected **75.9 hits from 204 pre-event bets and got 50** (z = -3.9). Its live
     30-40% bucket hit 16% (n=61) and its 60-70% bucket hit 1 of 8. This is the winner's curse: a large gap
     between model and market mostly means the model is wrong.
2. **The market probability (`p_mkt` = 1/price × the price-band hit ratio) is the best-calibrated input.** Every
   bucket is within about 0.2 points in the backtest. The one exception is the 90%+ bucket, which is too low
   (91% predicted, 95% hit). The raw `1/price` is about 4-6 points too high everywhere, because of the bookmaker's
   margin and the long-shot bias on alt overs. Live, `p_mkt` expected 47.1 hits against 50 actual (z = +0.5).
3. **The honest p (market moved 0.15 toward the model) is well calibrated, and the 0.15 confidence does not cost
   anything measurable.**
   - All rungs, 2025-26 out of sample: honest Brier 0.1888 vs market 0.1888. Brier skill is 0.0000 (90% CI
     -0.0007 to +0.0007).
   - Selected rungs (the bets): honest predicted 24.6% and 25.2% hit, while the market predicted 20.1%. Brier
     skill vs the market is +0.019 (CI -0.008 to +0.042).
   - Live: 53.4 expected vs 50 hits (z = -0.55). Honest p has the best live Brier (0.1796) and log loss (0.5377)
     of all the candidates.
   - The model does seem to add a little information where it disagrees, but no result clears noise.
4. **None of the candidate corrections beats the current honest p out of sample by a meaningful margin.** Fitting
   c on 2024-25 gives c = 0.025. The 2025-26 optimum is 0.075, and live c = 0.10 is fractionally better than 0.15.
   All of these differences are 0.0001-0.0002 in log loss. Platt and isotonic fixes to the raw model do not
   transfer across seasons: the base rate moved from 51.7% to 47.7%, so a fix learned on 2024-25 over-predicts
   the 20-50% range in 2025-26.
   - **Recommendation:** keep c = 0.15 for now. Re-test c in {0.05, 0.10, 0.15} on live data once there are about
     500 graded pre-event bets.
   - Never use the raw `p_model` as a probability for staking or display.
5. **Small samples:** every live bucket has fewer than 100 bets. The live 50%+ buckets hold 33 model predictions
   and none from the market or honest p, because the card is almost all long odds. The user's requested 50-60%
   through 90%+ buckets can only be judged on the backtest.

## Data and the "saved before the event" check

| set | what it is | pre-event? |
|---|---|---|
| Backtest `market_backtest.parquet` | 664,048 Sportsbet "X+" rungs (2024-25: 214k, 2025-26: 450k), 23,889 player-games, 252 days; pts / reb / ast / pts+reb only (no 3PM) | **Rebuilt as-at, not saved at the time**. `market_backtest.build` calls `simulate_player(as_of=d)`, which only uses games before day d (`player_history`, `live_luck`, `_reb_table` and the opponent factors all filter `game_date < as_of`). Odds are the snapshot about 2 h before tip. Leaks and caveats are listed below. |
| Live `spots/<day>.parquet` | Bets saved by `spots.save`, graded with `spots.grade_day` (DNP and IF-not-triggered are void). Deduplicated on (day, player, bet), so the same bet at two books counts once. | **Kept only where the file's last-write time is before that game's tip-off** (taken from the commence times in the odds cache). Result: 204 graded bets, 158 player-days, 16 days (4-22 Nov). |

**Live rows excluded:**
- 31 Oct to 2 Nov: replays.
- 4 Nov, 7 Nov and 20 Nov: the files were last written after every tip, so they were re-run after the event.
- Late games only on 15 Nov and 21 Nov: those files were saved after the early tips.
- 23 Nov: no results yet.

The file's last-write time is a lower bound on when the predictions were made. A day that passes the check could
still have been overwritten before tip, which is fine.

**Backtest caveats** (none is in `p_model` itself unless noted):
- `p_book` is `1/price`, **not de-vigged**. These are overs-only ladders, so there is no Under price to strip
  the margin with. `p_us` is null on every row.
- The price-band ratios that turn a price into `p_mkt` (`spots.MKT_PRICE`/`MKT_RATIO`) and `blend_params.json`
  were fit on **both** backtest seasons, so on the backtest they are in-sample. Section C refits the ratio on
  2024-25 only. The out-of-sample market is still well calibrated (largest bucket gap 1.7 points).
- `starter_out` (used by `blend.py` and the `angle` tag) comes from the game's own box score, so it is
  **hindsight**. It is not in `p_model`.
- `player_groups()` (the G/W/B split) uses per-36 rates over every game, including later ones. This is a mild
  look-ahead in the opponent-by-position multiplier.
- `matchup.multipliers` defaults to `season_id="22026"`. As a result, opponent pace and defence are **inactive
  for 2024-25 rungs** (all 1.0). For 2025-26 they are treated as "last season" and regressed. Both seasons show
  the same miscalibration pattern anyway.
- Rungs on one player-game are highly correlated, so the Wilson CIs are too narrow. Bucket tables show
  `player_games` (the independent units), and the main Brier-skill CIs resample whole game days.

## Reliability, requested buckets (backtest pooled; live in brackets)

Actual hit rate vs mean predicted. "Over" means the probability is too high, i.e. it overstates the bet's chance
(overconfident in the Over). "Under" means it is too low.

| bucket | n | raw model pred → actual | market (`p_mkt`) | honest | live raw model (n) | live honest (n) |
|---|---|---|---|---|---|---|
| 0-10% | 40k | 6.4 → **12.3** under | 7.3 → 7.4 | 7.4 → 7.3 | 7.9 → 0 (1) | 8.7 → 0 (9) |
| 10-20% | 81k | 15.2 → **20.4** under | 15.1 → 15.2 | 15.2 → 15.3 | 16.5 → 22 (18) | 16.7 → **5.0 (40) over** |
| 20-30% | 89k | 25.0 → **29.2** under | 24.8 → 24.7 | 25.1 → 25.3 | 25.6 → 23 (44) | 25.2 → 30.8 (91) |
| 30-40% | 84k | 34.9 → 38.1 under | 34.8 → 34.8 | 34.8 → 35.2 | 34.5 → **16.4 (61) over** | 34.3 → 33.3 (51) |
| 40-50% | 77k | 44.9 → 47.9 under | 44.9 → 45.1 | 44.7 → 45.4 | 45.2 → 31.9 (47) | 42.5 → 23.1 (13) |
| 50-60% | 73k | 55.0 → 58.1 under | 55.1 → 55.2 | 55.0 → 55.6 | 54.9 → 34.8 (23) | none |
| 60-70% | 74k | 65.0 → 67.6 under | 65.0 → 64.9 | 65.1 → 65.8 | 64.6 → **12.5 (8) over** | none |
| 70-80% | 73k | 74.9 → 75.8 | 74.7 → 74.5 | 75.0 → 75.5 | 75.0 → 100 (2) | none |
| 80-90% | 56k | 84.5 → **82.8 over** | 84.1 → 84.3 | 84.0 → 84.7 | none | none |
| 90%+ | 16k | 93.2 → **90.5 over** | 91.3 → **94.7 under** | 91.4 → 94.2 under | none | none |

- The backtest rows have 7k-22k player-games per bucket. With that much data every gap above about 0.5 points is
  statistically real, so I bolded only gaps of 2 points or more. Every live bucket is a SMALL sample.
- Raw `1/price` (vigged) is 3-6 points too high in every bucket, e.g. it says 84.8% and 79.0% hits.

**By stat (raw model, pooled):**
- pts+reb is the worst: slope 0.76-0.82; it says 7% and 19% hits; it says 92% and 84.5% hits.
- pts: slope 0.84-0.87.
- ast: slope 0.88-0.94; above 80% it is fine.
- reb is the best calibrated: slope 0.91-0.94, with gaps of 1-3 points.
- The market and honest p are within about 0.5 points for every stat.

**By price band:**
- The raw model is too low at short prices ($1.50 or less: 72.5% vs 77.0%; $1.50-2: 50.2% vs 54.4%) and slightly
  too high on long shots ($10+: 6.8% vs 6.0%).
- `p_mkt` is within 0.2 points in every band.

## Brier score and skill (backtest by season; live)

BSS is Brier skill: 1 - Brier / Brier of the baseline. Positive means better than the baseline.

| set | predictor | Brier | log loss | BSS vs market | BSS vs base rate per stat | slope b |
|---|---|---|---|---|---|---|
| 2024-25 | raw model | 0.2006 | 0.5882 | -0.049 | +0.192 | 0.85 |
| | 1/price | 0.1926 | 0.5684 | -0.007 | +0.225 | 0.94 |
| | market `p_mkt` | 0.1912 | 0.5639 | 0 | +0.230 | 1.02 |
| | honest | 0.1914 | 0.5644 | -0.001 | +0.229 | 1.02 |
| 2025-26 | raw model | 0.1983 | 0.5841 | -0.051 | +0.210 | 0.87 |
| | 1/price | 0.1911 | 0.5667 | -0.013 | +0.239 | 0.93 |
| | market `p_mkt` | 0.1887 | 0.5591 | 0 | +0.249 | 1.00 |
| | honest | 0.1888 | 0.5594 | -0.001 | +0.248 | 1.01 |
| live (204) | raw model | 0.2050 | 0.5992 | -0.133 | +0.070 | 0.45 |
| | bet price 1/price | 0.1798 | 0.5391 | +0.006 | +0.184 | 1.03 |
| | market `p_mkt` | 0.1809 | 0.5397 | 0 | +0.179 | 0.93 |
| | honest p (saved) | 0.1796 | 0.5377 | +0.007 | +0.185 | 1.04 |

- The base rate per stat comes from 2024-25. Live uses the backtest rate for pts/reb/ast and its own in-sample
  rate for 3PM and SGMs.
- Everything beats the base rate. Only the market and honest p are competitive with each other.
- The raw model's live slope of 0.45 is the selection effect described in Bottom line 1.

**Live by stat (hits / model expected / honest expected):**
- reb: 19 / 23.9 / 16.5
- ast: 13 / 15.0 / 13.1
- pts: 11 / 20.5 / 14.0
- 3PM: 2 / 5.5 / 3.9
- SGM: 5 / 11.0 / 5.9

The model's overconfidence is worst on points and SGMs.

**Live by grade:**
- A: 5/19 (honest 5.3)
- B: 10/39 (10.7)
- C: 12/40 (10.7)
- IF: 8/25 (6.8)
- Price plays (PP): 0/12 (3.2)

## Proposed corrections, tested out of sample only (none applied)

All candidates were fit on 2024-25 and scored on 2025-26 (450k rungs). BSS is measured against the market with
the ratio refit on 2024-25. The CI resamples game days.

| candidate | 2025-26 Brier | log loss | BSS vs market [90% CI] | largest bucket gap | live log loss (n=204) |
|---|---|---|---|---|---|
| raw model | 0.1983 | 0.5841 | -0.050 [-0.055, -0.045] | 5.9 pts | 0.5992 |
| C1 Platt on model (a=0.135, b=0.854) | 0.1973 | 0.5803 | -0.045 | 3.6 | 0.6252 (worse) |
| C2 Platt per stat | 0.1974 | 0.5802 | -0.045 | 3.4 | |
| C3 isotonic on model | 0.1972 | 0.5797 | -0.044 | 2.5 | 0.6175 (worse) |
| market, ratio refit 24-25 | 0.1888 | 0.5595 | 0 | 1.7 | 0.5397 (in-use ratio) |
| honest c=0.15 (current) | 0.1888 | 0.5594 | -0.000 [-0.001, +0.001] | 1.2 | **0.5377** (as saved) |
| C4 honest, c fit on 24-25 = 0.025 | 0.1888 | 0.5594 | +0.0002 [+0.0001, +0.0003] | 1.5 | 0.5394 |
| C5 Platt on honest (b=1.01) | 0.1889 | 0.5596 | -0.000 | 1.4 | 0.5378 |
| C6 logistic blend (book + model) | 0.1889 | 0.5601 | -0.001 | 3.0 | |
| C7 `blend.py` design refit on 24-25 (uses hindsight `starter_out`) | 0.1890 | 0.5602 | -0.001 | 2.9 | |

**How log loss changes with confidence c:**
- 2024-25: flat from 0 to 0.05 (0.56366), then rises (0.15: 0.56403; 0.30: 0.56546).
- 2025-26: lowest at c = 0.075-0.10 (0.55931), and 0.15 gives 0.55945.
- Live: c = 0 gives 0.5397, 0.10 gives 0.5392, and 0.25 gives 0.5417. The honest p as saved gives 0.5377: it used
  a variable c (0.18-0.35 before 14 Nov, 0.08-0.15 since) plus the anchored model.

**On the rungs a c = 0.15 rule would list (2025-26, n=469, average price $5.07):**
- Raw model: predicted 50.0%, hit 25.2%.
- Platt on the model: predicted 53.3%, worse. This shows that fixing the raw model's level does not fix its
  confidence where it disagrees with the market.
- Market: predicted 20.1%.
- Honest c=0.15: predicted 24.6%.
- Honest with c=0.025: predicted 20.9%.
- Flat-stake ROI was +4.6% (2024-25: +7.6%, n=103). The CIs include zero.

**Proposals, to test on later data before adopting any:**
1. **Keep the market-first honest p.** Never show or stake on raw `p_model`. If a raw-model column must be shown,
   label it "uncalibrated".
2. **Pre-register a live test of c in {0.05, 0.10, 0.15}.** Score the saved `p_model` and `p_mkt` on graded
   pre-event bets from 24 Nov onward. Decide at about 500 bets, or sooner if c = 0.15 falls behind by more than
   0.005 log loss. The current evidence (2025-26 best at 0.075-0.10, live best at 0.10) points slightly lower, but
   the gaps are far below noise.
3. **The 90%+ market bucket hits 94.7% against 91.3% predicted**, because `p_mkt` is capped at 0.99 and the
   smallest price-band ratio is 0.934. A separate ratio for prices of $1.15 or less would fix it. This matters only
   for SGM legs, since singles below $1.50 are not bet. Test it on 2026-27 rungs.
4. **Price-band ratio:** refit it on rolling past seasons only (for example 2025-26 for 2026-27) and compare it
   against the current pooled table on live `p_mkt`. The 2024-25-only refit differs at $4.50 (0.903 vs 0.820), so
   the table is noisy at the band edges.
5. **Model internals (diagnostic, not a probability fix):** the systematic under-prediction below 80% and the
   too-low slope on pts+reb suggest the simulated point and P+R distributions are too narrow or centred low on
   overs. Keep that for the simulator's own backtest (`docs/simulator.md`).
6. **Process fix:** save each slate's parquet to a write-once path, or store a `saved_at` column, so re-runs
   after tip-off don't overwrite the pre-event record. Re-runs did that on 4, 7 and 20 Nov.

## Appendix: full tables (generated)

## A. Backtest (Sportsbet rungs, 2024-26)

664,048 rungs, 23,889 player-games, 252 days. Base rate per stat (2024-25, used as the naive baseline for both seasons): ast 0.555, pts 0.514, pts+reb 0.554, reb 0.452.

### A1. Reliability by 10-point bucket (both seasons pooled)

**raw model** (`p_model`)

| bucket | n | player_games | mean_pred | actual | ci_lo | ci_hi | gap | flag |
|---|---|---|---|---|---|---|---|---|
| 0-10% | 40,454 | 16,540 | 0.064 | 0.123 | 0.120 | 0.126 | 0.059 | UNDER (predicts too low) |
| 10-20% | 80,706 | 21,686 | 0.152 | 0.204 | 0.201 | 0.207 | 0.052 | UNDER (predicts too low) |
| 20-30% | 89,232 | 21,923 | 0.250 | 0.292 | 0.289 | 0.295 | 0.042 | UNDER (predicts too low) |
| 30-40% | 84,083 | 21,895 | 0.349 | 0.381 | 0.378 | 0.385 | 0.032 | UNDER (predicts too low) |
| 40-50% | 77,394 | 21,563 | 0.449 | 0.479 | 0.475 | 0.482 | 0.029 | UNDER (predicts too low) |
| 50-60% | 73,402 | 21,271 | 0.550 | 0.581 | 0.578 | 0.585 | 0.031 | UNDER (predicts too low) |
| 60-70% | 73,827 | 21,091 | 0.650 | 0.676 | 0.672 | 0.679 | 0.026 | UNDER (predicts too low) |
| 70-80% | 72,615 | 20,350 | 0.749 | 0.758 | 0.755 | 0.762 | 0.009 | UNDER (predicts too low) |
| 80-90% | 55,987 | 17,851 | 0.845 | 0.828 | 0.825 | 0.831 | -0.017 | OVER (predicts too high) |
| 90%+ | 16,348 | 9,084 | 0.932 | 0.905 | 0.900 | 0.909 | -0.027 | OVER (predicts too high) |

**book 1/price (vigged)** (`p_book`)

| bucket | n | player_games | mean_pred | actual | ci_lo | ci_hi | gap | flag |
|---|---|---|---|---|---|---|---|---|
| 0-10% | 11,039 | 9,560 | 0.085 | 0.058 | 0.053 | 0.062 | -0.028 | OVER (predicts too high) |
| 10-20% | 58,797 | 22,279 | 0.157 | 0.124 | 0.121 | 0.126 | -0.034 | OVER (predicts too high) |
| 20-30% | 80,134 | 22,034 | 0.253 | 0.213 | 0.211 | 0.216 | -0.040 | OVER (predicts too high) |
| 30-40% | 83,586 | 21,805 | 0.346 | 0.305 | 0.301 | 0.308 | -0.041 | OVER (predicts too high) |
| 40-50% | 80,013 | 21,738 | 0.448 | 0.403 | 0.399 | 0.406 | -0.045 | OVER (predicts too high) |
| 50-60% | 72,678 | 21,362 | 0.549 | 0.508 | 0.504 | 0.512 | -0.041 | OVER (predicts too high) |
| 60-70% | 67,741 | 21,223 | 0.653 | 0.609 | 0.606 | 0.613 | -0.043 | OVER (predicts too high) |
| 70-80% | 66,967 | 21,063 | 0.749 | 0.697 | 0.693 | 0.700 | -0.052 | OVER (predicts too high) |
| 80-90% | 90,168 | 21,294 | 0.848 | 0.790 | 0.788 | 0.793 | -0.058 | OVER (predicts too high) |
| 90%+ | 52,925 | 19,192 | 0.932 | 0.880 | 0.877 | 0.883 | -0.052 | OVER (predicts too high) |

**market (ratio-calibrated)** (`p_mkt`)

| bucket | n | player_games | mean_pred | actual | ci_lo | ci_hi | gap | flag |
|---|---|---|---|---|---|---|---|---|
| 0-10% | 24,198 | 17,212 | 0.073 | 0.074 | 0.070 | 0.077 | 0.000 | ok |
| 10-20% | 72,315 | 22,301 | 0.151 | 0.152 | 0.149 | 0.155 | 0.001 | ok |
| 20-30% | 87,821 | 22,200 | 0.248 | 0.247 | 0.244 | 0.250 | -0.001 | ok |
| 30-40% | 88,150 | 21,911 | 0.348 | 0.348 | 0.344 | 0.351 | -0.000 | ok |
| 40-50% | 72,392 | 21,468 | 0.449 | 0.451 | 0.447 | 0.454 | 0.002 | ok |
| 50-60% | 71,076 | 21,275 | 0.551 | 0.552 | 0.548 | 0.555 | 0.001 | ok |
| 60-70% | 68,791 | 21,252 | 0.650 | 0.649 | 0.646 | 0.653 | -0.001 | ok |
| 70-80% | 83,865 | 21,439 | 0.747 | 0.745 | 0.742 | 0.748 | -0.002 | ok |
| 80-90% | 86,920 | 21,374 | 0.841 | 0.843 | 0.840 | 0.845 | 0.001 | ok |
| 90%+ | 8,520 | 7,090 | 0.913 | 0.947 | 0.942 | 0.951 | 0.033 | UNDER (predicts too low) |

**honest (0.15 to model)** (`honest`)

| bucket | n | player_games | mean_pred | actual | ci_lo | ci_hi | gap | flag |
|---|---|---|---|---|---|---|---|---|
| 0-10% | 24,117 | 17,065 | 0.074 | 0.073 | 0.070 | 0.076 | -0.001 | ok |
| 10-20% | 74,631 | 22,304 | 0.152 | 0.153 | 0.150 | 0.155 | 0.000 | ok |
| 20-30% | 91,874 | 22,215 | 0.251 | 0.253 | 0.250 | 0.256 | 0.002 | ok |
| 30-40% | 81,643 | 21,860 | 0.348 | 0.352 | 0.349 | 0.355 | 0.004 | UNDER (predicts too low) |
| 40-50% | 76,784 | 21,596 | 0.447 | 0.454 | 0.450 | 0.457 | 0.007 | UNDER (predicts too low) |
| 50-60% | 70,331 | 21,323 | 0.550 | 0.556 | 0.553 | 0.560 | 0.006 | UNDER (predicts too low) |
| 60-70% | 74,549 | 21,392 | 0.651 | 0.658 | 0.654 | 0.661 | 0.006 | UNDER (predicts too low) |
| 70-80% | 83,752 | 21,337 | 0.750 | 0.755 | 0.753 | 0.758 | 0.005 | UNDER (predicts too low) |
| 80-90% | 77,170 | 21,030 | 0.840 | 0.847 | 0.844 | 0.849 | 0.006 | UNDER (predicts too low) |
| 90%+ | 9,197 | 7,390 | 0.914 | 0.942 | 0.937 | 0.947 | 0.028 | UNDER (predicts too low) |

### A2. Scores by season (BSS = Brier skill score, 1 - Brier / Brier_ref; slope b < 1 = too extreme)

**2024-25** (n=214,087)

| predictor | n | mean_pred | actual | brier | log_loss | BSS_vs_p_mkt | BSS_vs_base | slope_b | intercept_a |
|---|---|---|---|---|---|---|---|---|---|
| p_model | 214,087 | 0.4888 | 0.5169 | 0.2006 | 0.5882 | -0.0494 | 0.1922 | 0.8541 | 0.1354 |
| p_book | 214,087 | 0.5547 | 0.5169 | 0.1926 | 0.5684 | -0.0072 | 0.2246 | 0.9374 | -0.1891 |
| p_mkt | 214,087 | 0.5087 | 0.5169 | 0.1912 | 0.5639 | 0.0000 | 0.2302 | 1.0177 | 0.0424 |
| honest | 214,087 | 0.5057 | 0.5169 | 0.1914 | 0.5644 | -0.0012 | 0.2293 | 1.0234 | 0.0580 |
| base_rate | 214,087 | 0.5169 | 0.5169 | 0.2484 | 0.6899 | -0.2991 | 0.0000 |  |  |

**2025-26** (n=449,961)

| predictor | n | mean_pred | actual | brier | log_loss | BSS_vs_p_mkt | BSS_vs_base | slope_b | intercept_a |
|---|---|---|---|---|---|---|---|---|---|
| p_model | 449,961 | 0.4489 | 0.4772 | 0.1983 | 0.5841 | -0.0509 | 0.2104 | 0.8701 | 0.1227 |
| p_book | 449,961 | 0.5257 | 0.4772 | 0.1911 | 0.5667 | -0.0128 | 0.2390 | 0.9338 | -0.2536 |
| p_mkt | 449,961 | 0.4803 | 0.4772 | 0.1887 | 0.5591 | 0.0000 | 0.2486 | 0.9993 | -0.0166 |
| honest | 449,961 | 0.4756 | 0.4772 | 0.1888 | 0.5594 | -0.0006 | 0.2482 | 1.0113 | 0.0092 |
| base_rate | 449,961 | 0.5199 | 0.4772 | 0.2511 | 0.6954 | -0.3309 | 0.0000 |  |  |

### A3. By stat (2025-26 = out-of-sample season for the base rate)

| stat | season | n | actual | mean_p_model | mean_p_book | mean_p_mkt | mean_honest | brier_p_model | brier_p_book | brier_p_mkt | brier_honest | brier_base_rate | slope_model |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ast | 2024-25 | 25,545 | 0.5549 | 0.5393 | 0.5861 | 0.5384 | 0.5385 | 0.1719 | 0.1666 | 0.1659 | 0.1658 | 0.2470 | 0.9402 |
| ast | 2025-26 | 44,780 | 0.4856 | 0.4532 | 0.5265 | 0.4809 | 0.4767 | 0.1934 | 0.1854 | 0.1837 | 0.1839 | 0.2546 | 0.8764 |
| pts | 2024-25 | 94,141 | 0.5141 | 0.4815 | 0.5497 | 0.5039 | 0.5006 | 0.2045 | 0.1958 | 0.1945 | 0.1948 | 0.2498 | 0.8391 |
| pts | 2025-26 | 179,349 | 0.4859 | 0.4525 | 0.5338 | 0.4882 | 0.4829 | 0.1985 | 0.1905 | 0.1882 | 0.1883 | 0.2506 | 0.8727 |
| pts+reb | 2024-25 | 53,121 | 0.5544 | 0.5199 | 0.5960 | 0.5488 | 0.5445 | 0.2179 | 0.2066 | 0.2049 | 0.2055 | 0.2470 | 0.7568 |
| pts+reb | 2025-26 | 145,167 | 0.4913 | 0.4601 | 0.5442 | 0.4980 | 0.4923 | 0.2089 | 0.2002 | 0.1974 | 0.1976 | 0.2539 | 0.8175 |
| reb | 2024-25 | 41,280 | 0.4515 | 0.4341 | 0.4934 | 0.4495 | 0.4472 | 0.1873 | 0.1833 | 0.1815 | 0.1814 | 0.2477 | 0.9141 |
| reb | 2025-26 | 80,665 | 0.4278 | 0.4185 | 0.4741 | 0.4305 | 0.4287 | 0.1815 | 0.1792 | 0.1769 | 0.1767 | 0.2453 | 0.9368 |

By stat, reliability of the raw model (pooled seasons):

*ast*

| bucket | n | mean_pred | actual | ci_lo | ci_hi | flag |
|---|---|---|---|---|---|---|
| 0-10% | 4,474 | 0.064 | 0.133 | 0.123 | 0.143 | UNDER (predicts too low) |
| 10-20% | 9,281 | 0.152 | 0.192 | 0.184 | 0.200 | UNDER (predicts too low) |
| 20-30% | 8,715 | 0.249 | 0.287 | 0.277 | 0.296 | UNDER (predicts too low) |
| 30-40% | 7,602 | 0.348 | 0.375 | 0.365 | 0.386 | UNDER (predicts too low) |
| 40-50% | 7,169 | 0.449 | 0.467 | 0.456 | 0.479 | UNDER (predicts too low) |
| 50-60% | 6,820 | 0.551 | 0.583 | 0.572 | 0.595 | UNDER (predicts too low) |
| 60-70% | 7,129 | 0.650 | 0.673 | 0.662 | 0.684 | UNDER (predicts too low) |
| 70-80% | 7,205 | 0.749 | 0.768 | 0.758 | 0.777 | UNDER (predicts too low) |
| 80-90% | 7,328 | 0.850 | 0.851 | 0.843 | 0.859 | ok |
| 90%+ | 4,602 | 0.938 | 0.934 | 0.927 | 0.941 | ok |

*pts*

| bucket | n | mean_pred | actual | ci_lo | ci_hi | flag |
|---|---|---|---|---|---|---|
| 0-10% | 17,092 | 0.063 | 0.119 | 0.114 | 0.124 | UNDER (predicts too low) |
| 10-20% | 31,235 | 0.152 | 0.209 | 0.205 | 0.214 | UNDER (predicts too low) |
| 20-30% | 36,349 | 0.251 | 0.301 | 0.296 | 0.305 | UNDER (predicts too low) |
| 30-40% | 35,425 | 0.349 | 0.388 | 0.383 | 0.393 | UNDER (predicts too low) |
| 40-50% | 32,704 | 0.450 | 0.487 | 0.481 | 0.492 | UNDER (predicts too low) |
| 50-60% | 31,013 | 0.550 | 0.588 | 0.582 | 0.593 | UNDER (predicts too low) |
| 60-70% | 30,977 | 0.650 | 0.680 | 0.675 | 0.686 | UNDER (predicts too low) |
| 70-80% | 30,005 | 0.749 | 0.759 | 0.754 | 0.764 | UNDER (predicts too low) |
| 80-90% | 22,145 | 0.845 | 0.831 | 0.826 | 0.836 | OVER (predicts too high) |
| 90%+ | 6,545 | 0.931 | 0.905 | 0.897 | 0.912 | OVER (predicts too high) |

*pts+reb*

| bucket | n | mean_pred | actual | ci_lo | ci_hi | flag |
|---|---|---|---|---|---|---|
| 0-10% | 6,212 | 0.070 | 0.193 | 0.183 | 0.203 | UNDER (predicts too low) |
| 10-20% | 21,571 | 0.155 | 0.231 | 0.226 | 0.237 | UNDER (predicts too low) |
| 20-30% | 27,762 | 0.250 | 0.299 | 0.293 | 0.304 | UNDER (predicts too low) |
| 30-40% | 26,719 | 0.349 | 0.388 | 0.382 | 0.393 | UNDER (predicts too low) |
| 40-50% | 24,787 | 0.449 | 0.481 | 0.475 | 0.488 | UNDER (predicts too low) |
| 50-60% | 23,945 | 0.550 | 0.581 | 0.575 | 0.588 | UNDER (predicts too low) |
| 60-70% | 24,103 | 0.650 | 0.676 | 0.670 | 0.681 | UNDER (predicts too low) |
| 70-80% | 23,799 | 0.750 | 0.756 | 0.751 | 0.762 | UNDER (predicts too low) |
| 80-90% | 17,008 | 0.843 | 0.811 | 0.805 | 0.816 | OVER (predicts too high) |
| 90%+ | 2,382 | 0.920 | 0.845 | 0.830 | 0.859 | OVER (predicts too high) |

*reb*

| bucket | n | mean_pred | actual | ci_lo | ci_hi | flag |
|---|---|---|---|---|---|---|
| 0-10% | 12,676 | 0.064 | 0.092 | 0.087 | 0.097 | UNDER (predicts too low) |
| 10-20% | 18,619 | 0.150 | 0.170 | 0.164 | 0.175 | UNDER (predicts too low) |
| 20-30% | 16,406 | 0.249 | 0.262 | 0.255 | 0.269 | UNDER (predicts too low) |
| 30-40% | 14,337 | 0.348 | 0.357 | 0.349 | 0.365 | UNDER (predicts too low) |
| 40-50% | 12,734 | 0.449 | 0.459 | 0.451 | 0.468 | UNDER (predicts too low) |
| 50-60% | 11,624 | 0.550 | 0.563 | 0.554 | 0.572 | UNDER (predicts too low) |
| 60-70% | 11,618 | 0.650 | 0.665 | 0.656 | 0.673 | UNDER (predicts too low) |
| 70-80% | 11,606 | 0.750 | 0.757 | 0.749 | 0.764 | ok |
| 80-90% | 9,506 | 0.845 | 0.836 | 0.829 | 0.844 | OVER (predicts too high) |
| 90%+ | 2,819 | 0.931 | 0.907 | 0.895 | 0.917 | OVER (predicts too high) |

### A4. By rung price band (pooled)

| price | n | actual | ci_lo | ci_hi | mean_p_model | mean_p_book | mean_p_mkt | mean_honest | brier_model | brier_mkt | brier_honest |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <1.50 | 232,022 | 0.7697 | 0.7680 | 0.7714 | 0.7247 | 0.8235 | 0.7687 | 0.7621 | 0.1811 | 0.1705 | 0.1706 |
| 1.50-2 | 114,803 | 0.5441 | 0.5413 | 0.5470 | 0.5016 | 0.5854 | 0.5424 | 0.5363 | 0.2594 | 0.2460 | 0.2462 |
| 2-3 | 134,105 | 0.3744 | 0.3718 | 0.3770 | 0.3514 | 0.4179 | 0.3750 | 0.3714 | 0.2428 | 0.2320 | 0.2322 |
| 3-5 | 109,800 | 0.2334 | 0.2309 | 0.2359 | 0.2275 | 0.2744 | 0.2332 | 0.2323 | 0.1839 | 0.1777 | 0.1777 |
| 5-10 | 60,097 | 0.1281 | 0.1255 | 0.1308 | 0.1318 | 0.1617 | 0.1279 | 0.1285 | 0.1141 | 0.1111 | 0.1111 |
| 10+ | 13,221 | 0.0595 | 0.0556 | 0.0637 | 0.0683 | 0.0876 | 0.0611 | 0.0622 | 0.0572 | 0.0560 | 0.0560 |

### A5. The rungs the live process would list (honest EV >= 4% at Sportsbet's price)

n=224 (107 player-games).

**raw model**

| bucket | n | player_games | mean_pred | actual | ci_lo | ci_hi | gap | flag |
|---|---|---|---|---|---|---|---|---|
| 20-30% | 17 | 16 | 0.278 | 0.059 | 0.010 | 0.270 | -0.219 | OVER (predicts too high); SMALL n |
| 30-40% | 50 | 50 | 0.354 | 0.080 | 0.032 | 0.188 | -0.274 | OVER (predicts too high); SMALL n |
| 40-50% | 32 | 29 | 0.450 | 0.094 | 0.032 | 0.242 | -0.356 | OVER (predicts too high); SMALL n |
| 50-60% | 50 | 34 | 0.550 | 0.240 | 0.143 | 0.374 | -0.310 | OVER (predicts too high); SMALL n |
| 60-70% | 41 | 28 | 0.645 | 0.195 | 0.102 | 0.340 | -0.450 | OVER (predicts too high); SMALL n |
| 70-80% | 20 | 12 | 0.748 | 0.550 | 0.342 | 0.742 | -0.198 | OVER (predicts too high); SMALL n |
| 80-90% | 10 | 3 | 0.841 | 0.900 | 0.596 | 0.982 | 0.059 | ok; SMALL n |
| 90%+ | 4 | 3 | 0.922 | 1.000 | 0.510 | 1.000 | 0.078 | ok; SMALL n |

**market (ratio-calibrated)**

| bucket | n | player_games | mean_pred | actual | ci_lo | ci_hi | gap | flag |
|---|---|---|---|---|---|---|---|---|
| 0-10% | 46 | 44 | 0.077 | 0.043 | 0.012 | 0.145 | -0.034 | ok; SMALL n |
| 10-20% | 94 | 69 | 0.141 | 0.138 | 0.083 | 0.222 | -0.003 | ok; SMALL n |
| 20-30% | 54 | 34 | 0.238 | 0.352 | 0.238 | 0.485 | 0.114 | UNDER (predicts too low); SMALL n |
| 30-40% | 26 | 17 | 0.335 | 0.538 | 0.355 | 0.712 | 0.204 | UNDER (predicts too low); SMALL n |
| 40-50% | 3 | 2 | 0.443 | 1.000 | 0.438 | 1.000 | 0.557 | ok; SMALL n |
| 50-60% | 1 | 1 | 0.501 | 1.000 | 0.207 | 1.000 | 0.499 | ok; SMALL n |

**honest (0.15 to model)**

| bucket | n | player_games | mean_pred | actual | ci_lo | ci_hi | gap | flag |
|---|---|---|---|---|---|---|---|---|
| 0-10% | 10 | 10 | 0.090 | 0.100 | 0.018 | 0.404 | 0.010 | ok; SMALL n |
| 10-20% | 91 | 79 | 0.148 | 0.099 | 0.053 | 0.177 | -0.049 | ok; SMALL n |
| 20-30% | 71 | 45 | 0.250 | 0.197 | 0.121 | 0.304 | -0.053 | ok; SMALL n |
| 30-40% | 35 | 24 | 0.345 | 0.429 | 0.280 | 0.591 | 0.083 | ok; SMALL n |
| 40-50% | 13 | 9 | 0.421 | 0.692 | 0.424 | 0.873 | 0.271 | UNDER (predicts too low); SMALL n |
| 50-60% | 4 | 2 | 0.526 | 1.000 | 0.510 | 1.000 | 0.474 | ok; SMALL n |

| predictor | n | mean_pred | actual | brier | log_loss | BSS_vs_p_mkt | BSS_vs_base | slope_b | intercept_a |
|---|---|---|---|---|---|---|---|---|---|
| p_model | 224 | 0.5260 | 0.2321 | 0.2281 | 0.6441 | -0.4656 | 0.0997 | 1.7359 | -1.7691 |
| p_book | 224 | 0.2150 | 0.2321 | 0.1524 | 0.4718 | 0.0205 | 0.3983 | 1.9344 | 1.1885 |
| p_mkt | 224 | 0.1794 | 0.2321 | 0.1556 | 0.4772 | 0.0000 | 0.3857 | 1.7893 | 1.4433 |
| honest | 224 | 0.2314 | 0.2321 | 0.1502 | 0.4679 | 0.0348 | 0.4071 | 2.0349 | 1.0991 |
| base_rate | 224 | 0.5110 | 0.2321 | 0.2533 | 0.6998 | -0.6279 | 0.0000 |  |  |

## B. Live slates (saved before tip-off)

| day | saved_utc | first_tip_utc | rows | graded | pre_event | status |
|---|---|---|---|---|---|---|
| 2026-10-31 | 11-05 21:26 | 10-31 19:10 | 17 | 0 | 0 | replay (before LIVE_FROM) |
| 2026-11-01 | 11-05 21:26 | 11-01 20:40 | 3 | 0 | 0 | replay (before LIVE_FROM) |
| 2026-11-02 | 11-05 21:26 | 11-03 00:10 | 26 | 0 | 0 | replay (before LIVE_FROM) |
| 2026-11-04 | 11-05 06:50 | 11-05 00:00 | 7 | 6 | 0 | saved after every tip: excluded |
| 2026-11-05 | 11-05 21:49 | 11-06 02:10 | 1 | 1 | 1 | all pre-event |
| 2026-11-06 | 11-06 20:53 | 11-07 00:10 | 19 | 16 | 16 | all pre-event |
| 2026-11-07 | 11-08 08:24 | 11-07 22:10 | 14 | 14 | 0 | saved after every tip: excluded |
| 2026-11-08 | 11-08 22:04 | 11-08 20:40 | 9 | 6 | 6 | all pre-event |
| 2026-11-09 | 11-09 21:22 | 11-10 00:10 | 21 | 17 | 17 | all pre-event |
| 2026-11-10 | 11-10 21:17 | 11-11 00:40 | 11 | 10 | 10 | all pre-event |
| 2026-11-11 | 11-11 21:12 | 11-12 00:10 | 14 | 13 | 13 | all pre-event |
| 2026-11-12 | 11-12 22:17 | 11-13 00:10 | 9 | 9 | 9 | all pre-event |
| 2026-11-13 | 11-13 23:28 | 11-14 00:10 | 66 | 60 | 60 | all pre-event |
| 2026-11-14 | 11-14 21:57 | 11-15 00:10 | 14 | 10 | 10 | all pre-event |
| 2026-11-15 | 11-16 01:04 | 11-15 18:10 | 9 | 9 | 5 | partly after tip |
| 2026-11-16 | 11-16 23:14 | 11-17 00:10 | 12 | 9 | 9 | all pre-event |
| 2026-11-17 | 11-17 23:46 | 11-18 00:40 | 10 | 9 | 9 | all pre-event |
| 2026-11-18 | 11-18 22:10 | 11-19 00:10 | 10 | 9 | 9 | all pre-event |
| 2026-11-19 | 11-20 00:42 | 11-20 01:10 | 11 | 11 | 11 | all pre-event |
| 2026-11-20 | 11-21 05:45 | 11-21 00:10 | 5 | 5 | 0 | saved after every tip: excluded |
| 2026-11-21 | 11-21 22:38 | 11-21 18:10 | 13 | 12 | 10 | partly after tip |
| 2026-11-22 | 11-22 22:42 | 11-22 23:10 | 11 | 11 | 11 | all pre-event |
| 2026-11-23 | 11-23 09:21 | 11-24 00:10 | 12 | 0 | 0 | no results yet |

204 graded pre-event bets (158 player-days, 16 days); stat mix: 3pm 20, SGM 31, ast 48, pts 44, reb 61.

**raw model (anchored)** (`p_model`)

| bucket | n | player_games | mean_pred | actual | ci_lo | ci_hi | gap | flag |
|---|---|---|---|---|---|---|---|---|
| 0-10% | 1 | 1 | 0.079 | 0.000 | 0.000 | 0.793 | -0.079 | ok; SMALL n |
| 10-20% | 18 | 18 | 0.165 | 0.222 | 0.090 | 0.452 | 0.057 | ok; SMALL n |
| 20-30% | 44 | 44 | 0.256 | 0.227 | 0.128 | 0.370 | -0.029 | ok; SMALL n |
| 30-40% | 61 | 54 | 0.345 | 0.164 | 0.092 | 0.276 | -0.181 | OVER (predicts too high); SMALL n |
| 40-50% | 47 | 45 | 0.452 | 0.319 | 0.204 | 0.462 | -0.132 | ok; SMALL n |
| 50-60% | 23 | 23 | 0.549 | 0.348 | 0.188 | 0.551 | -0.202 | ok; SMALL n |
| 60-70% | 8 | 7 | 0.646 | 0.125 | 0.022 | 0.471 | -0.521 | OVER (predicts too high); SMALL n |
| 70-80% | 2 | 2 | 0.750 | 1.000 | 0.342 | 1.000 | 0.250 | ok; SMALL n |

**bet price 1/price** (`p_book`)

| bucket | n | player_games | mean_pred | actual | ci_lo | ci_hi | gap | flag |
|---|---|---|---|---|---|---|---|---|
| 0-10% | 6 | 4 | 0.080 | 0.000 | 0.000 | 0.390 | -0.080 | ok; SMALL n |
| 10-20% | 49 | 45 | 0.154 | 0.184 | 0.100 | 0.314 | 0.030 | ok; SMALL n |
| 20-30% | 97 | 91 | 0.247 | 0.268 | 0.190 | 0.364 | 0.022 | ok; SMALL n |
| 30-40% | 51 | 48 | 0.342 | 0.294 | 0.187 | 0.430 | -0.047 | ok; SMALL n |
| 40-50% | 1 | 1 | 0.400 | 0.000 | 0.000 | 0.793 | -0.400 | ok; SMALL n |

**market (AU median, ratio)** (`p_mkt`)

| bucket | n | player_games | mean_pred | actual | ci_lo | ci_hi | gap | flag |
|---|---|---|---|---|---|---|---|---|
| 0-10% | 13 | 11 | 0.073 | 0.000 | 0.000 | 0.228 | -0.073 | ok; SMALL n |
| 10-20% | 60 | 56 | 0.161 | 0.183 | 0.106 | 0.299 | 0.022 | ok; SMALL n |
| 20-30% | 92 | 85 | 0.248 | 0.293 | 0.210 | 0.393 | 0.045 | ok; SMALL n |
| 30-40% | 37 | 35 | 0.346 | 0.324 | 0.196 | 0.485 | -0.022 | ok; SMALL n |
| 40-50% | 2 | 2 | 0.435 | 0.000 | 0.000 | 0.658 | -0.435 | ok; SMALL n |

**honest p** (`p`)

| bucket | n | player_games | mean_pred | actual | ci_lo | ci_hi | gap | flag |
|---|---|---|---|---|---|---|---|---|
| 0-10% | 9 | 8 | 0.087 | 0.000 | 0.000 | 0.299 | -0.087 | ok; SMALL n |
| 10-20% | 40 | 37 | 0.167 | 0.050 | 0.014 | 0.165 | -0.117 | OVER (predicts too high); SMALL n |
| 20-30% | 91 | 86 | 0.252 | 0.308 | 0.222 | 0.409 | 0.056 | ok; SMALL n |
| 30-40% | 51 | 48 | 0.343 | 0.333 | 0.220 | 0.470 | -0.010 | ok; SMALL n |
| 40-50% | 13 | 12 | 0.425 | 0.231 | 0.082 | 0.503 | -0.194 | ok; SMALL n |

| predictor | n | mean_pred | actual | brier | log_loss | BSS_vs_p_mkt | BSS_vs_base | slope_b | intercept_a |
|---|---|---|---|---|---|---|---|---|---|
| p_model | 204 | 0.3721 | 0.2451 | 0.2050 | 0.5992 | -0.1333 | 0.0695 | 0.4491 | -0.8891 |
| p_book | 204 | 0.2439 | 0.2451 | 0.1798 | 0.5391 | 0.0061 | 0.1840 | 1.0277 | 0.0366 |
| p_mkt | 204 | 0.2310 | 0.2451 | 0.1809 | 0.5397 | 0.0000 | 0.1789 | 0.9257 | -0.0046 |
| p | 204 | 0.2617 | 0.2451 | 0.1796 | 0.5377 | 0.0070 | 0.1847 | 1.0439 | -0.0480 |
| base_rate | 204 | 0.4108 | 0.2451 | 0.2203 | 0.6257 | -0.2179 | 0.0000 |  |  |

Live by stat / kind:

| stat | n | hits | exp_model | exp_mkt | exp_honest | brier_model | brier_mkt | brier_honest |
|---|---|---|---|---|---|---|---|---|
| 3pm | 20 | 2 | 5.470 | 3.848 | 3.855 | 0.100 | 0.098 | 0.098 |
| SGM | 31 | 5 | 11.046 | 4.579 | 5.943 | 0.168 | 0.117 | 0.119 |
| ast | 48 | 13 | 14.971 | 11.450 | 13.138 | 0.225 | 0.195 | 0.194 |
| pts | 44 | 11 | 20.538 | 12.426 | 13.993 | 0.238 | 0.199 | 0.199 |
| reb | 61 | 19 | 23.881 | 14.829 | 16.450 | 0.219 | 0.217 | 0.211 |

Live by grade (card/IF/etc.):

| grade | n | hits | exp_model | exp_mkt | exp_honest |
|---|---|---|---|---|---|
| A | 19 | 5 | 7.7 | 4.5 | 5.3 |
| B | 39 | 10 | 16.4 | 9.0 | 10.7 |
| C | 40 | 12 | 17.1 | 9.4 | 10.7 |
| FI | 25 | 4 | 7.2 | 4.7 | 4.7 |
| FT | 6 | 1 | 1.7 | 1.5 | 1.9 |
| FW | 21 | 7 | 5.3 | 4.7 | 5.4 |
| IF | 25 | 8 | 10.4 | 6.0 | 6.8 |
| NB | 17 | 3 | 5.3 | 4.7 | 4.7 |
| PP | 12 | 0 | 4.9 | 2.7 | 3.2 |

## C. Candidate corrections: fit on 2024-25 only, scored on 2025-26 and live (nothing applied)

Market ratio refit on 2024-25 (vs the in-use table fit on both seasons): $1.24 0.947/0.934, $1.74 0.942/0.929, $2.24 0.919/0.899, $2.76 0.902/0.889, $3.44 0.870/0.856, $4.50 0.903/0.820, $5.62 0.827/0.789, $7.34 0.840/0.792, $9.12 0.747/0.769, $11.79 0.720/0.674

Fitted on 2024-25: Platt model a=0.135 b=0.854; Platt honest a=0.021 b=1.013; 2-feature blend [1, logit book, logit model] = [-0.176, 0.901, 0.04]; confidence minimising 2024-25 log loss = 0.025; per-stat Platt ast (0.10, 0.94), pts (0.15, 0.84), pts+reb (0.17, 0.76), reb (0.08, 0.91)

**2025-26 (out of sample), n=449,961; BSS vs the 2024-25-ratio market, 90% CI by resampling game days**

| candidate | brier | log_loss | BSS_vs_mkt | ci90_lo | ci90_hi | slope_b | max_bucket_gap |
|---|---|---|---|---|---|---|---|
| C0 raw model | 0.1983 | 0.5841 | -0.0501 | -0.0552 | -0.0449 | 0.8701 | 0.0589 |
| C0 book 1/price | 0.1911 | 0.5667 | -0.0121 | -0.0137 | -0.0105 | 0.9338 | 0.0625 |
| C0 market (ratio 24-25) | 0.1888 | 0.5595 | 0.0000 | 0.0000 | 0.0000 | 0.9929 | 0.0167 |
| C0 market (ratio in use, in-sample) | 0.1887 | 0.5591 | 0.0007 | 0.0004 | 0.0011 | 0.9993 | 0.0260 |
| C0 honest c=0.15 (ratio 24-25) | 0.1888 | 0.5594 | -0.0000 | -0.0007 | 0.0007 | 1.0063 | 0.0119 |
| C1 Platt(model) | 0.1973 | 0.5803 | -0.0451 | -0.0492 | -0.0408 | 1.0187 | 0.0365 |
| C2 Platt(model) per stat | 0.1974 | 0.5802 | -0.0453 | -0.0493 | -0.0412 | 1.0324 | 0.0343 |
| C3 isotonic(model) | 0.1972 | 0.5797 | -0.0444 | -0.0485 | -0.0401 | 1.0217 | 0.0246 |
| C4 honest c=0.025 (fit 24-25) | 0.1888 | 0.5594 | 0.0002 | 0.0001 | 0.0003 | 0.9959 | 0.0150 |
| C5 Platt(honest) | 0.1889 | 0.5596 | -0.0003 | -0.0010 | 0.0003 | 0.9931 | 0.0144 |
| C6 blend logit(book)+logit(model) | 0.1889 | 0.5601 | -0.0005 | -0.0008 | -0.0002 | 0.9973 | 0.0302 |
| C7 blend.py design (fit 24-25; uses hindsight starter_out) | 0.1890 | 0.5602 | -0.0008 | -0.0012 | -0.0004 | 0.9967 | 0.0290 |

Confidence curve on 2024-25 (log loss by c): 0.0: 0.56366, 0.05: 0.56366, 0.1: 0.56378, 0.15: 0.56403, 0.2: 0.56439, 0.25: 0.56487, 0.3: 0.56546, 0.35: 0.56617, 0.4: 0.56701, 0.45: 0.56796, 0.5: 0.56903

Same curve on 2025-26 (test): 0.0: 0.55948, 0.05: 0.55932, 0.1: 0.55931, 0.15: 0.55945, 0.2: 0.55971, 0.25: 0.56012, 0.3: 0.56066, 0.35: 0.56133, 0.4: 0.56214, 0.45: 0.56308, 0.5: 0.56416; best c on test = 0.075

Reliability of C1 Platt(model) on 2025-26:

| bucket | n | player_games | mean_pred | actual | ci_lo | ci_hi | gap | flag |
|---|---|---|---|---|---|---|---|---|
| 0-10% | 11,867 | 6,117 | 0.070 | 0.107 | 0.101 | 0.112 | 0.036 | UNDER (predicts too low) |
| 10-20% | 42,500 | 13,103 | 0.155 | 0.160 | 0.156 | 0.163 | 0.004 | UNDER (predicts too low) |
| 20-30% | 61,746 | 14,170 | 0.251 | 0.233 | 0.230 | 0.236 | -0.018 | OVER (predicts too high) |
| 30-40% | 63,729 | 14,399 | 0.350 | 0.326 | 0.323 | 0.330 | -0.024 | OVER (predicts too high) |
| 40-50% | 60,441 | 14,267 | 0.450 | 0.435 | 0.431 | 0.439 | -0.015 | OVER (predicts too high) |
| 50-60% | 57,986 | 14,104 | 0.550 | 0.551 | 0.547 | 0.555 | 0.001 | ok |
| 60-70% | 58,023 | 14,003 | 0.650 | 0.666 | 0.663 | 0.670 | 0.016 | UNDER (predicts too low) |
| 70-80% | 54,653 | 13,463 | 0.749 | 0.761 | 0.758 | 0.765 | 0.013 | UNDER (predicts too low) |
| 80-90% | 33,991 | 11,218 | 0.842 | 0.837 | 0.833 | 0.841 | -0.005 | OVER (predicts too high) |
| 90%+ | 5,025 | 3,566 | 0.923 | 0.899 | 0.890 | 0.907 | -0.024 | OVER (predicts too high) |

Reliability of C0 honest (c=0.15, 2024-25 ratio) on 2025-26:

| bucket | n | player_games | mean_pred | actual | ci_lo | ci_hi | gap | flag |
|---|---|---|---|---|---|---|---|---|
| 0-10% | 14,824 | 10,818 | 0.074 | 0.072 | 0.068 | 0.076 | -0.002 | ok |
| 10-20% | 53,496 | 14,468 | 0.156 | 0.146 | 0.143 | 0.149 | -0.010 | OVER (predicts too high) |
| 20-30% | 68,025 | 14,534 | 0.248 | 0.241 | 0.238 | 0.244 | -0.007 | OVER (predicts too high) |
| 30-40% | 52,285 | 14,088 | 0.348 | 0.343 | 0.339 | 0.347 | -0.005 | OVER (predicts too high) |
| 40-50% | 51,010 | 13,966 | 0.448 | 0.444 | 0.440 | 0.448 | -0.004 | ok |
| 50-60% | 46,263 | 13,860 | 0.550 | 0.547 | 0.542 | 0.551 | -0.004 | ok |
| 60-70% | 48,061 | 13,834 | 0.651 | 0.645 | 0.640 | 0.649 | -0.006 | OVER (predicts too high) |
| 70-80% | 54,272 | 13,866 | 0.750 | 0.743 | 0.740 | 0.747 | -0.007 | OVER (predicts too high) |
| 80-90% | 55,289 | 13,831 | 0.844 | 0.837 | 0.834 | 0.840 | -0.007 | OVER (predicts too high) |
| 90%+ | 6,436 | 5,524 | 0.916 | 0.928 | 0.921 | 0.934 | 0.012 | UNDER (predicts too low) |

**2025-26 rungs a c=0.15 honest EV >= 4% would list (selection bias test)**

| candidate | n | mean_pred | actual | brier | log_loss |
|---|---|---|---|---|---|
| C0 raw model | 469 | 0.5003 | 0.2516 | 0.2346 | 0.6606 |
| C0 market (ratio 24-25) | 469 | 0.2010 | 0.2516 | 0.1756 | 0.5303 |
| C0 honest c=0.15 (ratio 24-25) | 469 | 0.2459 | 0.2516 | 0.1723 | 0.5231 |
| C1 Platt(model) | 469 | 0.5328 | 0.2516 | 0.2515 | 0.6960 |
| C4 honest c=0.025 (fit 24-25) | 469 | 0.2085 | 0.2516 | 0.1748 | 0.5281 |
| C5 Platt(honest) | 469 | 0.2471 | 0.2516 | 0.1722 | 0.5229 |
| C6 blend logit(book)+logit(model) | 469 | 0.2199 | 0.2516 | 0.1743 | 0.5274 |

Selected rungs: avg price $5.07, flat-stake ROI +0.046; honest vs market Brier skill +0.0188 (90% CI -0.0083 to +0.0418, by game day)


**Live 2026-27 (pre-event rows only; corrections fit on 2024-25; SMALL SAMPLE)**

| candidate | subset | n | exp_hits | hits | brier | log_loss |
|---|---|---|---|---|---|---|
| raw model | all | 204 | 75.9062 | 50 | 0.2050 | 0.5992 |
| raw model | singles | 173 | 64.8598 | 45 | 0.2116 | 0.6134 |
| market (in-use ratio) | all | 204 | 47.1325 | 50 | 0.1809 | 0.5397 |
| market (in-use ratio) | singles | 173 | 42.5535 | 45 | 0.1924 | 0.5699 |
| honest p (as saved) | all | 204 | 53.3789 | 50 | 0.1796 | 0.5377 |
| honest p (as saved) | singles | 173 | 47.4359 | 45 | 0.1904 | 0.5642 |
| C1 Platt(model) | all | 204 | 85.4052 | 50 | 0.2174 | 0.6252 |
| C1 Platt(model) | singles | 173 | 72.7888 | 45 | 0.2222 | 0.6352 |
| C3 isotonic(model) | all | 204 | 83.5161 | 50 | 0.2136 | 0.6175 |
| C3 isotonic(model) | singles | 173 | 71.3521 | 45 | 0.2190 | 0.6285 |
| C4 honest c=0.025 | all | 204 | 47.8519 | 50 | 0.1807 | 0.5394 |
| C4 honest c=0.025 | singles | 173 | 43.1111 | 45 | 0.1922 | 0.5692 |
| C5 Platt(honest as saved) | all | 204 | 53.6720 | 50 | 0.1797 | 0.5378 |
| C5 Platt(honest as saved) | singles | 173 | 47.7175 | 45 | 0.1906 | 0.5644 |
| c=0 (market only) | all | 204 | 47.1325 | 50 | 0.1809 | 0.5397 |
| c=0 (market only) | singles | 173 | 42.5535 | 45 | 0.1924 | 0.5699 |
| c=0.10 | all | 204 | 50.0099 | 50 | 0.1804 | 0.5392 |
| c=0.10 | singles | 173 | 44.7841 | 45 | 0.1917 | 0.5678 |
| c=0.25 | all | 204 | 54.3259 | 50 | 0.1809 | 0.5417 |
| c=0.25 | singles | 173 | 48.1301 | 45 | 0.1917 | 0.5680 |
