# Model Improvement Tester: matching-game weight in the minutes projection (24 Nov 2026)

Status: **tested, NOT deployed.** Engine defaults are unchanged. The switches `spots.THIS_SEASON_MIN_MULT = 1.0` and
`spots.LAST_ROLE_EXP = 0.0` are both off. Harness: `src/nba_ladders/audit_improvement.py`
(`run` → `data/processed/audit_min_<season>.parquet`, `report` → tables).

## 1. Existing formula (spots.analyse, a key teammate out tonight)
- `base_min`: mean blowout-neutral minutes (`min_reg`) in this season's games without tonight's new absentees.
  `p_min` = `base_min`, or the mean of his last 8 games with an established absence (3+ straight games out).
- Matching sample: this season's games with all of `key_new` out. If there are fewer than 3, his last 15 games from last
  season (same team) with them out are added, but only when there are at least 3 of those.
- Weights `w = _season_weights × lw`. This season: 0.5^(age/3). Last season: 0.5 × 0.5^(age/8). `lw` is the lineup
  discount for extra absences (0.25 to 1).
- `proj_min = (Σw·min + 3·p_min + 1·base_min) / (Σw + 3 + K_OLD)`.
  Four recent matching games give Σw ≈ 2.9, so they get less than half the weight. In Poeltl's case: 31/31/32/25 against
  a normal 20 projects about 24.
- With no matching game, the projection is `base_min` plus each absentee's measured effect (or a share of his minutes).
  Neither change touches this path.

## 2. The change and why it should help
- **A (main):** multiply the weights of this season's matching games by m in the minutes blend. m was tuned on 2024-25
  over the grid {1.5, 2, 3, 5}. Why: games in tonight's lineup this season are the most direct evidence of tonight's
  role, and 3 + 1 pseudo-games of the old role drown them out.
- **B (separate variant):** scale last season's matching-game minutes by r^e, where r = this season's `base_min` / last
  season's normal-lineup minutes, clipped to 0.5-1.5, and e ∈ {0.5, 1}. Why: if his role has changed since (Bridges),
  last season's matching minutes are out of date.
- Minutes only. Rates are untouched, and each variant's effect on stats comes through minutes.

## 3. Test design
- Events: every player-game in 2024-25 (tuning), 2025-26 and 2026-27 to 22 Nov (holdout) where a ROT_MPG teammate who
  played at least KEY_SHARE of his games sat. Stars (20+ ppg) are excluded, and his last-5 average had to be 12+ min, as
  in the live candidate filter. 34,356 events: 15,483 / 16,787 / 2,086.
- The replay calls the real `analyse()` for each config on the same events, as at the game date: earlier games only,
  teammates' mpg and reb/36 to date, conversions from earlier seasons. `simulate()` (4k draws) uses the same seed for
  every config.
- Same for every config, so it does not bias the comparison:
  - Absences come from the box score, and the rotation lists use season mpg (the rate_eval / backtest_context caveat).
  - No usage bump, opponent factor, spread or own-status cut.
  - So the absolute levels are not production numbers.
- Metrics:
  - minutes MAE / RMSE / bias against `min_reg`;
  - Poisson deviance for pts, reb and ast;
  - log loss on 16 rungs (pts 10-25, reb 4-12, ast 2-8, P+R 15-30).
- Paired bootstrap over players (2,000 resamples), 90% CI.

## 4. Original model, historical performance (all events)
| season | n | min MAE | min RMSE | bias (act-proj) | dev pts | dev reb | dev ast | rung LL |
|---|---|---|---|---|---|---|---|---|
| 2024-25 | 15,483 | 5.14 | 6.79 | +0.32 | 4.516 | 1.797 | 1.570 | 0.3701 |
| 2025-26 | 16,787 | 5.05 | 6.72 | +0.25 | 4.384 | 1.902 | 1.614 | 0.3765 |
| 2026-27 | 2,086 | 4.88 | 6.28 | +0.07 | 3.995 | 1.789 | 1.434 | 0.3713 |

By path (holdout): with this-season matches, MAE 4.65; last-season matches only, 4.70; no match (estimate), 5.80.
Rung calibration (holdout) is too extreme in this stripped replay: 0.1-0.2 bin predicted 0.146 against 0.185 observed,
0.8-0.9 bin 0.849 against 0.799. Hits are under-predicted overall (71.2k expected vs 75.9k).

## 5. Results
**Tuning (2024-25):** A improves steadily up to the largest value tried, m = 5 (MAE 5.14 → 5.03, rung LL 0.3701 →
0.3681). m = 5 is at the edge of the grid, so a larger m was not tested. B0.5 and B1 do nothing or slightly worse.
Tuned picks: A5 (and A3 as a more conservative option); B is not adopted.

**Holdout, paired differences (config − base, per event, 90% CI):**

| events | config | min MAE | dev pts | dev reb | dev ast | rung LL |
|---|---|---|---|---|---|---|
| this-season matches, 2025-26 + 26-27 (12,032) | A3 | −0.149 [−0.171, −0.128] | −0.061 [−0.075, −0.047] | −0.029 [−0.037, −0.023] | −0.016 [−0.020, −0.012] | −0.0026 [−0.0033, −0.0019] |
| same | A5 | −0.179 [−0.210, −0.148] | −0.071 [−0.092, −0.052] | −0.036 [−0.046, −0.026] | −0.020 [−0.027, −0.014] | −0.0031 [−0.0041, −0.0021] |
| 2026-27 only (1,049) | A5 | −0.206 [−0.288, −0.124] | −0.057 [−0.113, +0.002] | **+0.028 [+0.002, +0.054]** | +0.003 [−0.011, +0.018] | **+0.0028 [+0.0005, +0.0052]** |
| 2026-27 only | A3 | −0.175 [−0.229, −0.121] | −0.050 [−0.088, −0.011] | +0.011 [−0.006, +0.029] | −0.001 | +0.0010 [−0.0005, +0.0027] |
| last-season matches (1,270) | B1 | +0.010 [−0.055, +0.075] | −0.051 [−0.100, −0.006] | +0.001 | −0.007 | −0.0009 [−0.0031, +0.0012] |
| all holdout events (18,873) | B1 | +0.001 [−0.004, +0.005] | −0.004 | 0.000 | −0.001 | −0.0001 [−0.0002, +0.0001] |

**Persistence (A5 against base, by month, all three seasons):** minutes MAE is better in all 16 months (−0.02 to −0.27).
Rung LL is better in 14 of 16. The two exceptions are **Oct 2026 (+3.8e-3, n 435) and Nov 2026 (+0.8e-3, n 1,651)**,
the current season. A3 has the same pattern with smaller losses (+2.0e-3 / +0.1e-3).

**Subgroups (holdout, A5 against base):**
- Bigs: MAE 4.70 → 4.56, LL 0.4127 → 0.4098.
- Guards: 5.11 → 4.99, LL 0.3550 → 0.3534.
- Wings: 5.20 → 5.11, LL 0.3809 → 0.3792.
- Role shrunk since last season (r < 0.9): MAE 5.37 → 5.21, and the bias falls from +1.13 to +0.69.
- Role grew (r > 1.1): 4.67 → 4.64, LL 0.3877 → 0.3874 (about flat).
- Bias: base under-projects matching-game minutes (+0.15). A5 overshoots slightly (−0.26); A3 is −0.11.
- Calibration (holdout): A5 brings low bins toward the observed rates (0.1-0.2 bin observed 0.180 against 0.185 for
  base) and raises expected hits from 71.2k to 72.4k (observed 75.9k).

**The two live cases:**
- The replay uses box-score absences, so it does not reproduce the 17-18 Nov Poeltl run. On 18 Nov his `key_new` had
  no matching game, so the estimate path was used, which A does not touch. On 12 Nov (3 Barnes-out games) base gave
  29.7, A3 30.4; he played 25.
- Bridges 22 Nov (6 last-season Anunoby-out games, r = 0.77): base 29.1 min, B1 26.3; he played 30.4. His minutes held.
  The miss was points per minute, which comes from rates, not minutes; that is a separate open item.
- Across shrunk roles, base already under-projects (+1.1 min), and B makes it worse (+1.3).

## 6. Verdict
- **A works, but not cleanly in the current season.** On 2024-25 and 2025-26 it is a small, consistent and significant
  gain: about 4% lower minutes MAE where this-season matches exist, and better deviance on every stat and on rung log
  loss. Note that rung LL improves by only about 1%.
- On 2026-27 to date (1,049 affected events), minutes still improve, but rebound deviance and rung LL get worse at m = 5
  (CI excludes 0). At m = 3 they are level.
- The tuned value is at the edge of the grid and overshoots the minutes bias. If adopted, **m = 3 is the safer choice**:
  it gets about 85% of the gain and has no significant loss in 2026-27.
- Recommendation: re-check A3 on 2026-27 once more games are in (December) before deploying. **Not deployed; your call.**
- **B is null to slightly harmful** for minutes; the CIs straddle 0 everywhere. Last season's matching games already
  carry little weight. Its one significant result is a small points deviance gain on last-season-match events
  (−0.05, CI −0.10 to −0.006), not a minutes gain. Do not adopt. Bridges is a rates problem, not a minutes problem.

## Files
- `src/nba_ladders/spots.py`: audit switches only, OFF by default (`THIS_SEASON_MIN_MULT`, `LAST_ROLE_EXP`,
  `LAST_ROLE_CLIP`).
- `src/nba_ladders/audit_improvement.py`: replay and report (about 2.5 min per season with 7 configs).
- `data/processed/audit_min_22024|22025|22026.parquet`: per-event projections for every config.
