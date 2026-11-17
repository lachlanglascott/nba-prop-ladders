# Market game totals as a projection input (17 Nov 2026)

**Decision: not wired in.** The market total adds no signal for points or assists per minute beyond the
engine's opponent factor. It adds a small, real-looking signal for rebounds, but it is worth about ±1% on the
rate, which isn't enough to justify the extra parts. Spots is unchanged. Re-run `uv run python -m nba_ladders.game_totals`
once 2026-27 has more games.

## Data
- Market: pre-tip game totals from The Odds API historical snapshots (`data/raw/odds_api/historical_totals/`,
  22:00Z on each game date, plus 15:00Z on matinee days; 7 books, median 7 per game). For each event: the latest
  snapshot taken before tip-off, median Over line across books, US date in ET.
- Matched to box scores: **2,628 games on 352 game days** (2024-25: 1,215 games / 162 days; 2025-26: 1,211 / 163;
  2026-27 to 16 Nov: 202 / 27).
- Spreads: historical spreads aren't cached, so implied team totals (total/2 − spread/2) could only be built from
  the live spreads snapshots already cached for 2026-27 (230 team-games). No API calls were made.

## Method (`src/nba_ladders/game_totals.py`)
- Player-games with 10+ minutes and 10+ prior games (47,039), set up the same way as `opp_position`: expected
  stat = his per-minute rate over his previous 40 games × his actual minutes, so only the rate is tested.
- Engine baseline: expected × f_grp^OPP_W. f_grp is the as-at opponent × position factor that spots uses
  (pace is already in it).
- Two total regressors:
  - `rel_lg` = market total / league-average actual total so far this season.
  - `rel_box` = market total / box-score expected total. The box-score total is the two teams' average game
    totals so far this season, averaged and shrunk to league (K = 10). This is the part of the market total
    that box scores don't already capture.
- Poisson GLM with offset log(engine expected): `log mu = log e_engine + b0 + b2 log(rel)`. Scored out of sample
  by leaving one season out, using Poisson deviance. Standard errors are clustered by game.

## Results
Game level, leave-one-season-out RMSE (points):

| predictor of game total | RMSE |
|---|---|
| league average | 20.02 |
| box (team avg game totals) | 19.82 |
| box (ppg + opp allowed) | 18.86 |
| market total | **18.09** |
| box + market | 18.08 |

The market is the better game-total forecast, and box scores add nothing to it. For **team** points, total/2
(12.16) is no better than the box-score estimate (11.94). That is expected, because a total doesn't say which
side scores. With cached 2026-27 spreads, the implied team total does better: 11.35 vs box 11.94 in-sample, on
230 team-games (coefficient 1.03). That sample is too small to test at player level.

Player per-minute rate, beyond the engine (`rel_box` coefficient b2 ± clustered SE; Δ deviance is out of sample,
and negative = better):

| stat | b2 (rel_box) | by season 24-25 / 25-26 / 26-27 | Δ dev rel_box | Δ dev rel_lg | engine dev |
|---|---|---|---|---|---|
| pts | −0.10 ± 0.08 | −0.14 / +0.14 / −1.04 | **+31.4** (worse) | +28.8 | 119,333 |
| reb | **+0.27 ± 0.09** | +0.23 / +0.42 / 0.00 | **−7.2** | −6.2 | 54,910 |
| ast | −0.08 ± 0.11 | −0.17 / +0.13 / −0.45 | +2.3 (worse) | +4.8 | 56,734 |

- Quintiles of rel_box (0.96 → 1.03), actual / engine-expected: pts 1.011 → 1.005 (flat), ast 1.016 → 1.007
  (flat), reb 0.995 → 1.015 (rising, about 2% bottom to top).
- Rebounds by position group: G +0.23 ± 0.14, W +0.25 ± 0.16, **B +0.34 ± 0.14**. Points for bigs: +0.08 ± 0.16.
- Scale: the SD of rel_box is 0.026, so b2 = 0.3 moves the rebound rate about 0.8% per SD, and about ±1% at the
  quintile extremes.

## Why it's not wired
- Points and assists: the sign flips between seasons, out-of-sample deviance gets worse, and the estimate is
  close to zero. The opponent factor plus the player's own trailing rate already contains what the total knows
  about pace and defence.
- Rebounds: the effect is consistent in two full seasons, but it is about 1% of the rate. The out-of-sample gain
  is 0.013% of deviance, which is below the noise of anything priced off it. Spots builds rebounds from rebound
  chances × conversion, not from the trailing rate tested here, so wiring it in would need a re-test on that
  pipeline. Live totals aren't fetched yet either: that would mean adding `totals` to the spreads pull, about
  +1 credit per snapshot, in `sources/odds_api.py`.
- Worth revisiting: (1) implied team totals once enough spreads are cached, since that's where team-level signal
  showed up; (2) a rebounds multiplier for bigs' P/R, about `(T/box)^0.3`, if a re-test on the rebound-chances
  pipeline holds up.
