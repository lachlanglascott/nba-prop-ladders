# Edge Auditor: model vs sportsbook, 2024-25 to Nov 2026

*24 Nov 2026 (bootstrap CIs resample game days; live CI bounds can shift by ~0.01-0.02 between runs). Read-only audit. No model code changed. Script: `src/nba_ladders/audit_edges.py`
(`uv run python -m nba_ladders.audit_edges`, about 2 min). The generated tables are appended below the summary.*

Data used: `market_backtest.parquet` (664,048 Sportsbet X+ rungs, 23,889 player-games, 252 days, priced about 2h
before tip). I added Sportsbet's own Under at the same point to get a two-way de-vig (only quoted in 2025-26). For
2024-25 I divided by its median overround of 1.077 instead. I also added a cross-book two-way consensus. All of
this was read from the cached historical odds. Live data: the 23 saved spot cards (31 Oct to 23 Nov 2026), graded with
`spots.grade_day`, which only reads them: the file mtimes were checked unchanged. Last, `bets/bet_log.csv`.

## Verdict

**In the backtest, bigger projected edges did not do better.** Across every bucket of p_model minus fair (from
-0.3 to +0.3), the hit rate tracks the **market's** fair probability within about 1 point. It does not track the
model's. Flat-staking every Over at Sportsbet's price loses 8-13% in every bucket from -0.3 to +0.2, in both seasons,
with tight CIs. The model's p_model is about 0.13 too high in the +0.1 to +0.2 bucket: it predicted 0.596 and 0.457
hit, against a fair price of 0.463. In the logistic test the model's coefficient next to the market's is 0.039
(SE 0.005): statistically there, but worth only 0.00004 nats of log loss. In 2024-25, against the cross-book
consensus, it is -0.022 (SE 0.012), i.e. nothing.

The only hint of positive ROI is the far tail: model EV of 100% or more, edge of 0.3 or more, or honest EV of 10% or
more. That gives +4% to +10% ROI on 373 to 836 rungs, with every 90% CI crossing zero (for example +10.0%,
[-5.6%, +25.5%]). The tail is concentrated in a few players: Amen Thompson, Embiid, LeBron, Wembanyama.
Edge ≥ 0.3 is only 95 player-games. Treat it as noise until it is tested out of sample.

**Live cards (n is small; read the direction, not the size):**
- **All graded rows** (281 rows, one per day/player/bet): 74 hits. Expected hits were 72.9 from the honest p, 63.6
  from the market, 67.3 from 1/price and **103.9 from the raw model**. The raw model is about 40% too confident, and
  the honest 0.15 blend is well calibrated. Flat ROI +8.7%, 90% CI [-6.6%, +26.3%].
- **Live window, card written before that player's tip** (204 rows): ROI -2.2% [-17.6%, +10.2%]. Bigger p_model
  minus p_mkt shows no clear trend. The 0.10-0.15 bucket went 3/29. The 0.2+ buckets beat p_mkt by about 6 points.
- **Card bets plus triggered IFs, written pregame** (70 bets): 23 hits against 20.4 expected (honest) and 17.8
  (market). ROI +29.8% [+0.5%, +66%]. The 0.2+ edge buckets went 15/31 against about 0.25 implied. This is the one
  place where bigger edges did better, but 70 bets over about 15 nights is far too few to separate skill from
  variance.
- Non-card listed rows lost: ROI -18.9% (134 rows). Price plays went 0/12. Friend "FI" tips went 4/29.

## The 20 largest disagreements: what drives them

**Backtest, largest |p_model - p_book|:** in all 20 the model sits far **below** the book on short prices ($1.03
to $1.22). The model said about 15%, and **15 of 20 hit**. Two causes:
1. **Tonight's absences and rest games, which the backtest model never sees.** These are the last days of the
   regular season (Apr 2025 and Apr 2026: OKC, CLE, HOU, MIN bench players). Also Goga Bitadze ×5 (Nov 2024) and
   Valančiūnas with the starting centre out. The re-simulated minutes projection was 8-17 min. Actual minutes were
   20-41. `market_backtest.build()` calls `simulate_player` without `starter_out` or the absence-context model, so
   the "edge" here is missing information.
2. **Stale minutes.** For Bitadze the projection (8.6-11 min) followed his 120-game backup history and last-20 average.
   His last 5 games averaged 14.6-25 min.
   Across all 14,334 rungs with |gap| of 0.30 or more, 98% have the model below the book, and they hit at the book's
   rate (about 0.65), not the model's (about 0.31). See the month table: it is spread across every month, not only
   April.

**Backtest, model above the book (the betting side):** 7/20 hit, +3.2u. The cause is **players returning from long
absences**: Tatum (329 days out), Porziņģis, Middleton, LeBron, Brook Lopez, Paul George, Ivey, Tre Jones, Sabonis
(61), Zubac (38), Watson (46). Their minutes projection of 28-37 min comes from pre-injury games. Actual minutes were
15-27 (restrictions). `season_games_before = 0` gets the angle tag `new_or_early`, but no minutes adjustment.

**Backtest, largest model EV:** these are all longshots at $6.50-$13, and 2/20 hit (-6.0u). They are the same
returners, plus Amen Thompson's 12+ reb rungs (×4, model 0.25-0.43 against 0.07-0.10 fair).

Among all rungs with model EV ≥ 50% (6,835), 11% are players back from 14+ days out: ROI -14.5%. Another 15% have
season_games_before < 5. The 71% with none of these flags still lose 10% [-16.6%, -2.9%].

**Live, largest |p_model - p_mkt| (singles and SGMs):** 9/20 hit, +10.1u. The model was 0.59 on average against
0.25 for the market. Inputs: "role" spots (fresh absences: Stirtz, Gui Santos, Saddiq Bey, Fears IF Zion). The
largest gaps are SGMs (Gui Santos 13p/4r/3a: model 0.37, market 0.05). There the "market" side is
model-constructed, so the gap is partly the model disagreeing with itself.

**Live, largest model EV:** 3/20, -3.8u. These are mostly SGMs at $6-$14 whose price is a builder estimate.

## Data-quality findings

| Check | Finding |
|---|---|
| `p_book` | It is **1/price, not de-vigged**: it includes about 7.7% overround (Sportsbet two-way, median 1.077). The "p_book is the de-vigged chance" assumption is wrong. Every edge vs `p_book` understates the market by about 0.03-0.05. |
| `p_us` | **100% null.** `us_reference()` groups by (player, stat, threshold) with no event key. The join in build() never matched, so there is no US reference anywhere in the backtest. Had it matched, it would have averaged one player's line across all his games. |
| De-vig bias | Even at the two-way fair price, Overs hit about 1 point below fair in every bucket. Sportsbet loads its margin onto Overs. So "edge 0" still loses about 10% at the offered price. |
| Stale prices (backtest) | Snapshots are at a median of 120 min before tip. Sportsbet `last_update` age is a median 4 min, with 0% over 60 min. Prices are not stale, but they **pre-date late news** (rest and injury calls in the last 2h). |
| Stale prices (live) | 13/283 rows have price × p_mkt > 1.15 (book far above the AU median). They hit 0.31 against 0.23. CLV: 85% of 245 singles have "close" equal to the bet price. The closing snapshot is often the same one the card priced from (median 160 min before tip), so live CLV is mostly unmeasured. |
| Pregame (live) | Cards for 31 Oct-2 Nov (written 5 Nov), 4 Nov, 7 Nov and 20 Nov were written **after** the games. 15 and 21 Nov were after the early tips. 31 of 237 live-window rows were written after that player's tip. They are excluded from the "pregame" sets above. |
| Duplicates | 11.3% of rungs have two Sportsbet prices in one snapshot. build() keeps an arbitrary one (`unique`), but the gap is a few cents. |
| Name mismatches | 1,491 of 25,380 Sportsbet player-games (5.9%) are missing from the backtest, mostly DNPs. 12 names never match any box-score name, including Herb Jones, Nicolas Claxton, Moe Wagner, R.J. Barrett, Carlton Carrington, Ron Holland, K.J. Martin / Kenyon Martin Jr. and Mohamed Bamba, so those players are silently absent. No key collisions. On the live cards, 0 rows were voided on a name mismatch. |
| Small samples | Only 1.3% of rungs have history_games < 20 (min 5), and 4.5% have season_games_before < 5. Small samples are not the main issue. **Stale samples are**: 120-game windows reaching back to 2021-23, applied to players returning from injury or changing role. |
| Extremes | 14,990 rungs are priced ≤ $1.05. 58 rungs at $1.00 (p_book = 1) should be dropped. 13,221 are priced ≥ $10. No p_model is exactly 0 or 1. |
| Look-ahead | `starter_out` (the angle tag) comes from the box score, not the injury report. It is a tag only, not a model input. `positions()` and `player_groups()` use the latest index and full-sample per-36 rates (mild). Everything else filters `game_date < as_of`. Re-running the as-at simulation reproduces the stored p_model to within ±0.05 on the top-60 rungs (code drift since the build). |
| Live SGMs | `p_mkt` for an SGM is the product of the de-vigged legs × the model's correlation lift, not a market price. The SGM `price` is a builder estimate. SGM "edges" are therefore not model-vs-market. SGMs went 5/31 pregame, -21.6% ROI. |
| Live inputs | `base_min` is null on 262/283 rows. It is only saved for tiered role spots, so the minutes input behind most live bets is not recorded. |
| bet_log.csv | 26 rows: 19 with odds, 6 with stakes, no model or market probabilities. It cannot be bucketed by edge. |

## What this means (data only)
- The backtest's p_model (no absence context) is not a usable edge signal on its own against Sportsbet. Its biggest
  disagreements are mostly information it lacks: absences and rest, return-from-injury minutes, and recent role.
- The live system's honest blend (0.15 toward the model) is calibrated: 72.9 expected against 74 hits. The raw model
  is not: 103.9 expected.
- The only positive result is the card subset (role/absence spots). It is small, and not yet distinguishable from luck.

---


## 1. Backtest: Sportsbet ladders 2024-25 and 2025-26

### Backtest data quality

- Rungs: 664,048; player-games: 23,889; days: 252.
- `p_us` (US no-vig reference) is null on **100%** of rungs: the US join never matched.
- `p_book` = 1/price (includes Sportsbet's margin; it is NOT de-vigged). Sportsbet Under found at the same point for 56.3% of rungs; median overround there 1.077 (p10 1.066, p90 1.082).
- Snapshot timing: median 120 min before tip (min 0, max 240); Sportsbet `last_update` age at snapshot median 4 min, p99 5, share >60 min 0.00%. So prices are fresh as-at T-2h but miss news in the last 2h.
- Duplicate Sportsbet rows for one rung in a snapshot with different prices: 11.3% of rungs (build() keeps an arbitrary one via `unique`; the gaps are a few cents).
- p_model exactly 0 or 1 (30k sims): 0; p_book >= 0.95 (price <= $1.05): 14,990; price >= $10: 13,221; price == $1.00 (p_book = 1): 58.
- Small samples: history_games < 20 on 1.3% of rungs (min 5); season_games_before < 5 on 4.5%.
- Sportsbet player-games not in the backtest: 1,491 of 25,380 (5.9%); mostly DNP (void) or too little history. Names that never match any box-score name: 12 (A.J. Green, Carlton Carrington, Herb Jones, James Huff, K.J. Martin, Kenyon Martin Jr., Moe Wagner, Mohamed Bamba, Nicolas Claxton, R.J. Barrett, Ron Holland, Vincent Williams Jr).
- One odds name mapped to 2+ box-score players on a day (key collision): 0.
- Look-ahead risks (not leaks of the result itself): `starter_out` / the `starter_out` angle come from the box score (starter on roster but didn't play), not the injury report; the model is NOT given it in build(), it's a tag. `positions()` and `player_groups()` (position groups for opponent multipliers) use the latest index / full-sample per-36 rates. Everything else in simulate_player filters `game_date < as_of`.

### Top 20 player-games by |p_model - p_book| (largest rung per player-game)

| game_date | player | team | opp | stat | threshold | price | p_book | p_fair | p_cons | p_model | ev_model | hit | angle | history_games | season_games_before | days_since_last | luck_ast | luck_reb | p_resim | proj_min | min_p10 | min_p90 | last5_min | last20_min | last_game | act_min | actual | hist_kind | hist_from | opp_mult |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2024-11-08 | Goga Bitadze | ORL | NOP | pts+reb | 12 | 1.14 | 0.88 | 0.81 |  | 0.09 | -0.89 | True | starter_out | 120 | 5 | 2 | 1.03 | 0.99 | 0.09 | 8.61 | 3.40 | 15.80 | 14.60 | 9.35 | 2024-11-06 | 27 | 20 | backup-role games | 2021-05-10 | reb 0.98 pts 1.00 ast 1.00 |
| 2026-04-12 | Terrence Shannon Jr | MIN | NOP | reb | 4 | 1.14 | 0.88 | 0.81 |  | 0.10 | -0.89 | True | other | 42 | 42 | 2 | 1.09 | 1.00 | 0.09 | 16.06 | 4.61 | 32.24 | 15.20 | 10.95 | 2026-04-10 | 35 | 4 | games (all roles) | 2025-10-22 | reb 1.00 pts 1.02 ast 1.03 |
| 2026-04-10 | Kenrich Williams | OKC | DEN | reb | 4 | 1.06 | 0.94 | 0.88 |  | 0.17 | -0.82 | True | other | 120 | 54 | 2 | 1.00 | 0.95 | 0.16 | 8.96 | 0.49 | 18.95 | 8.00 | 12.80 | 2026-04-08 | 32 | 12 | games (all roles) | 2024-11-17 | reb 0.95 pts 1.00 ast 1.01 |
| 2026-04-12 | Craig Porter Jr. | CLE | WAS | ast | 6 | 1.07 | 0.93 | 0.87 |  | 0.16 | -0.83 | False | other | 120 | 63 | 2 | 0.99 | 0.98 | 0.18 | 18.62 | 6.78 | 27.57 | 19.40 | 18.15 | 2026-04-10 | 28 | 4 | games (all roles) | 2024-03-24 | reb 1.07 pts 1.04 ast 1.05 |
| 2026-04-12 | Nikola Topić | OKC | PHX | ast | 6 | 1.03 | 0.97 | 0.90 |  | 0.20 | -0.79 | True | new_or_early | 9 | 9 | 2 | 1.01 | 1.02 | 0.19 | 16.93 | 8.23 | 40.38 | 16.80 | 13.44 | 2026-04-10 | 39 | 14 | games (all roles) | 2026-02-12 | reb 1.00 pts 0.98 ast 0.97 |
| 2026-04-12 | Nae'Qwan Tomlin | CLE | WAS | pts | 10 | 1.08 | 0.93 | 0.86 |  | 0.16 | -0.83 | True | other | 68 | 63 | 2 | 1.00 | 1.00 | 0.17 | 15.33 | 5.58 | 23.81 | 17.00 | 11.70 | 2026-04-10 | 36 | 26 | games (all roles) | 2025-02-20 | reb 1.13 pts 1.04 ast 1.05 |
| 2024-11-12 | Goga Bitadze | ORL | CHA | pts+reb | 13 | 1.16 | 0.86 | 0.80 |  | 0.10 | -0.88 | False | starter_out | 120 | 7 | 2 | 1.00 | 0.98 | 0.10 | 9.88 | 4.64 | 17.13 | 22.20 | 10.50 | 2024-11-10 | 20 | 11 | backup-role games | 2021-05-13 | reb 1.03 pts 1.00 ast 1.00 |
| 2025-10-22 | Drew Eubanks | SAC | PHX | pts+reb | 10 | 1.12 | 0.89 | 0.83 | 0.82 | 0.14 | -0.85 | False | new_or_early | 120 | 0 | 194 | 1.00 | 1.00 | 0.14 | 6.43 | 0.00 | 15.18 | 8.60 | 7.00 | 2025-04-11 | 22 | 8 | backup-role games | 2023-11-29 | reb 1.00 pts 1.00 ast 1.00 |
| 2026-04-10 | Aaron Wiggins | OKC | DEN | pts | 15 | 1.19 | 0.84 | 0.78 |  | 0.09 | -0.89 | False | other | 120 | 63 | 2 | 1.05 | 0.96 | 0.09 | 13.13 | 1.63 | 26.96 | 12.40 | 17.00 | 2026-04-08 | 25 | 13 | games (all roles) | 2024-12-01 | reb 0.94 pts 1.00 ast 1.01 |
| 2025-04-09 | Reed Sheppard | HOU | LAC | pts | 7 | 1.13 | 0.88 | 0.82 |  | 0.14 | -0.84 | True | other | 49 | 49 | 3 | 1.00 | 0.99 | 0.14 | 8.43 | 0.00 | 16.76 | 7.00 | 10.75 | 2025-04-06 | 37 | 20 | games (all roles) | 2024-10-23 | reb 0.95 pts 1.00 ast 1.00 |
| 2024-11-13 | Goga Bitadze | ORL | IND | reb | 6 | 1.17 | 0.85 | 0.79 |  | 0.12 | -0.86 | True | starter_out | 120 | 8 | 1 | 0.99 | 0.98 | 0.12 | 9.83 | 4.54 | 17.18 | 25.20 | 11.35 | 2024-11-12 | 28 | 12 | backup-role games | 2021-05-15 | reb 1.03 pts 1.00 ast 1.00 |
| 2025-04-09 | Cam Whitmore | HOU | LAC | pts | 10 | 1.08 | 0.93 | 0.86 |  | 0.19 | -0.79 | True | other | 95 | 48 | 3 | 1.00 | 0.99 | 0.19 | 8.10 | 0.00 | 20.70 | 6.80 | 13.90 | 2025-04-06 | 32 | 14 | games (all roles) | 2023-10-25 | reb 0.96 pts 1.00 ast 1.00 |
| 2024-11-10 | Goga Bitadze | ORL | WAS | reb | 6 | 1.16 | 0.86 | 0.80 |  | 0.13 | -0.85 | True | starter_out | 120 | 6 | 2 | 1.04 | 1.00 | 0.13 | 9.64 | 4.43 | 16.84 | 19.00 | 9.75 | 2024-11-08 | 22 | 12 | backup-role games | 2021-05-11 | reb 1.11 pts 1.00 ast 1.00 |
| 2025-04-11 | Jaylin Williams | OKC | UTA | ast | 4 | 1.07 | 0.93 | 0.87 |  | 0.21 | -0.78 | True | other | 120 | 45 | 2 | 1.00 | 0.99 | 0.20 | 17.47 | 8.26 | 26.73 | 15.60 | 16.35 | 2025-04-09 | 25 | 10 | games (all roles) | 2023-03-28 | reb 0.97 pts 1.00 ast 1.00 |
| 2026-01-05 | Julian Strawther | DEN | PHI | pts+reb | 11 | 1.13 | 0.88 | 0.82 | 0.82 | 0.16 | -0.82 | False | other | 120 | 17 | 3 | 1.17 | 0.98 | 0.16 | 10.65 | 2.48 | 20.20 | 12.20 | 9.30 | 2026-01-02 | 15 | 10 | games (all roles) | 2023-11-24 | reb 1.03 pts 0.99 ast 1.00 |
| 2025-12-31 | Jonas Valanciunas | DEN | TOR | pts+reb | 20 | 1.16 | 0.86 | 0.80 | 0.80 | 0.14 | -0.84 | True | starter_out | 32 | 32 | 2 | 1.00 | 0.96 | 0.13 | 13.43 | 9.17 | 17.67 | 13.20 | 13.20 | 2025-12-29 | 23 | 26 | backup-role games | 2025-10-23 | reb 1.03 pts 0.98 ast 0.97 |
| 2026-04-10 | Jared McCain | OKC | DEN | pts | 15 | 1.22 | 0.82 | 0.76 |  | 0.11 | -0.87 | True | other | 88 | 65 | 2 | 1.02 | 0.98 | 0.11 | 13.16 | 3.25 | 24.63 | 12.20 | 16.85 | 2026-04-08 | 25 | 15 | games (all roles) | 2024-10-23 | reb 0.94 pts 1.00 ast 1.01 |
| 2025-04-11 | Reed Sheppard | HOU | LAL | pts | 10 | 1.15 | 0.87 | 0.81 |  | 0.16 | -0.81 | True | other | 50 | 50 | 2 | 1.00 | 0.99 | 0.16 | 14.09 | 2.38 | 35.28 | 12.00 | 12.35 | 2025-04-09 | 41 | 14 | games (all roles) | 2024-10-23 | reb 0.99 pts 1.00 ast 1.00 |
| 2026-04-12 | Joan Beringer | MIN | NOP | pts | 10 | 1.09 | 0.92 | 0.85 |  | 0.21 | -0.77 | True | other | 39 | 39 | 2 | 0.97 | 1.02 | 0.22 | 11.89 | 3.74 | 27.54 | 12.00 | 7.70 | 2026-04-10 | 31 | 24 | games (all roles) | 2025-10-24 | reb 1.03 pts 1.02 ast 1.03 |
| 2024-11-18 | Goga Bitadze | ORL | PHX | reb | 6 | 1.20 | 0.83 | 0.77 |  | 0.13 | -0.85 | True | starter_out | 120 | 10 | 3 | 0.99 | 0.99 | 0.13 | 10.96 | 5.57 | 18.53 | 24.80 | 12.50 | 2024-11-15 | 31 | 10 | backup-role games | 2021-10-25 | reb 0.96 pts 1.00 ast 1.00 |

Hit 15/20; flat-stake P&L -3.1u; mean p_model 0.15 vs mean p_book 0.89.

### Top 20 player-games by p_model - p_book (model above the book: the betting side) (largest rung per player-game)

| game_date | player | team | opp | stat | threshold | price | p_book | p_fair | p_cons | p_model | ev_model | hit | angle | history_games | season_games_before | days_since_last | luck_ast | luck_reb | p_resim | proj_min | min_p10 | min_p90 | last5_min | last20_min | last_game | act_min | actual | hist_kind | hist_from | opp_mult |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-03-06 | Jayson Tatum | BOS | DAL | pts | 20 | 4.80 | 0.21 | 0.19 |  | 0.81 | 2.88 | False | new_or_early | 120 | 0 | 329 | 1.00 | 1.00 | 0.82 | 36.35 | 29.85 | 45.43 | 37.00 | 36.55 | 2025-04-11 | 27 | 15 | games (all roles) | 2023-12-23 | reb 1.03 pts 1.01 ast 1.02 |
| 2024-11-25 | Kristaps Porziņģis | BOS | LAC | pts | 14 | 3.20 | 0.31 | 0.29 | 0.29 | 0.80 | 1.54 | True | new_or_early | 120 | 0 | 228 | 1.00 | 1.00 | 0.80 | 28.32 | 21.99 | 34.98 | 27.40 | 29.40 | 2024-04-11 | 23 | 16 | games (all roles) | 2022-10-23 | reb 0.97 pts 1.00 ast 1.00 |
| 2025-12-13 | Victor Wembanyama | SAS | OKC | pts+reb | 32 | 3.60 | 0.28 | 0.26 | 0.26 | 0.75 | 1.70 | False | other | 120 | 12 | 29 | 1.04 | 0.99 | 0.71 | 35.47 | 30.55 | 40.23 | 35.80 | 34.10 | 2025-11-14 | 21 | 31 | games (all roles) | 2023-11-12 | reb 1.00 pts 0.95 ast 0.95 |
| 2025-11-18 | LeBron James | LAL | UTA | ast | 7 | 3.80 | 0.26 | 0.24 | 0.24 | 0.68 | 1.57 | True | new_or_early | 120 | 0 | 221 | 1.00 | 1.00 | 0.72 | 33.08 | 23.55 | 38.60 | 32.00 | 35.65 | 2025-04-11 | 30 | 12 | games (all roles) | 2023-12-07 | reb 0.99 pts 1.02 ast 1.05 |
| 2024-12-06 | Khris Middleton | MIL | BOS | pts | 15 | 4.80 | 0.21 | 0.19 |  | 0.62 | 1.98 | False | new_or_early | 120 | 0 | 236 | 1.00 | 1.00 | 0.62 | 28.71 | 15.44 | 36.52 | 27.00 | 30.05 | 2024-04-14 | 23 | 11 | games (all roles) | 2022-01-19 | reb 1.01 pts 1.00 ast 1.00 |
| 2025-10-22 | Brook Lopez | LAC | UTA | pts | 10 | 4.10 | 0.24 | 0.23 |  | 0.64 | 1.64 | True | new_or_early | 120 | 0 | 194 | 1.00 | 1.00 | 0.64 | 29.25 | 21.94 | 36.34 | 28.00 | 32.15 | 2025-04-11 | 17 | 15 | games (all roles) | 2024-01-14 | reb 0.99 pts 1.00 ast 1.00 |
| 2026-04-12 | Nikola Jokić | DEN | SAS | pts | 20 | 2.50 | 0.40 | 0.37 |  | 0.80 | 1.00 | True | other | 120 | 64 | 4 | 0.99 | 0.96 | 0.79 | 37.05 | 30.33 | 44.21 | 37.40 | 36.45 | 2026-04-08 | 18 | 23 | games (all roles) | 2024-12-01 | reb 0.99 pts 0.98 ast 0.99 |
| 2025-11-14 | Amen Thompson | HOU | POR | reb | 9 | 3.80 | 0.26 | 0.24 | 0.24 | 0.65 | 1.49 | False | other | 120 | 10 | 2 | 1.00 | 1.04 | 0.65 | 35.71 | 26.78 | 42.34 | 37.80 | 33.10 | 2025-11-12 | 32 | 2 | games (all roles) | 2024-01-20 | reb 1.03 pts 1.01 ast 0.99 |
| 2025-11-16 | Amen Thompson | HOU | ORL | reb | 8 | 3.50 | 0.29 | 0.27 | 0.27 | 0.67 | 1.33 | True | other | 120 | 11 | 2 | 1.01 | 1.04 | 0.66 | 34.97 | 26.57 | 41.63 | 36.40 | 33.05 | 2025-11-14 | 39 | 10 | games (all roles) | 2024-01-21 | reb 0.96 pts 0.99 ast 0.95 |
| 2026-03-22 | Peyton Watson | DEN | POR | pts+reb | 15 | 2.60 | 0.38 | 0.36 | 0.36 | 0.76 | 0.98 | True | other | 120 | 49 | 46 | 1.05 | 0.94 | 0.77 | 35.58 | 26.66 | 41.94 | 35.40 | 35.85 | 2026-02-04 | 20 | 20 | games (all roles) | 2024-04-10 | reb 0.98 pts 1.01 ast 1.00 |
| 2026-01-16 | Domantas Sabonis | SAC | WAS | reb | 12 | 2.60 | 0.38 | 0.36 |  | 0.76 | 0.97 | False | other | 120 | 11 | 61 | 1.03 | 1.02 | 0.76 | 33.19 | 25.33 | 39.72 | 31.40 | 33.70 | 2025-11-16 | 21 | 6 | games (all roles) | 2024-01-27 | reb 1.13 pts 1.03 ast 1.04 |
| 2025-11-12 | Amen Thompson | HOU | WAS | reb | 9 | 2.80 | 0.36 | 0.33 | 0.33 | 0.73 | 1.03 | False | new_or_early | 120 | 9 | 3 | 1.00 | 1.03 | 0.72 | 35.93 | 26.72 | 42.74 | 37.20 | 33.25 | 2025-11-09 | 35 | 1 | games (all roles) | 2024-01-17 | reb 1.11 pts 1.05 ast 1.05 |
| 2025-11-17 | Paul George | PHI | LAC | pts+reb | 20 | 3.10 | 0.32 | 0.30 | 0.31 | 0.69 | 1.14 | False | new_or_early | 120 | 0 | 258 | 1.00 | 1.00 | 0.69 | 34.40 | 27.81 | 41.99 | 36.20 | 33.25 | 2025-03-04 | 21 | 16 | games (all roles) | 2023-03-11 | reb 0.95 pts 1.00 ast 1.01 |
| 2025-11-09 | Amen Thompson | HOU | MIL | reb | 9 | 3.40 | 0.29 | 0.27 | 0.27 | 0.66 | 1.24 | False | new_or_early | 120 | 8 | 2 | 1.01 | 1.03 | 0.66 | 35.66 | 26.51 | 42.82 | 37.80 | 33.40 | 2025-11-07 | 37 | 8 | games (all roles) | 2024-01-15 | reb 1.05 pts 1.01 ast 1.00 |
| 2025-10-25 | Joel Embiid | PHI | CHA | pts | 25 | 5.90 | 0.17 | 0.16 | 0.16 | 0.53 | 2.12 | False | new_or_early | 120 | 1 | 3 | 1.11 | 0.99 | 0.53 | 28.88 | 18.89 | 36.28 | 29.20 | 29.70 | 2025-10-22 | 20 | 20 | games (all roles) | 2022-10-29 | reb 1.03 pts 1.00 ast 1.00 |
| 2026-03-12 | Ivica Zubac | IND | PHX | reb | 8 | 2.25 | 0.44 | 0.41 |  | 0.80 | 0.80 | False | other | 120 | 43 | 38 | 1.11 | 0.97 | 0.79 | 29.56 | 21.38 | 36.23 | 28.20 | 29.10 | 2026-02-02 | 16 | 6 | games (all roles) | 2024-10-30 | reb 1.00 pts 0.98 ast 0.96 |
| 2025-11-22 | Jaden Ivey | DET | MIL | pts | 13 | 3.60 | 0.28 | 0.26 | 0.26 | 0.63 | 1.26 | False | new_or_early | 120 | 0 | 325 | 1.00 | 1.00 | 0.63 | 27.49 | 20.31 | 33.85 | 28.00 | 28.95 | 2025-01-01 | 15 | 10 | games (all roles) | 2023-03-09 | reb 1.05 pts 1.01 ast 0.99 |
| 2025-10-22 | Tre Jones | CHI | DET | ast | 6 | 3.50 | 0.29 | 0.27 | 0.27 | 0.64 | 1.22 | True | new_or_early | 120 | 0 | 216 | 1.00 | 1.00 | 0.64 | 31.40 | 18.28 | 39.12 | 33.60 | 24.30 | 2025-03-20 | 32 | 8 | games (all roles) | 2023-10-31 | reb 0.96 pts 1.00 ast 1.00 |
| 2025-11-30 | Brandon Ingram | TOR | NYK | ast | 5 | 2.90 | 0.34 | 0.32 | 0.32 | 0.69 | 1.01 | False | other | 120 | 20 | 1 | 1.00 | 0.98 | 0.68 | 35.94 | 30.35 | 41.07 | 36.20 | 33.95 | 2025-11-29 | 32 | 4 | games (all roles) | 2023-03-01 | reb 0.97 pts 0.99 ast 0.99 |
| 2025-03-24 | Anthony Davis | DAL | BKN | pts+reb | 31 | 3.60 | 0.28 | 0.26 | 0.27 | 0.62 | 1.25 | False | other | 120 | 43 | 44 | 1.03 | 0.99 | 0.62 | 29.93 | 10.17 | 37.23 | 29.00 | 32.80 | 2025-02-08 | 27 | 18 | games (all roles) | 2023-04-09 | reb 1.03 pts 1.00 ast 1.00 |

Hit 7/20; flat-stake P&L +3.2u; mean p_model 0.70 vs mean p_book 0.30.

### Top 20 player-games by model EV at the offered price (price x p_model - 1) (largest rung per player-game)

| game_date | player | team | opp | stat | threshold | price | p_book | p_fair | p_cons | p_model | ev_model | hit | angle | history_games | season_games_before | days_since_last | luck_ast | luck_reb | p_resim | proj_min | min_p10 | min_p90 | last5_min | last20_min | last_game | act_min | actual | hist_kind | hist_from | opp_mult |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-03-06 | Jayson Tatum | BOS | DAL | pts | 25 | 10.00 | 0.10 | 0.09 |  | 0.60 | 4.98 | False | new_or_early | 120 | 0 | 329 | 1.00 | 1.00 | 0.61 | 36.35 | 29.85 | 45.43 | 37.00 | 36.55 | 2025-04-11 | 27 | 15 | games (all roles) | 2023-12-23 | reb 1.03 pts 1.01 ast 1.02 |
| 2026-01-15 | Noah Penda | ORL | MEM | reb | 8 | 13.00 | 0.08 | 0.07 |  | 0.42 | 4.41 | False | other | 25 | 25 | 4 | 1.03 | 0.98 | 0.41 | 24.01 | 8.84 | 40.40 | 27.00 | 15.25 | 2026-01-11 | 18 | 5 | games (all roles) | 2025-10-27 | reb 1.03 pts 1.00 ast 1.00 |
| 2024-11-25 | Kristaps Porziņģis | BOS | LAC | pts | 20 | 8.75 | 0.11 | 0.11 |  | 0.49 | 3.27 | False | new_or_early | 120 | 0 | 228 | 1.00 | 1.00 | 0.49 | 28.32 | 21.99 | 34.98 | 27.40 | 29.40 | 2024-04-11 | 23 | 16 | games (all roles) | 2022-10-23 | reb 0.97 pts 1.00 ast 1.00 |
| 2024-12-06 | Khris Middleton | MIL | BOS | ast | 6 | 8.25 | 0.12 | 0.11 |  | 0.49 | 3.00 | False | new_or_early | 120 | 0 | 236 | 1.00 | 1.00 | 0.49 | 28.71 | 15.44 | 36.52 | 27.00 | 30.05 | 2024-04-14 | 23 | 5 | games (all roles) | 2022-01-19 | reb 1.01 pts 1.00 ast 1.00 |
| 2025-11-28 | Jaylon Tyson | CLE | ATL | reb | 8 | 12.50 | 0.08 | 0.07 |  | 0.31 | 2.91 | False | luck | 61 | 14 | 4 | 1.09 | 1.05 | 0.31 | 27.79 | 9.61 | 38.43 | 29.20 | 22.55 | 2025-11-24 | 21 | 2 | games (all roles) | 2024-10-23 | reb 1.01 pts 1.00 ast 1.00 |
| 2025-11-12 | Amen Thompson | HOU | WAS | reb | 12 | 9.00 | 0.11 | 0.10 |  | 0.43 | 2.85 | False | new_or_early | 120 | 9 | 3 | 1.00 | 1.03 | 0.42 | 35.93 | 26.72 | 42.74 | 37.20 | 33.25 | 2025-11-09 | 35 | 1 | games (all roles) | 2024-01-17 | reb 1.11 pts 1.05 ast 1.05 |
| 2025-11-09 | Amen Thompson | HOU | MIL | reb | 12 | 10.50 | 0.10 | 0.09 |  | 0.34 | 2.61 | False | new_or_early | 120 | 8 | 2 | 1.01 | 1.03 | 0.35 | 35.66 | 26.51 | 42.82 | 37.80 | 33.40 | 2025-11-07 | 37 | 8 | games (all roles) | 2024-01-15 | reb 1.05 pts 1.01 ast 1.00 |
| 2025-03-24 | Anthony Davis | DAL | BKN | reb | 14 | 12.50 | 0.08 | 0.07 |  | 0.29 | 2.57 | False | other | 120 | 43 | 44 | 1.03 | 0.99 | 0.28 | 29.93 | 10.17 | 37.23 | 29.00 | 32.80 | 2025-02-08 | 27 | 6 | games (all roles) | 2023-04-09 | reb 1.03 pts 1.00 ast 1.00 |
| 2025-11-18 | LeBron James | LAL | UTA | ast | 8 | 6.50 | 0.15 | 0.15 | 0.15 | 0.55 | 2.56 | True | new_or_early | 120 | 0 | 221 | 1.00 | 1.00 | 0.60 | 33.08 | 23.55 | 38.60 | 32.00 | 35.65 | 2025-04-11 | 30 | 12 | games (all roles) | 2023-12-07 | reb 0.99 pts 1.02 ast 1.05 |
| 2026-03-22 | Peyton Watson | DEN | POR | pts | 20 | 11.00 | 0.09 | 0.08 |  | 0.32 | 2.52 | False | other | 120 | 49 | 46 | 1.05 | 0.94 | 0.33 | 35.58 | 26.66 | 41.94 | 35.40 | 35.85 | 2026-02-04 | 20 | 14 | games (all roles) | 2024-04-10 | reb 0.98 pts 1.01 ast 1.00 |
| 2025-12-13 | Victor Wembanyama | SAS | OKC | pts+reb | 36 | 5.80 | 0.17 | 0.16 | 0.16 | 0.60 | 2.48 | False | other | 120 | 12 | 29 | 1.04 | 0.99 | 0.55 | 35.47 | 30.55 | 40.23 | 35.80 | 34.10 | 2025-11-14 | 21 | 31 | games (all roles) | 2023-11-12 | reb 1.00 pts 0.95 ast 0.95 |
| 2025-12-18 | Marvin Bagley III | WAS | SAS | pts | 15 | 7.75 | 0.13 | 0.12 |  | 0.43 | 2.31 | False | other | 120 | 20 | 4 | 0.98 | 0.98 | 0.42 | 25.62 | 14.17 | 36.81 | 27.20 | 19.35 | 2025-12-14 | 19 | 13 | games (all roles) | 2022-12-31 | reb 0.99 pts 0.99 ast 1.01 |
| 2026-03-12 | Ivica Zubac | IND | PHX | reb | 12 | 8.00 | 0.12 | 0.12 |  | 0.41 | 2.29 | False | other | 120 | 43 | 38 | 1.11 | 0.97 | 0.40 | 29.56 | 21.38 | 36.23 | 28.20 | 29.10 | 2026-02-02 | 16 | 6 | games (all roles) | 2024-10-30 | reb 1.00 pts 0.98 ast 0.96 |
| 2025-11-16 | Amen Thompson | HOU | ORL | reb | 10 | 7.50 | 0.13 | 0.12 |  | 0.43 | 2.26 | True | other | 120 | 11 | 2 | 1.01 | 1.04 | 0.43 | 34.97 | 26.57 | 41.63 | 36.40 | 33.05 | 2025-11-14 | 39 | 10 | games (all roles) | 2024-01-21 | reb 0.96 pts 0.99 ast 0.95 |
| 2025-10-28 | Joel Embiid | PHI | WAS | reb | 12 | 12.50 | 0.08 | 0.07 |  | 0.26 | 2.25 | False | new_or_early | 120 | 2 | 3 | 1.04 | 1.01 | 0.26 | 27.06 | 16.89 | 35.22 | 27.20 | 29.40 | 2025-10-25 | 23 | 7 | games (all roles) | 2022-11-07 | reb 1.12 pts 1.04 ast 1.06 |
| 2025-11-08 | De'Aaron Fox | SAS | NOP | pts | 25 | 9.50 | 0.11 | 0.10 |  | 0.34 | 2.25 | False | new_or_early | 120 | 0 | 241 | 1.00 | 1.00 | 0.36 | 33.82 | 26.70 | 40.28 | 32.40 | 33.95 | 2025-03-12 | 31 | 24 | games (all roles) | 2023-12-12 | reb 1.03 pts 1.01 ast 0.99 |
| 2026-01-16 | Domantas Sabonis | SAC | WAS | reb | 16 | 7.25 | 0.14 | 0.13 |  | 0.44 | 2.19 | False | other | 120 | 11 | 61 | 1.03 | 1.02 | 0.44 | 33.19 | 25.33 | 39.72 | 31.40 | 33.70 | 2025-11-16 | 21 | 6 | games (all roles) | 2024-01-27 | reb 1.13 pts 1.03 ast 1.04 |
| 2025-10-22 | Brice Sensabaugh | UTA | LAC | reb | 6 | 10.00 | 0.10 | 0.09 |  | 0.32 | 2.18 | False | new_or_early | 103 | 0 | 192 | 1.00 | 1.00 | 0.32 | 30.58 | 19.17 | 40.82 | 32.20 | 25.00 | 2025-04-13 | 23 | 4 | games (all roles) | 2023-10-25 | reb 0.95 pts 1.00 ast 1.00 |
| 2025-11-03 | Amen Thompson | HOU | DAL | reb | 12 | 12.50 | 0.08 | 0.07 |  | 0.25 | 2.18 | False | new_or_early | 120 | 5 | 2 | 0.98 | 1.05 | 0.25 | 32.34 | 24.34 | 40.91 | 33.20 | 32.80 | 2025-11-01 | 39 | 5 | games (all roles) | 2024-01-10 | reb 1.04 pts 1.00 ast 0.99 |
| 2025-11-30 | Amen Thompson | HOU | UTA | reb | 12 | 10.50 | 0.10 | 0.09 |  | 0.30 | 2.17 | False | other | 120 | 16 | 4 | 1.03 | 1.02 | 0.30 | 37.85 | 29.18 | 43.94 | 39.40 | 35.20 | 2025-11-26 | 31 | 8 | games (all roles) | 2024-01-31 | reb 0.98 pts 1.03 ast 1.06 |

Hit 2/20; flat-stake P&L -6.0u; mean p_model 0.40 vs mean p_book 0.11.

Rungs with |p_model - p_book| >= 0.30: 14,334; model above book on 2%; of those, hit 0.420 vs mean p_book 0.335 vs mean p_model 0.683.

### Does the model add information beyond the price?

- all, vs Sportsbet fair (two-way where quoted, else proportional): {'n': 664048, 'logloss_market': 0.56068, 'logloss_model': 0.58143, 'logloss_both': 0.56064, 'coef_market': 1.034, 'coef_model': 0.039, 'coef_model_se': 0.005}
- all, vs cross-book consensus (two-way de-vig median, n books>=1): {'n': 506175, 'logloss_market': 0.59535, 'logloss_model': 0.61667, 'logloss_both': 0.59534, 'coef_market': 1.046, 'coef_model': 0.018, 'coef_model_se': 0.006}
- 2024-25, vs Sportsbet fair (two-way where quoted, else proportional): {'n': 214087, 'logloss_market': 0.56373, 'logloss_model': 0.58394, 'logloss_both': 0.56371, 'coef_market': 1.056, 'coef_model': 0.025, 'coef_model_se': 0.009}
- 2024-25, vs cross-book consensus (two-way de-vig median, n books>=1): {'n': 127874, 'logloss_market': 0.62426, 'logloss_model': 0.64531, 'logloss_both': 0.62425, 'coef_market': 1.095, 'coef_model': -0.022, 'coef_model_se': 0.012}
- 2025-26, vs Sportsbet fair (two-way where quoted, else proportional): {'n': 449961, 'logloss_market': 0.55909, 'logloss_model': 0.58021, 'logloss_both': 0.55906, 'coef_market': 1.029, 'coef_model': 0.039, 'coef_model_se': 0.006}
- 2025-26, vs cross-book consensus (two-way de-vig median, n books>=1): {'n': 378301, 'logloss_market': 0.58546, 'logloss_model': 0.60673, 'logloss_both': 0.58544, 'coef_market': 1.036, 'coef_model': 0.027, 'coef_model_se': 0.006}

### Buckets, all (backing every Over at Sportsbet's price, 1u flat; 90% CI resamples game days)

By projected edge p_model - p_fair:

| bucket | n | days | hit | mean_p_book | mean_p_fair | mean_p_model | hit_minus_p_fair | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <-0.3 | 7582 | 225 | 0.633 | 0.691 | 0.642 | 0.271 | -0.009 | 1.522 | -0.083 | -0.128 | -0.043 |
| -0.3..-0.2 | 24869 | 252 | 0.567 | 0.612 | 0.569 | 0.332 | -0.002 | 1.804 | -0.077 | -0.103 | -0.050 |
| -0.2..-0.1 | 109590 | 252 | 0.501 | 0.550 | 0.511 | 0.372 | -0.010 | 2.219 | -0.106 | -0.122 | -0.088 |
| -0.1..-0.05 | 123256 | 252 | 0.456 | 0.505 | 0.469 | 0.396 | -0.013 | 2.817 | -0.127 | -0.141 | -0.113 |
| -0.05..0 | 159014 | 252 | 0.468 | 0.509 | 0.473 | 0.448 | -0.005 | 3.090 | -0.112 | -0.125 | -0.099 |
| 0..0.05 | 132016 | 252 | 0.512 | 0.558 | 0.518 | 0.542 | -0.006 | 2.667 | -0.105 | -0.119 | -0.091 |
| 0.05..0.1 | 70079 | 252 | 0.521 | 0.560 | 0.521 | 0.592 | 0.000 | 2.404 | -0.087 | -0.104 | -0.070 |
| 0.1..0.2 | 33948 | 251 | 0.457 | 0.498 | 0.463 | 0.596 | -0.006 | 2.496 | -0.092 | -0.117 | -0.067 |
| 0.2..0.3 | 3321 | 215 | 0.400 | 0.426 | 0.396 | 0.627 | 0.004 | 2.716 | -0.057 | -0.138 | 0.030 |
| >=0.3 | 373 | 72 | 0.391 | 0.367 | 0.342 | 0.688 | 0.050 | 3.119 | 0.042 | -0.170 | 0.255 |

By model EV at the offered price (price x p_model - 1):

| bucket | n | days | hit | mean_p_book | mean_p_fair | mean_p_model | hit_minus_p_fair | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <0 | 529189 | 252 | 0.510 | 0.557 | 0.517 | 0.452 | -0.007 | 2.526 | -0.106 | -0.115 | -0.098 |
| 0..0.05 | 43208 | 252 | 0.530 | 0.576 | 0.535 | 0.589 | -0.005 | 2.270 | -0.096 | -0.113 | -0.078 |
| 0.05..0.1 | 26959 | 252 | 0.448 | 0.489 | 0.455 | 0.525 | -0.007 | 2.662 | -0.101 | -0.123 | -0.080 |
| 0.1..0.2 | 30397 | 252 | 0.370 | 0.409 | 0.380 | 0.467 | -0.010 | 3.159 | -0.116 | -0.141 | -0.092 |
| 0.2..0.5 | 27460 | 252 | 0.279 | 0.315 | 0.292 | 0.408 | -0.013 | 4.054 | -0.129 | -0.156 | -0.099 |
| 0.5..1 | 5999 | 250 | 0.196 | 0.220 | 0.205 | 0.363 | -0.009 | 5.566 | -0.134 | -0.192 | -0.075 |
| >=1 | 836 | 195 | 0.178 | 0.155 | 0.144 | 0.356 | 0.034 | 7.582 | 0.100 | -0.056 | 0.255 |

By honest EV (live method: fair + 0.15 x (model - fair), at the offered price):

| bucket | n | days | hit | mean_p_book | mean_p_fair | mean_p_model | hit_minus_p_fair | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <-0.1 | 174292 | 252 | 0.365 | 0.411 | 0.382 | 0.242 | -0.016 | 3.469 | -0.145 | -0.162 | -0.129 |
| -0.1..-0.05 | 405919 | 252 | 0.574 | 0.620 | 0.576 | 0.558 | -0.002 | 2.100 | -0.088 | -0.096 | -0.080 |
| -0.05..0 | 72494 | 252 | 0.363 | 0.403 | 0.375 | 0.464 | -0.012 | 3.251 | -0.119 | -0.140 | -0.100 |
| 0..0.03 | 6992 | 252 | 0.233 | 0.260 | 0.242 | 0.383 | -0.009 | 4.820 | -0.130 | -0.177 | -0.081 |
| 0.03..0.05 | 1923 | 241 | 0.188 | 0.215 | 0.200 | 0.355 | -0.011 | 5.734 | -0.139 | -0.224 | -0.054 |
| 0.05..0.1 | 1759 | 234 | 0.184 | 0.191 | 0.177 | 0.353 | 0.007 | 6.229 | -0.054 | -0.159 | 0.053 |
| >=0.1 | 669 | 181 | 0.170 | 0.150 | 0.140 | 0.356 | 0.030 | 7.735 | 0.090 | -0.075 | 0.275 |

### Buckets, 2024-25 (backing every Over at Sportsbet's price, 1u flat; 90% CI resamples game days)

By projected edge p_model - p_fair:

| bucket | n | days | hit | mean_p_book | mean_p_fair | mean_p_model | hit_minus_p_fair | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <-0.3 | 2238 | 75 | 0.668 | 0.692 | 0.642 | 0.260 | 0.026 | 1.523 | -0.032 | -0.104 | 0.041 |
| -0.3..-0.2 | 6310 | 88 | 0.587 | 0.599 | 0.556 | 0.319 | 0.031 | 1.853 | -0.014 | -0.061 | 0.034 |
| -0.2..-0.1 | 29937 | 88 | 0.500 | 0.554 | 0.514 | 0.376 | -0.014 | 2.134 | -0.106 | -0.133 | -0.079 |
| -0.1..-0.05 | 37714 | 88 | 0.481 | 0.523 | 0.486 | 0.413 | -0.005 | 2.647 | -0.108 | -0.130 | -0.085 |
| -0.05..0 | 52363 | 88 | 0.496 | 0.528 | 0.491 | 0.466 | 0.005 | 2.965 | -0.087 | -0.109 | -0.064 |
| 0..0.05 | 45635 | 88 | 0.550 | 0.586 | 0.544 | 0.568 | 0.006 | 2.504 | -0.074 | -0.096 | -0.051 |
| 0.05..0.1 | 25879 | 88 | 0.563 | 0.595 | 0.552 | 0.624 | 0.010 | 2.218 | -0.072 | -0.097 | -0.046 |
| 0.1..0.2 | 12743 | 88 | 0.488 | 0.529 | 0.491 | 0.624 | -0.003 | 2.288 | -0.084 | -0.123 | -0.046 |
| 0.2..0.3 | 1206 | 73 | 0.400 | 0.450 | 0.418 | 0.649 | -0.018 | 2.495 | -0.102 | -0.235 | 0.038 |
| >=0.3 | 62 | 20 | 0.403 | 0.392 | 0.364 | 0.708 | 0.039 | 2.835 | -0.030 | -0.627 | 0.460 |

By model EV at the offered price (price x p_model - 1):

| bucket | n | days | hit | mean_p_book | mean_p_fair | mean_p_model | hit_minus_p_fair | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <0 | 166903 | 88 | 0.537 | 0.575 | 0.534 | 0.476 | 0.002 | 2.411 | -0.085 | -0.099 | -0.072 |
| 0..0.05 | 15955 | 88 | 0.571 | 0.606 | 0.563 | 0.620 | 0.008 | 2.099 | -0.065 | -0.095 | -0.037 |
| 0.05..0.1 | 9815 | 88 | 0.488 | 0.520 | 0.483 | 0.558 | 0.005 | 2.476 | -0.075 | -0.113 | -0.035 |
| 0.1..0.2 | 10529 | 88 | 0.399 | 0.434 | 0.403 | 0.496 | -0.004 | 2.970 | -0.092 | -0.132 | -0.054 |
| 0.2..0.5 | 8982 | 88 | 0.297 | 0.333 | 0.309 | 0.431 | -0.013 | 3.909 | -0.119 | -0.165 | -0.074 |
| 0.5..1 | 1704 | 88 | 0.181 | 0.219 | 0.203 | 0.360 | -0.022 | 5.830 | -0.197 | -0.288 | -0.097 |
| >=1 | 199 | 68 | 0.171 | 0.144 | 0.134 | 0.324 | 0.037 | 8.082 | 0.109 | -0.197 | 0.415 |

By honest EV (live method: fair + 0.15 x (model - fair), at the offered price):

| bucket | n | days | hit | mean_p_book | mean_p_fair | mean_p_model | hit_minus_p_fair | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <-0.1 | 48202 | 88 | 0.374 | 0.414 | 0.384 | 0.245 | -0.010 | 3.466 | -0.127 | -0.151 | -0.101 |
| -0.1..-0.05 | 139434 | 88 | 0.596 | 0.633 | 0.588 | 0.576 | 0.008 | 2.010 | -0.068 | -0.081 | -0.055 |
| -0.05..0 | 23289 | 88 | 0.382 | 0.418 | 0.389 | 0.487 | -0.006 | 3.146 | -0.100 | -0.133 | -0.067 |
| 0..0.03 | 2008 | 88 | 0.226 | 0.262 | 0.243 | 0.388 | -0.017 | 4.904 | -0.167 | -0.261 | -0.076 |
| 0.03..0.05 | 535 | 86 | 0.157 | 0.208 | 0.193 | 0.346 | -0.036 | 6.229 | -0.256 | -0.403 | -0.104 |
| 0.05..0.1 | 471 | 82 | 0.170 | 0.185 | 0.172 | 0.344 | -0.002 | 6.546 | -0.110 | -0.286 | 0.070 |
| >=0.1 | 148 | 58 | 0.162 | 0.134 | 0.124 | 0.313 | 0.038 | 8.473 | 0.167 | -0.245 | 0.585 |

### Buckets, 2025-26 (backing every Over at Sportsbet's price, 1u flat; 90% CI resamples game days)

By projected edge p_model - p_fair:

| bucket | n | days | hit | mean_p_book | mean_p_fair | mean_p_model | hit_minus_p_fair | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <-0.3 | 5344 | 150 | 0.618 | 0.690 | 0.642 | 0.275 | -0.024 | 1.522 | -0.105 | -0.159 | -0.052 |
| -0.3..-0.2 | 18559 | 164 | 0.560 | 0.617 | 0.574 | 0.337 | -0.013 | 1.787 | -0.099 | -0.129 | -0.067 |
| -0.2..-0.1 | 79653 | 164 | 0.501 | 0.548 | 0.510 | 0.370 | -0.009 | 2.251 | -0.105 | -0.126 | -0.084 |
| -0.1..-0.05 | 85542 | 164 | 0.445 | 0.497 | 0.461 | 0.388 | -0.016 | 2.891 | -0.135 | -0.152 | -0.117 |
| -0.05..0 | 106651 | 164 | 0.454 | 0.500 | 0.464 | 0.440 | -0.011 | 3.151 | -0.125 | -0.140 | -0.109 |
| 0..0.05 | 86381 | 164 | 0.491 | 0.543 | 0.504 | 0.528 | -0.013 | 2.754 | -0.121 | -0.138 | -0.104 |
| 0.05..0.1 | 44200 | 164 | 0.496 | 0.540 | 0.502 | 0.573 | -0.006 | 2.514 | -0.096 | -0.119 | -0.071 |
| 0.1..0.2 | 21205 | 163 | 0.439 | 0.480 | 0.446 | 0.580 | -0.008 | 2.621 | -0.098 | -0.129 | -0.064 |
| 0.2..0.3 | 2115 | 142 | 0.401 | 0.412 | 0.384 | 0.615 | 0.017 | 2.843 | -0.031 | -0.134 | 0.074 |
| >=0.3 | 311 | 52 | 0.389 | 0.363 | 0.337 | 0.684 | 0.052 | 3.176 | 0.057 | -0.186 | 0.289 |

By model EV at the offered price (price x p_model - 1):

| bucket | n | days | hit | mean_p_book | mean_p_fair | mean_p_model | hit_minus_p_fair | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <0 | 362286 | 164 | 0.498 | 0.548 | 0.510 | 0.441 | -0.011 | 2.579 | -0.116 | -0.126 | -0.105 |
| 0..0.05 | 27253 | 164 | 0.506 | 0.558 | 0.519 | 0.571 | -0.013 | 2.370 | -0.114 | -0.136 | -0.093 |
| 0.05..0.1 | 17144 | 164 | 0.426 | 0.472 | 0.439 | 0.506 | -0.013 | 2.769 | -0.116 | -0.143 | -0.088 |
| 0.1..0.2 | 19868 | 164 | 0.354 | 0.395 | 0.368 | 0.451 | -0.014 | 3.259 | -0.128 | -0.162 | -0.095 |
| 0.2..0.5 | 18478 | 164 | 0.271 | 0.306 | 0.284 | 0.397 | -0.013 | 4.125 | -0.134 | -0.171 | -0.095 |
| 0.5..1 | 4295 | 162 | 0.201 | 0.221 | 0.205 | 0.365 | -0.004 | 5.462 | -0.109 | -0.181 | -0.035 |
| >=1 | 637 | 127 | 0.181 | 0.159 | 0.147 | 0.366 | 0.033 | 7.426 | 0.097 | -0.081 | 0.292 |

By honest EV (live method: fair + 0.15 x (model - fair), at the offered price):

| bucket | n | days | hit | mean_p_book | mean_p_fair | mean_p_model | hit_minus_p_fair | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <-0.1 | 126090 | 164 | 0.362 | 0.410 | 0.381 | 0.241 | -0.019 | 3.470 | -0.152 | -0.174 | -0.132 |
| -0.1..-0.05 | 266485 | 164 | 0.562 | 0.613 | 0.570 | 0.549 | -0.008 | 2.147 | -0.098 | -0.108 | -0.089 |
| -0.05..0 | 49205 | 164 | 0.354 | 0.396 | 0.369 | 0.453 | -0.015 | 3.301 | -0.128 | -0.154 | -0.102 |
| 0..0.03 | 4984 | 164 | 0.236 | 0.260 | 0.242 | 0.381 | -0.006 | 4.787 | -0.114 | -0.174 | -0.055 |
| 0.03..0.05 | 1388 | 155 | 0.200 | 0.217 | 0.202 | 0.358 | -0.002 | 5.543 | -0.094 | -0.198 | 0.011 |
| 0.05..0.1 | 1288 | 152 | 0.189 | 0.193 | 0.179 | 0.356 | 0.010 | 6.114 | -0.033 | -0.157 | 0.099 |
| >=0.1 | 521 | 123 | 0.173 | 0.155 | 0.145 | 0.368 | 0.028 | 7.525 | 0.068 | -0.112 | 0.269 |

### Where the big model-above-book edges come from (ev_model >= 0.5)

| slice | n | share | hit | mean_p_fair | mean_p_model | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|
| back from 14+ days out | 761 | 0.111 | 0.227 | 0.243 | 0.473 | -0.145 | -0.320 | 0.083 |
| season_games_before < 5 | 1016 | 0.149 | 0.228 | 0.214 | 0.408 | -0.026 | -0.172 | 0.147 |
| April (last ~2 weeks of the regular season) | 330 | 0.048 | 0.161 | 0.198 | 0.360 | -0.254 | -0.480 | 0.035 |
| history_games < 40 | 219 | 0.032 | 0.219 | 0.196 | 0.364 | -0.096 | -0.501 | 0.325 |
| none of the above | 4865 | 0.712 | 0.186 | 0.191 | 0.345 | -0.100 | -0.166 | -0.029 |

### Where the big model-below-book gaps come from (p_model - p_book <= -0.30)

| month | n | hit | mean_p_book | mean_p_model |
|---|---|---|---|---|
| 2024-10 | 16 | 0.500 | 0.640 | 0.289 |
| 2024-11 | 682 | 0.695 | 0.654 | 0.255 |
| 2024-12 | 407 | 0.693 | 0.680 | 0.316 |
| 2025-01 | 674 | 0.576 | 0.703 | 0.321 |
| 2025-02 | 439 | 0.731 | 0.699 | 0.326 |
| 2025-03 | 1257 | 0.695 | 0.700 | 0.316 |
| 2025-04 | 379 | 0.652 | 0.698 | 0.285 |
| 2025-10 | 324 | 0.617 | 0.717 | 0.355 |
| 2025-11 | 1722 | 0.612 | 0.701 | 0.341 |
| 2025-12 | 1422 | 0.641 | 0.705 | 0.338 |
| 2026-01 | 2268 | 0.592 | 0.688 | 0.301 |
| 2026-02 | 2172 | 0.639 | 0.691 | 0.320 |
| 2026-03 | 1843 | 0.650 | 0.703 | 0.348 |
| 2026-04 | 510 | 0.622 | 0.686 | 0.290 |

### p_model - p_fair >= 0.10, by stat and season

| season | stat | n | hit | mean_p_fair | mean_p_model | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|
| 2024-25 | ast | 2409 | 0.491 | 0.450 | 0.599 | 0.026 | -0.031 | 0.082 |
| 2024-25 | pts | 5944 | 0.471 | 0.486 | 0.628 | -0.109 | -0.161 | -0.058 |
| 2024-25 | pts+reb | 3814 | 0.495 | 0.521 | 0.662 | -0.141 | -0.209 | -0.071 |
| 2024-25 | reb | 1844 | 0.465 | 0.447 | 0.584 | -0.041 | -0.122 | 0.039 |
| 2025-26 | ast | 2400 | 0.417 | 0.411 | 0.562 | -0.068 | -0.135 | -0.003 |
| 2025-26 | pts | 9213 | 0.437 | 0.445 | 0.589 | -0.099 | -0.142 | -0.055 |
| 2025-26 | pts+reb | 8018 | 0.442 | 0.462 | 0.606 | -0.121 | -0.172 | -0.068 |
| 2025-26 | reb | 4000 | 0.424 | 0.398 | 0.544 | -0.016 | -0.070 | 0.035 |

## 2. Live cards (spots, 31 Oct - 23 Nov 2026)

### Were the saved cards written before tip-off? (file mtime vs first tip of that ET day)

| day | written_utc | first_tip_utc | pregame_file | live_window |
|---|---|---|---|---|
| 2026-10-31 | 11-05 21:26 | 10-31 19:10 | False | False |
| 2026-11-01 | 11-05 21:26 | 11-01 20:40 | False | False |
| 2026-11-02 | 11-05 21:26 | 11-03 00:10 | False | False |
| 2026-11-04 | 11-05 06:50 | 11-05 00:00 | False | True |
| 2026-11-05 | 11-05 21:49 | 11-06 02:10 | True | True |
| 2026-11-06 | 11-06 20:53 | 11-07 00:10 | True | True |
| 2026-11-07 | 11-08 08:24 | 11-07 22:10 | False | True |
| 2026-11-08 | 11-08 22:04 | 11-08 20:40 | False | True |
| 2026-11-09 | 11-09 21:22 | 11-10 00:10 | True | True |
| 2026-11-10 | 11-10 21:17 | 11-11 00:40 | True | True |
| 2026-11-11 | 11-11 21:12 | 11-12 00:10 | True | True |
| 2026-11-12 | 11-12 22:17 | 11-13 00:10 | True | True |
| 2026-11-13 | 11-13 23:28 | 11-14 00:10 | True | True |
| 2026-11-14 | 11-14 21:57 | 11-15 00:10 | True | True |
| 2026-11-15 | 11-16 01:04 | 11-15 18:10 | False | True |
| 2026-11-16 | 11-16 23:14 | 11-17 00:10 | True | True |
| 2026-11-17 | 11-17 23:46 | 11-18 00:40 | True | True |
| 2026-11-18 | 11-18 22:10 | 11-19 00:10 | True | True |
| 2026-11-19 | 11-20 00:42 | 11-20 01:10 | True | True |
| 2026-11-20 | 11-21 05:45 | 11-21 00:10 | False | True |
| 2026-11-21 | 11-21 22:38 | 11-21 18:10 | False | True |
| 2026-11-22 | 11-22 22:42 | 11-22 23:10 | True | True |
| 2026-11-23 | 11-23 09:21 | 11-24 00:10 | True | True |

grade_day only reads the card (mtime unchanged after grading, asserted). Each file is the *last* run of its day, so if the last run was after tip it may include post-tip news or prices.

Per bet (file time vs that player's own tip), live window: written before his tip 206, after 31, unknown 0; after-tip days: ['2026-11-04', '2026-11-07', '2026-11-15', '2026-11-20', '2026-11-21'].

Rows 324; graded (played and triggered) 283; void/DNP 41. Kinds: {'SGM': 37, 'single': 246}. Grades: {'A': 41, 'B': 65, 'C': 56, 'FI': 30, 'FT': 7, 'FW': 27, 'IF': 28, 'NB': 17, 'PP': 12}.
Rows voided although the exact name has a box score that day (name-key mismatch): 0.
SGM rows: 37; their p_mkt is NOT a market price: it is the product of de-vigged AU-median legs x the model's correlation lift, and price is a builder estimate (factor x book legs), not a quoted price.
Rows where offered price x p_mkt > 1.15 (book far above the de-vigged median: stale or off-market price): 13 of 283; hit 0.308 vs their mean p_mkt 0.228.
base_min missing on 262 rows; base_min < 15 on 2.
CLV available on 245 singles: mean +0.024, beat close 11%, exactly equal to close 85% (the 'close' is often the same snapshot the card priced off), worse than close 4%, median close taken 160 min before tip.

### Live: top 20 by |p_model - p_mkt|

| day | player | team | kind | bet | book | price | p_book | p_mkt | p_model | p | ev | ev_model | grade | card | situations | tier | base_min | if_sits | act_min | pts | reb | ast | hit | clv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-10 | Bennett Stirtz | OKC | single | 9+ pts | sportsbet | 2.60 | 0.38 | 0.35 | 0.79 | 0.45 | 0.16 | 1.06 | B | True | role |  |  |  | 18 | 13 | 1 | 1 | True | 0.00 |
| 2026-11-06 | Bilal Coulibaly | WAS | single | 6+ reb | sportsbet | 5.40 | 0.19 | 0.18 | 0.58 | 0.25 | 0.35 | 2.13 | IF | False | if Anthony Davis sits |  |  | Anthony Davis | 24 | 9 | 5 | 0 | False | 0.00 |
| 2026-11-21 | Jeremiah Fears | NOP | single | 20+ pts | betr_au | 3.00 | 0.33 | 0.32 | 0.71 | 0.38 | 0.13 | 1.12 | IF | False | if Zion Williamson sits |  |  | Zion Williamson | 34 | 29 | 5 | 4 | True | 0.03 |
| 2026-11-19 | Gui Santos | GSW | single | 12+ pts | sportsbet | 3.80 | 0.26 | 0.25 | 0.63 | 0.31 | 0.17 | 1.38 | A | True | role; role | fresh | 20.38 |  | 23 | 8 | 3 | 0 | False | 0.31 |
| 2026-11-12 | Moussa Diabaté | CHA | single | 12+ reb | picklebet_au | 3.90 | 0.26 | 0.23 | 0.60 | 0.29 | 0.12 | 1.34 | C | True | role |  |  |  | 32 | 7 | 13 | 2 | True | 0.00 |
| 2026-11-02 | Dyson Daniels | ATL | single | 8+ reb | sportsbet | 3.32 | 0.30 | 0.29 | 0.65 | 0.35 | 0.17 | 1.16 | B | True | role |  |  |  | 31 | 6 | 9 | 4 | True | 0.00 |
| 2026-11-09 | Jarrett Allen | CLE | single | 15+ pts | sportsbet | 3.14 | 0.32 | 0.33 | 0.67 | 0.36 | 0.12 | 1.09 | C | True | role |  |  |  | 19 | 12 | 7 | 1 | False | 0.08 |
| 2026-11-22 | Jaxson Hayes | UTA | single | 9+ reb | sportsbet | 3.60 | 0.28 | 0.24 | 0.57 | 0.24 | -0.15 | 1.04 | FI | False | friend rebound trend |  |  |  | 12 | 8 | 3 | 1 | False | 0.00 |
| 2026-11-19 | Gui Santos | GSW | SGM | 13p/4r/3a | sportsbet | 13.74 | 0.07 | 0.05 | 0.37 | 0.10 | 0.31 | 4.14 | B | False | role; role | fresh | 20.38 |  | 23 | 8 | 3 | 0 | False |  |
| 2026-10-31 | Saddiq Bey | NOP | single | 18+ pts | betr_au | 4.80 | 0.21 | 0.20 | 0.53 | 0.30 | 0.46 | 1.53 | A | True | role |  |  |  | 26 | 25 | 6 | 1 | True | 0.00 |
| 2026-11-08 | Zach LaVine | SAC | single | 4+ reb | sportsbet | 2.67 | 0.37 | 0.37 | 0.70 | 0.44 | 0.19 | 0.87 | B | True | role |  |  |  | 25 | 15 | 4 | 2 | True | 0.24 |
| 2026-11-13 | Bennett Stirtz | OKC | single | 11+ pts | sportsbet | 2.50 | 0.40 | 0.35 | 0.67 | 0.45 | 0.14 | 0.68 | A | True | role |  |  |  | 12 | 5 | 1 | 0 | False | 0.00 |
| 2026-11-15 | Josh Hart | NYK | single | 4+ ast | sportsbet | 4.70 | 0.21 | 0.17 | 0.49 | 0.22 | 0.03 | 1.31 | FW | False | friend trend (minutes flat) |  |  |  | 26 | 0 | 5 | 2 | False | 1.40 |
| 2026-11-07 | Meleek Thomas | CLE | single | 4+ reb | sportsbet | 2.83 | 0.35 | 0.34 | 0.66 | 0.37 | 0.06 | 0.86 | C | False | role |  |  |  | 24 | 9 | 4 | 0 | True | 0.00 |
| 2026-11-19 | Gui Santos | GSW | SGM | 4r/4a | sportsbet | 6.26 | 0.16 | 0.15 | 0.47 | 0.20 | 0.23 | 1.91 | B | False | role; role | fresh | 20.38 |  | 23 | 8 | 3 | 0 | False |  |
| 2026-11-19 | Gui Santos | GSW | SGM | 13p/6r | sportsbet | 12.48 | 0.08 | 0.05 | 0.37 | 0.10 | 0.22 | 3.56 | A | False | role; role | fresh | 20.38 |  | 23 | 8 | 3 | 0 | False |  |
| 2026-11-09 | Ziaire Williams | LAL | single | 12+ pts | betr_au | 3.25 | 0.31 | 0.28 | 0.59 | 0.33 | 0.07 | 0.92 | IF | False | if Austin Reaves sits |  |  | Austin Reaves | 28 | 12 | 2 | 2 | True | 0.20 |
| 2026-11-22 | Will Richard | GSW | single | 10+ pts | betr_au | 2.90 | 0.34 | 0.33 | 0.64 | 0.38 | 0.10 | 0.86 | B | True | role; profile | measured | 12.71 |  | 17 | 3 | 2 | 2 | False | 0.00 |
| 2026-11-13 | Jalen Suggs | ORL | SGM | 3r/5a | picklebet_au | 4.65 | 0.21 | 0.20 | 0.51 | 0.29 | 0.33 | 1.37 | B | False | touches |  |  |  | 21 | 3 | 2 | 3 | False |  |
| 2026-11-02 | Saddiq Bey | NOP | single | 18+ pts | betr_au | 3.70 | 0.27 | 0.26 | 0.57 | 0.36 | 0.33 | 1.09 | A | True | role |  |  |  | 36 | 18 | 5 | 1 | True | 0.00 |

Hit 9/20; flat-stake P&L +10.1u; mean p_model 0.59, mean p_mkt 0.25, mean honest p 0.31.

### Live: top 20 by model EV at the offered price

| day | player | team | kind | bet | book | price | p_book | p_mkt | p_model | p | ev | ev_model | grade | card | situations | tier | base_min | if_sits | act_min | pts | reb | ast | hit | clv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-19 | Gui Santos | GSW | SGM | 13p/4r/3a | sportsbet | 13.74 | 0.07 | 0.05 | 0.37 | 0.10 | 0.31 | 4.14 | B | False | role; role | fresh | 20.38 |  | 23 | 8 | 3 | 0 | False |  |
| 2026-11-19 | Gui Santos | GSW | SGM | 13p/6r | sportsbet | 12.48 | 0.08 | 0.05 | 0.37 | 0.10 | 0.22 | 3.56 | A | False | role; role | fresh | 20.38 |  | 23 | 8 | 3 | 0 | False |  |
| 2026-11-13 | Jalen Suggs | ORL | SGM | 13p/3r/5a | sportsbet | 12.19 | 0.08 | 0.06 | 0.30 | 0.12 | 0.52 | 2.67 | B | False | touches |  |  |  | 21 | 3 | 2 | 3 | False |  |
| 2026-11-13 | Jeremiah Fears | NOP | SGM | 25p/7r | picklebet_au | 11.12 | 0.09 | 0.07 | 0.31 | 0.11 | 0.19 | 2.41 | C | False | role |  |  |  | 34 | 18 | 5 | 7 | False |  |
| 2026-11-13 | Jeremiah Fears | NOP | SGM | 25p/7r/4a | sportsbet | 12.27 | 0.08 | 0.06 | 0.26 | 0.09 | 0.10 | 2.22 | C | False | role |  |  |  | 34 | 18 | 5 | 7 | False |  |
| 2026-11-06 | Bilal Coulibaly | WAS | single | 6+ reb | sportsbet | 5.40 | 0.19 | 0.18 | 0.58 | 0.25 | 0.35 | 2.13 | IF | False | if Anthony Davis sits |  |  | Anthony Davis | 24 | 9 | 5 | 0 | False | 0.00 |
| 2026-11-19 | Gui Santos | GSW | SGM | 4r/4a | sportsbet | 6.26 | 0.16 | 0.15 | 0.47 | 0.20 | 0.23 | 1.91 | B | False | role; role | fresh | 20.38 |  | 23 | 8 | 3 | 0 | False |  |
| 2026-11-09 | Alex Sarr | WAS | single | 5+ ast | betr_au | 8.50 | 0.12 | 0.09 | 0.33 | 0.14 | 0.22 | 1.81 | IF | False | if Bilal Coulibaly sits |  |  | Bilal Coulibaly | 25 | 4 | 8 | 0 | False | -0.15 |
| 2026-11-07 | Evan Mobley | CLE | SGM | 21p/11r/3a | sportsbet | 9.60 | 0.10 | 0.08 | 0.29 | 0.11 | 0.04 | 1.77 | C | False | role |  |  |  | 33 | 12 | 9 | 5 | False |  |
| 2026-11-02 | Bilal Coulibaly | WAS | single | 15+ pts | sportsbet | 7.50 | 0.13 | 0.10 | 0.36 | 0.18 | 0.37 | 1.69 | A | True | role |  |  |  | 33 | 7 | 1 | 2 | False | 0.00 |
| 2026-11-06 | Grayson Allen | CHA | SGM | 17p/3r/4a | sportsbet | 13.31 | 0.08 | 0.05 | 0.20 | 0.08 | 0.03 | 1.61 | C | False | role |  |  |  | 22 | 0 | 2 | 3 | False |  |
| 2026-11-02 | Sam Merrill | CLE | single | 5+ reb | betr_au | 7.00 | 0.14 | 0.12 | 0.37 | 0.16 | 0.12 | 1.59 | B | True | role |  |  |  | 26 | 8 | 3 | 2 | False | 0.00 |
| 2026-10-31 | Jeremiah Fears | NOP | single | 8+ reb | sportsbet | 10.00 | 0.10 | 0.08 | 0.26 | 0.13 | 0.35 | 1.58 | A | False | role |  |  |  | 31 | 20 | 5 | 7 | False | 0.00 |
| 2026-11-09 | Collin Gillespie | PHX | SGM | 3r/5a | betr_au | 6.61 | 0.15 | 0.14 | 0.38 | 0.19 | 0.27 | 1.53 | B | True | bounce |  |  |  | 24 | 6 | 2 | 3 | False |  |
| 2026-10-31 | Saddiq Bey | NOP | single | 18+ pts | betr_au | 4.80 | 0.21 | 0.20 | 0.53 | 0.30 | 0.46 | 1.53 | A | True | role |  |  |  | 26 | 25 | 6 | 1 | True | 0.00 |
| 2026-11-06 | Jakob Poeltl | TOR | single | 10+ reb | betr_au | 5.10 | 0.20 | 0.19 | 0.49 | 0.24 | 0.23 | 1.50 | IF | False | if Scottie Barnes sits |  |  | Scottie Barnes | 31 | 19 | 11 | 2 | True | 0.00 |
| 2026-11-13 | Jeremiah Fears | NOP | SGM | 27p/5r/4a | sportsbet | 7.70 | 0.13 | 0.11 | 0.32 | 0.14 | 0.10 | 1.48 | IF | False | if Trey Murphy III sits |  |  | Trey Murphy III | 34 | 18 | 5 | 7 | False |  |
| 2026-11-12 | Moussa Diabaté | CHA | SGM | 10p/12r | picklebet_au | 6.84 | 0.15 | 0.11 | 0.36 | 0.15 | 0.02 | 1.47 | C | False | role |  |  |  | 32 | 7 | 13 | 2 | False |  |
| 2026-11-08 | Darius Acuff Jr. | SAC | single | 10+ ast | betr_au | 6.25 | 0.16 | 0.16 | 0.39 | 0.21 | 0.32 | 1.43 | B | False | role |  |  |  | 39 | 32 | 5 | 10 | True | 0.23 |
| 2026-11-12 | Caleb Martin | DAL | single | 5+ reb | betr_au | 7.25 | 0.14 | 0.11 | 0.33 | 0.17 | 0.22 | 1.41 | PP | False | price |  |  |  | 21 | 7 | 2 | 5 | False | 0.00 |

Hit 3/20; flat-stake P&L -3.8u; mean p_model 0.36, mean p_mkt 0.11, mean honest p 0.16.

### Live buckets: all graded rows (one per day/player/bet) (n=281)

By projected edge p_model - p_mkt:

| bucket | n | days | hit | mean_p_book | mean_p_mkt | mean_p | mean_p_model | hit_minus_p_mkt | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| <0.05 | 52 | 17 | 0.308 | 0.250 | 0.244 | 0.260 | 0.227 | 0.064 | 4.506 | 0.443 | -0.062 | 1.006 |
| 0.05..0.1 | 47 | 18 | 0.213 | 0.223 | 0.213 | 0.229 | 0.290 | -0.000 | 5.122 | -0.149 | -0.591 | 0.146 |
| 0.1..0.15 | 40 | 17 | 0.150 | 0.235 | 0.222 | 0.248 | 0.349 | -0.072 | 4.763 | -0.333 | -0.671 | 0.039 |
| 0.15..0.2 | 54 | 17 | 0.222 | 0.242 | 0.228 | 0.269 | 0.402 | -0.006 | 4.645 | -0.082 | -0.494 | 0.201 |
| 0.2..0.3 | 67 | 17 | 0.313 | 0.234 | 0.215 | 0.262 | 0.455 | 0.098 | 4.871 | 0.257 | -0.084 | 0.715 |
| >=0.3 | 21 | 13 | 0.429 | 0.270 | 0.251 | 0.312 | 0.589 | 0.177 | 4.577 | 0.432 | -0.264 | 1.405 |

By honest EV at the offered price (what the card ranks on):

| bucket | n | days | hit | mean_p_book | mean_p_mkt | mean_p | mean_p_model | hit_minus_p_mkt | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| <0.04 | 65 | 14 | 0.185 | 0.233 | 0.198 | 0.214 | 0.284 | -0.013 | 4.845 | -0.299 | -0.581 | 0.081 |
| 0.04..0.08 | 61 | 18 | 0.344 | 0.266 | 0.254 | 0.282 | 0.379 | 0.091 | 4.051 | 0.298 | -0.008 | 0.542 |
| 0.08..0.12 | 55 | 20 | 0.200 | 0.257 | 0.244 | 0.282 | 0.398 | -0.044 | 4.384 | -0.307 | -0.639 | 0.030 |
| 0.12..0.2 | 52 | 18 | 0.365 | 0.253 | 0.252 | 0.292 | 0.432 | 0.113 | 4.452 | 0.581 | 0.152 | 1.246 |
| >=0.2 | 48 | 15 | 0.229 | 0.179 | 0.182 | 0.230 | 0.375 | 0.047 | 6.338 | 0.260 | -0.227 | 0.769 |

By model EV at the offered price:

| bucket | n | days | hit | mean_p_book | mean_p_mkt | mean_p | mean_p_model | hit_minus_p_mkt | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| <0.25 | 61 | 17 | 0.279 | 0.270 | 0.255 | 0.274 | 0.257 | 0.023 | 3.975 | 0.121 | -0.289 | 0.540 |
| 0.25..0.5 | 72 | 21 | 0.236 | 0.260 | 0.250 | 0.275 | 0.363 | -0.014 | 4.349 | -0.009 | -0.355 | 0.323 |
| 0.5..1 | 90 | 22 | 0.278 | 0.241 | 0.228 | 0.267 | 0.422 | 0.050 | 4.528 | 0.063 | -0.216 | 0.357 |
| >=1 | 58 | 15 | 0.259 | 0.179 | 0.164 | 0.213 | 0.416 | 0.095 | 6.479 | 0.209 | -0.151 | 0.650 |

### Live buckets: live window (4 Nov on), card written before that player's tip (n=204)

By projected edge p_model - p_mkt:

| bucket | n | days | hit | mean_p_book | mean_p_mkt | mean_p | mean_p_model | hit_minus_p_mkt | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| <0.05 | 39 | 11 | 0.308 | 0.264 | 0.259 | 0.275 | 0.239 | 0.049 | 4.105 | 0.214 | -0.261 | 0.681 |
| 0.05..0.1 | 37 | 13 | 0.243 | 0.235 | 0.224 | 0.239 | 0.299 | 0.019 | 4.872 | -0.035 | -0.564 | 0.265 |
| 0.1..0.15 | 29 | 10 | 0.103 | 0.229 | 0.216 | 0.239 | 0.341 | -0.112 | 5.014 | -0.472 | -0.881 | -0.095 |
| 0.15..0.2 | 34 | 13 | 0.206 | 0.244 | 0.230 | 0.267 | 0.402 | -0.024 | 4.535 | -0.153 | -0.820 | 0.220 |
| 0.2..0.3 | 49 | 13 | 0.286 | 0.235 | 0.218 | 0.262 | 0.459 | 0.068 | 4.880 | 0.163 | -0.210 | 0.769 |
| >=0.3 | 16 | 9 | 0.312 | 0.270 | 0.251 | 0.309 | 0.593 | 0.062 | 4.798 | -0.036 | -0.594 | 0.833 |

By honest EV at the offered price (what the card ranks on):

| bucket | n | days | hit | mean_p_book | mean_p_mkt | mean_p | mean_p_model | hit_minus_p_mkt | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| <0.04 | 54 | 10 | 0.204 | 0.240 | 0.205 | 0.220 | 0.288 | -0.001 | 4.743 | -0.225 | -0.526 | 0.226 |
| 0.04..0.08 | 41 | 14 | 0.293 | 0.268 | 0.258 | 0.284 | 0.375 | 0.035 | 3.978 | 0.091 | -0.390 | 0.392 |
| 0.08..0.12 | 38 | 15 | 0.237 | 0.260 | 0.247 | 0.286 | 0.405 | -0.010 | 4.309 | -0.163 | -0.623 | 0.265 |
| 0.12..0.2 | 42 | 13 | 0.310 | 0.259 | 0.258 | 0.299 | 0.448 | 0.052 | 4.328 | 0.285 | -0.140 | 0.727 |
| >=0.2 | 29 | 11 | 0.172 | 0.174 | 0.181 | 0.222 | 0.371 | -0.009 | 6.588 | -0.061 | -0.582 | 0.608 |

By model EV at the offered price:

| bucket | n | days | hit | mean_p_book | mean_p_mkt | mean_p | mean_p_model | hit_minus_p_mkt | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| <0.25 | 50 | 12 | 0.280 | 0.281 | 0.264 | 0.283 | 0.269 | 0.016 | 3.735 | 0.014 | -0.378 | 0.398 |
| 0.25..0.5 | 47 | 15 | 0.234 | 0.263 | 0.256 | 0.277 | 0.365 | -0.022 | 4.241 | -0.052 | -0.552 | 0.338 |
| 0.5..1 | 65 | 16 | 0.231 | 0.244 | 0.231 | 0.268 | 0.428 | 0.000 | 4.513 | -0.133 | -0.422 | 0.108 |
| >=1 | 42 | 11 | 0.238 | 0.179 | 0.165 | 0.209 | 0.418 | 0.073 | 6.580 | 0.141 | -0.223 | 0.617 |

### Live buckets: card bets + triggered IF, live window, written before tip (n=70)

By projected edge p_model - p_mkt:

| bucket | n | days | hit | mean_p_book | mean_p_mkt | mean_p | mean_p_model | hit_minus_p_mkt | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| <0.05 | 6 | 4 | 0.333 | 0.256 | 0.294 | 0.294 | 0.288 | 0.039 | 4.768 | 0.293 | -1.000 | 0.940 |
| 0.05..0.1 | 7 | 5 | 0.143 | 0.262 | 0.274 | 0.292 | 0.351 | -0.132 | 3.959 | -0.627 | -1.000 | -0.288 |
| 0.1..0.15 | 13 | 8 | 0.154 | 0.238 | 0.239 | 0.265 | 0.357 | -0.085 | 4.571 | -0.060 | -1.000 | 1.471 |
| 0.15..0.2 | 13 | 10 | 0.231 | 0.243 | 0.240 | 0.279 | 0.404 | -0.009 | 4.516 | -0.023 | -1.000 | 0.820 |
| 0.2..0.3 | 21 | 11 | 0.476 | 0.253 | 0.235 | 0.282 | 0.479 | 0.241 | 4.341 | 0.910 | 0.371 | 1.660 |
| >=0.3 | 10 | 9 | 0.500 | 0.317 | 0.300 | 0.363 | 0.658 | 0.200 | 3.316 | 0.542 | -0.156 | 1.271 |

By honest EV at the offered price (what the card ranks on):

| bucket | n | days | hit | mean_p_book | mean_p_mkt | mean_p | mean_p_model | hit_minus_p_mkt | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.04..0.08 | 19 | 8 | 0.368 | 0.280 | 0.272 | 0.298 | 0.415 | 0.096 | 3.798 | 0.343 | -0.385 | 0.967 |
| 0.08..0.12 | 18 | 10 | 0.278 | 0.265 | 0.250 | 0.291 | 0.456 | 0.028 | 4.082 | 0.062 | -0.485 | 0.783 |
| 0.12..0.2 | 21 | 11 | 0.381 | 0.279 | 0.276 | 0.321 | 0.479 | 0.105 | 3.795 | 0.403 | -0.229 | 1.076 |
| >=0.2 | 12 | 6 | 0.250 | 0.180 | 0.197 | 0.233 | 0.381 | 0.053 | 6.119 | 0.394 | -0.617 | 2.011 |

By model EV at the offered price:

| bucket | n | days | hit | mean_p_book | mean_p_mkt | mean_p | mean_p_model | hit_minus_p_mkt | avg_price | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| <0.25 | 5 | 4 | 0.400 | 0.359 | 0.382 | 0.387 | 0.389 | 0.018 | 2.804 | 0.154 | -1.000 | 0.923 |
| 0.25..0.5 | 17 | 9 | 0.118 | 0.271 | 0.277 | 0.303 | 0.379 | -0.159 | 3.854 | -0.559 | -1.000 | -0.014 |
| 0.5..1 | 32 | 14 | 0.344 | 0.259 | 0.248 | 0.291 | 0.455 | 0.096 | 4.206 | 0.317 | -0.126 | 0.876 |
| >=1 | 16 | 7 | 0.500 | 0.214 | 0.206 | 0.254 | 0.487 | 0.294 | 5.292 | 1.214 | 0.505 | 2.217 |

### Live totals (1u flat at the offered price)

| set | n | hits | exp_honest | exp_mkt | exp_model | exp_book | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|---|
| all graded rows | 281 | 74 | 72.89 | 63.63 | 103.90 | 67.30 | 0.09 | -0.07 | 0.25 |
| live window, pregame | 204 | 50 | 53.38 | 47.13 | 75.91 | 49.75 | -0.02 | -0.18 | 0.10 |
| card + triggered IF, pregame | 70 | 23 | 20.44 | 17.84 | 30.73 | 18.11 | 0.30 | 0.02 | 0.68 |
| card only, pregame | 45 | 15 | 13.63 | 11.79 | 20.37 | 11.99 | 0.35 | -0.12 | 0.84 |
| not card, not IF, pregame | 134 | 27 | 32.94 | 29.29 | 45.18 | 31.64 | -0.19 | -0.49 | -0.01 |
| singles, pregame | 173 | 45 | 47.44 | 42.55 | 64.86 | 44.66 | 0.01 | -0.14 | 0.16 |
| SGM, pregame | 31 | 5 | 5.94 | 4.58 | 11.05 | 5.09 | -0.22 | -0.82 | 0.12 |

### Live by grade (all graded rows)

| grade | n | hit | exp_honest | exp_mkt | exp_model | roi | roi_lo90 | roi_hi90 |
|---|---|---|---|---|---|---|---|---|
| A | 41 | 0.341 | 0.278 | 0.227 | 0.402 | 0.403 | -0.097 | 0.986 |
| B | 65 | 0.231 | 0.264 | 0.225 | 0.399 | 0.028 | -0.398 | 0.452 |
| C | 56 | 0.321 | 0.269 | 0.237 | 0.421 | 0.234 | -0.146 | 0.584 |
| FI | 29 | 0.138 | 0.184 | 0.184 | 0.289 | -0.493 | -1.000 | -0.158 |
| FT | 7 | 0.286 | 0.310 | 0.246 | 0.270 | 0.014 | -1.000 | 1.367 |
| FW | 27 | 0.333 | 0.249 | 0.215 | 0.251 | 0.263 | -0.267 | 0.753 |
| IF | 27 | 0.333 | 0.263 | 0.231 | 0.394 | 0.482 | -0.125 | 1.153 |
| NB | 17 | 0.176 | 0.278 | 0.274 | 0.315 | -0.044 | -0.724 | 1.000 |
| PP | 12 | 0.000 | 0.268 | 0.226 | 0.407 | -1.000 | -1.000 | -1.000 |

All graded rows: hits 74 vs expected honest 72.9, market 63.6, model 103.9, book 1/price 67.3 (n 281).

## 3. bets/bet_log.csv

26 rows; with odds 19; with stake 6; results {'W': 18, 'open': 1, 'L': 7}. No model or market probability is logged, so the log cannot be bucketed by edge; it is listed for context only.
