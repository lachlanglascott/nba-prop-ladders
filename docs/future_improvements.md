# Future improvements (from the 24 Nov 2026 audits, docs/audits/)

Agreed with the user on 24 Nov: done now = honest live record (step 1), P(sits) recalibration, minutes-blend
THIS_SEASON_MIN_MULT = 3. The rest is parked here, in priority order.

1. **Engine bugs (feature_eliminator.md).**
   - Rates unshrunk when there is no baseline: a rookie's rate from one game (Jamison Battle, 0.0 pts projected).
     `blend36` falls back to the raw matching rate when the prior is None; shrink by minutes, not games.
   - A matching sample of only 0-minute games gives NaN rates and `simulate` raises (would crash a slate;
     Prosper 15 Dec 2025, Josh Dix 6 Nov 2026). Drop 0-minute rows from the matching sample before the blends.
2. **Drop lineup-matched per-minute rates (feature_eliminator.md).** They hurt every stat in every season
   (pts −125, reb −93, ast −62 ×1e-3 deviance), worst for role players with a key absence (grade A's home).
   Use season per-36 × usage instead. Re-test with `audit_ablation`, switch on with approval.
3. **Re-score grade A on 5 PM-known absences (backtest_investigator.md issues 2, 3, 9).** The fresh-absence
   "+15% at EV>10%, n=156" has no committed code and used realised absences. Rebuild as code using the cached
   injury reports (Out/Doubtful vs Questionable-then-sat vs late scratch), player-game-clustered CIs.
   A half-written start is in /tmp/wip/fresh_check.py (not committed).
4. **Traded players counted as absent (backtest_investigator.md issue 7).** `spots._game_table` flags a traded
   player as absent from every game of the team he wasn't on yet (27.7% of 2025-26 absent flags). Use stints.
   Also derive the season from the as-of date (matchup/opp_position default to 2026-27 for past dates).

Also open: weight current-season role over last season's matching games (Bridges: a rates problem, not minutes);
commit the luck ≥ 1.10 and touches backtests as code; pull the 2023-24 props season as an untouched holdout;
a separate market ratio for prices ≤ $1.15; pre-registered live test of the confidence c in {0.05, 0.10, 0.15}
at ~500 graded pregame bets; stop showing next-best / price plays / friend tips as bets (−19% live off the card).
