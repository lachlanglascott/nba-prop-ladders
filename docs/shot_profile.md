# Angle K: shot profile vs defence (14 Nov 2026)

Source: stats.nba.com shot dashboards, weekly as-at snapshots (`sources/shot_profile.py`, 48 per query, 2024-25 to
2026-27). Model: `shot_profile.py`. Design: `plans/2026-11-14-shot-profile-design.md`.

**Trigger:** a post on SAC under Doug Christie: they take away corners and the rim, so spot-up corner shooters have bad
matchups, and pull-up guards and centres with touch feast. The data agrees on the scheme. SAC allow the lowest share
of rim attempts (rank 1-2) and the highest share of floater-zone (non-RA paint) shots (30th) in both 2025-26 and
2026-27, with low corner-three shares (2nd and 5th this season) and high above-the-break shares.

## Predictive test (player-games 10+ min, expected = his trailing-40 rate x minutes; slope 1 = fully real)

| Target | Factor | Slope (± se) | Controlling for angle H |
|---|---|---|---|
| 3PA | threes allowed per game (volume only) | 0.94 ± 0.05 | angle H's points factor on threes: 0.13 ± 0.07 |
| 3PA | profile on top of volume (C&S / corner mix) | 0.83 ± 0.19 | |
| 3PM | combined f3 | 0.99 ± 0.10 | 2024-25 1.05, 2025-26 1.03 |
| pts | zone share x his points by zone | 0.39 ± 0.08 over angle H | 2024-25 0.45, 2025-26 0.31 |

- Most of the threes signal is volume (sd of log factor 4.7%); the profile adds a real but small part (sd 1.3%).
- By bucket, actual/expected 3PM: f3 ≤ 0.90 → 0.88-0.89, 1.05-1.10 → 1.08, 1.10-1.15 → 1.14 (780 games).
- The old model put angle H's points factor on 3PA, and it barely predicts threes.

## In spots
- 3PA rate × f3 (replaces the points factor); points rate × fpts^0.4.
- `profile` spot: f3 ≥ 1.10 and 4+ 3PA/36 → 3PM single, **graded C** (no threes odds history, so no price test).
  The market may already price threes-allowed volume, which is a common stat.
- The slate shows the shot-profile line (chip + bet note) on any 3PM or points bet whose factor is 3%+ from 1.

## Next
- Price-test once live 3PM odds accumulate (snapshots from 14 Nov), or buy historical `player_threes`.
