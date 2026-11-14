# Shot profile vs defence (angle K) — design

**Trigger:** the user asked about adding catch-and-shoot threes. A post on SAC under Doug Christie argued that
spot-up / corner shooters have bad matchups and pull-up guards and centres with touch feast. The data
agrees: SAC allow the lowest share of rim attempts and the highest share of floater-zone (non-RA paint)
shots in both 2025-26 and 2026-27, with low corner-three shares and high above-the-break shares.

## Idea
Match the player's shot profile against what tonight's defence allows, by shot type.

## Data (public, stats.nba.com, cached in data/raw/nba_stats/shotprofile/, as-at weekly `date_to` snapshots)
- Defence: zone shares allowed (LeagueDashTeamShotLocations, Opponent, By Zone) and catch-and-shoot vs
  all 3PA allowed (LeagueDashOppPtShot).
- Player: zone mix (LeagueDashPlayerShotLocations) and catch-and-shoot / pull-up 3PA (LeagueDashPlayerPtShot).

## Factors (shrunk toward 1.0 by sample)
- **Threes:** his 3PA mix (corner / above-the-break; C&S / pull-up) × tonight's defence's relative attempt
  share in each. Replaces the generic points factor on his 3PA.
- **Points:** his FGA mix (rim / floater / mid / 3) × the defence's relative share allowed. Nudges the points
  rate on top of angle H.

## Test (predictive, 2024-25 + 2025-26)
Does log(factor) explain actual/expected 3PA, 3PM and points, where expected = his trailing rate × minutes
× the existing opponent factors? Test corner/ATB and C&S/pull-up separately; wire in only what predicts.
No historical threes odds exist, so there is no price test: the spot is graded C (0.25u) until live
results show otherwise.

## Spot and slate
- New spot kind `profile`: threes factor ≥ 1.10 on a 3PM single (C, 0.25u); ≤ 0.90 shown as a caution.
- The slate shows the shot-profile line wherever it's relevant (any spot with a threes or points bet and a
  factor away from 1), e.g. "SAC: 30th in floater-zone shots allowed; 38% of his FGA are floaters".
