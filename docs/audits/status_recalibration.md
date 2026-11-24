# Status recalibration (24 Nov 2026)

Follow-up to `backtest_investigator.md` issue 8. `data/processed/status_outcomes_22025.parquet` was built
on 25 Oct, before the 17 Nov `player_key` fix for suffixes glued onto surnames ("MurphyIII,Trey",
"JacksonJr.,Jaren"). Those players never matched the box score, so they counted as "sat".

Rebuilt with `uv run python -m nba_ladders.status_calibration --season-id 22025` and `--season-id 22026`
(no code change needed). The cached reports in `data/raw/injury_reports/` were re-parsed. Every game day
had a report.

- 2025-26: 164 days, 13,392 listings. Written to `data/processed/status_outcomes_22025.parquet` (overwritten).
- 2026-27 to 22 Nov: 34 days, 2,275 listings. Written to `data/processed/status_outcomes_22026.parquet` (new).

## Before / after (P(sits) on the ~5 PM ET report)

| Status | 2025-26 old (n, sat, P) | 2025-26 fixed (n, sat, P) | 2026-27 fixed (n, sat, P) | Pooled fixed (n, P) | `sheet.P_OUT` old → new |
|---|---|---|---|---|---|
| Out | 9,830, 9,825, 99.9% | 9,830, 9,825, 99.9% | 1,660, 1,658, 99.9% | 11,490, 99.9% | 0.999 → 0.999 |
| Doubtful | 345, 342, 99.1% | 345, 342, 99.1% | 46, 45, 97.8% | 391, 99.0% | 0.991 → 0.99 |
| Questionable | 1,492, 791, 53.0% | 1,492, 734, **49.2%** | 300, 158, 52.7% | 1,792, **49.8%** | 0.55 → **0.50** |
| Probable | 590, 72, 12.2% | 590, 41, **6.9%** | 94, 14, 14.9% | 684, **8.0%** | 0.12 → **0.08** |
| Available | 1,135, 274, 24.1% | 1,135, 192, 16.9% | 175, 46, 26.3% | 1,310, 18.2% | 0.0 → 0.0 (treated as playing) |

The new values are the pooled two-season rates, rounded. The old 0.55 was also a blend: 53% in 2025-26
plus 60% in 2026-27 on n=48.

If you drop G-League and two-way listings, the pooled rates are lower: Questionable 45.4% (n=1,531),
Probable 6.4%, Available 11.9%. `candidates` already drops G-League Questionables from its "if he sits"
queue, so for rotation players the true Questionable rate is probably nearer 0.45 than 0.50. This was
not applied, to keep the same method as before.

Leftover name mismatches are now small. Q/P/A rows that "sat" with a key that never appears in that
season's box scores: 11 in 2025-26 and 30 in 2026-27. They are mostly two-way players and long-term
injured players (Jalen Wilson, Keshon Gilbert), not matcher bugs.

## What changed in code

- `src/nba_ladders/sheet.py`: `P_OUT` and its comment. The sheet header now says "calibrated 2025-27".
- `src/nba_ladders/availability.py`: the docstring line with the Questionable rate. The logic is unchanged.
  `P_AFTER_OUT`, `P_STREAK`, `P_UNLISTED_MISSED` and `OUT_AT` come from game logs, not this table, so
  they were left alone.
- `spots.py` and `board.py`: no copy of these values exists there. `spots._p_sit` goes through
  `candidates.p_sits`, which uses `sheet.P_OUT` unless a row has its own `p_sit` (B2B rest or carry-forward).
  The `0.55` at spots.py:1175 is the default conversion rate (`ca`/`cr`), not P(sits).
- `tests/test_status_calibration.py`: added a regression test for glued-suffix matching, and a test that
  keeps `P_OUT` inside the thresholds below.

## Interactions (no thresholds changed)

| Consumer | Threshold | Questionable 0.55 → 0.50 | Probable 0.12 → 0.08 |
|---|---|---|---|
| `spots.OUT_P` 0.70 (teammate counts as out) | p ≥ 0.70 | still below: not out | not out |
| `spots.SAFE_P` 0.60 (own risk, teammate "in", `unc` band 0.60–0.70) | p < 0.60 | still below: treated as in/safe, as before | same |
| `spots` conditional / IF bets | 0.15 ≤ p < OUT_P | **still inside** | still outside (it was already below 0.15) |
| `board.BOARD_P` 0.25 | p ≥ 0.25 | still on the board | off, as before |
| `availability.OUT_AT` 0.70 | own `p_sit` only | n/a | n/a |

Nothing switches on or off. What does change is size:
- Board "EV now" for a Questionable teammate (P(sits)·p_if_out + …) carries about 9% less weight on the sits branch.
- The `candidates` Questionable scenario (`pq`, candidates.py:558) is a 50/50 mixture instead of 55/45.
- The sheet's `strength`/`p_out` for a Questionable starting centre goes from 55% to 50%.

Margins worth knowing:
- Questionable is now 0.10 under `SAFE_P`. A move to about 0.45 (the non-G-League rate) would still be well inside every band.
- Probable is far from 0.15.
- B2B-rest and carry-forward rows set their own `p_sit`, so this change doesn't touch them.

Stale text left as is (outside the agreed edit scope):
- `docs/status_calibration.md` still shows the pre-fix 2025-26 table (53% / 12% / 24%).
- The comment at candidates.py:557 still says "sits (53%)".
