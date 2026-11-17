# Slate-wide totals: do whole nights go over (or under)?

Question (a friend's idea, 17 Nov 2026): multi every game's over (or under) on a night,
e.g. 9 games at $1.90 each pays about $320. Are there "trend days" where it pays?

Data: pre-tip game totals from The Odds API historical endpoint (22:00Z snapshot on the game
date; 15:00Z on matinee days), 7 books, median line. 2024-25, 2025-26, 2026-27 to 16 Nov:
2,628 games, 352 nights (~4,000 credits). Results from our box scores. Code:
`uv run python -m nba_ladders.slate_totals` (src/nba_ladders/slate_totals.py).

## Results

- Single games: over 50.9% (2024-25 52.7%, 2025-26 49.5%, 2026-27 49.0%). Mean total 0.6 above the line.
- **Same-night games are independent.** Correlation between games' total-minus-line on the same night is
  0.001; same-night pairs agree 50.3% of the time (n = 10,061 pairs). A common "scoring night" factor is not there.
- So P(all n over) ≈ 0.5^n: 5 games 3.1%, 7 games 0.8%, 9 games 0.2% (1 in 512, for a ~$320 payout),
  i.e. EV ≈ (0.5 × 1.9)^n − 1: −23% at 5, −30% at 7, −37% at 9, −43% at 11 legs.
- Nights with 5+ games (277): **2 all-overs, 3 all-unders**, against 2.1 each expected if games were coin flips.
  ROI −74% overs, −56% unders at median prices (−72% / −53% at best prices). Not one all-over or all-under in
  204 nights with 7+ games.
- The share of overs on a night spreads like a binomial (most nights 30–70%), with no fat tails.
- No split beats the base rate beyond noise: day of week (over rate 46–54%), month (Jan 45.5% to Feb 55.6%),
  Christmas (2 nights, 6/10 over, no all-over), Cup knockout nights (4 small nights), Cup group nights
  (Tue/Fri in Nov, approximate: 55.4% over over 21 nights, still 1 all-over), momentum (after a −8 night, 44.6%
  over next night, n = 32; after a +8 night, 50.0%).
- Pace: games between two fast teams (season-to-date pace +1.5) went over 48.6%; two slow, 47.0%. The line has it.

## Verdict

The idea needs the night's games to move together, and they don't. Every slate-wide multi is a
stack of near-coin-flips at $1.90, so the margin compounds: about −35% on an 8–9 game night.
If a single-game edge exists (refs, a market lag in Oct–Nov), bet it as singles or a 2–3 leg multi,
not the whole slate.

## Referees and exact Cup tags (`slate_totals --refs`)

Officials and Cup labels for 2,662 games from BoxScoreSummaryV3 (`sources.game_summary`).
- Ref over rates (61 refs with 80+ games) span 37–61%, sd 5.1 pts against 4.7 from binomial noise alone: mostly noise.
- Out of sample (each crew scored only on games it worked before, shrunk at 40 games, 1,855 games): crew lean vs
  this game's total minus line, corr −0.016; quintile over rates 49–54%, not monotone.
- A crew's free-throw tendency persists (corr 0.10 with this game's FTA; top fifth 47.7 FTA vs bottom 44.0), but
  doesn't beat the line (corr 0.002; 52.3% vs 51.2% over). The market prices the whistle.
- Exact Cup tags: group games 49.3% over (148), knockout 37.5% (8), nights with Cup games 48.7% (21 nights,
  2 all-over, 2 all-under).

## Open

- 2024-25 ran 52.7% over: test whether early-season lines lag (Oct–Nov over rate by season).
