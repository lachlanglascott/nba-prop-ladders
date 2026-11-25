# nba-prop-ladders

Personal project. Find +EV NBA player-prop and same-game-multi (SGM) bets by modelling
the **joint** distribution of correlated stats (PTS/REB/AST) for role/backup players,
where minutes are a *scenario mixture* (starter out, foul trouble, blowout, hot hand),
not a normal distribution.

## Hard rules
- **No employer data, systems, or knowledge.** Public sources only (nba_api, Basketball-Reference,
  official NBA injury reports, public odds APIs). Never reference internal pricing logic.
- `data/raw/` is append-only cache of source pulls — never edit or delete files there.
  Derived data goes in `data/processed/`. Both are git-ignored.
- Respect source rate limits (stats.nba.com: >=0.6s between calls, cache every response).
- Don't scrape bookmaker sites without the user's explicit go-ahead (ToS / account risk).

## Priorities
- **Headline alert: starting centre Out/Doubtful → his backup big's P/R (and P/R/A) ladder.**
  This is the user's core skill; it always goes first in sheets and notifications.
- Then everyone else: any player, any teammate-out combination, 2- and 3-leg combos.

## Modelling principles
1. Model **minutes first** as a mixture over named scenarios; then per-minute rates; then
   simulate the joint outcome. Report P(A and B) next to P(A)·P(B) — the gap is the edge.
2. Every prediction must be reproducible "as-at" a timestamp (only info available before
   tip-off — injury report time matters).
3. Evaluate with calibration + closing-line value, not just hit rate.

## Layout
- `src/nba_ladders/` — package code (`config.py` holds paths)
- `tests/` — pytest; keep tests offline (no network) by using fixtures
- `bets/bet_log.csv` — every real or paper bet, incl. losers. Use the `log-bet` skill.
- `docs/` — notes, decisions, examples

## Commands
- Pull data: `uv run python -m nba_ladders.pull --seasons 2019-20 2020-21 2021-22 2022-23 2023-24 2024-25 2025-26 2026-27 --refresh 2026-27`
- Backup-bigs screen: `uv run python -m nba_ladders.reports` (writes `docs/screens/`)
- Angles (hypotheses being tested): `docs/angles.md`
- Rebuild scenarios: `uv run python -m nba_ladders.scenarios`; backtest: `uv run python -m nba_ladders.backtest`
- Game-day sheet: `uv run python -m nba_ladders.sheet [--date YYYY-MM-DD]` (official injury report → alerts)
- Per-minute report: `uv run python -m nba_ladders.ppm "Player Name"` (teammate unlocks; see `docs/context_model.md`)
- Status calibration: `uv run python -m nba_ladders.status_calibration --season-id 22025`
- Tracking (potential assists, rebound chances): `uv run python -m nba_ladders.sources.tracking --seasons 2024-25 2025-26`; luck test `uv run python -m nba_ladders.luck ["Player"]`
- Combo explorer: `uv run python -m nba_ladders.combos "Player" --opponent XXX [--as-of YYYY-MM-DD]` (best P/R/A combos by correlation lift)
- Potentials scan: `uv run python -m nba_ladders.luck --scan [YYYY-MM-DD]`
- Opposition by position (G/W/B pts/reb/ast allowed, shrunk to team then league): `opp_position.tonight` (all stats, weights `opp_position.OPP_W`), also behind `matchup.group_factors` / `player_multipliers` / `weakness_line` for candidates/price; spots adds the angle H overlay
- Opposition-spot test (angle H; predictive + priced, by team / G-W-B / archetype): `uv run python -m nba_ladders.opp_position [--player X]`; `opp_position.table(as_of)` for tonight (docs/opp_position.md)
- Shot profile (angle K; C&S / corner threes and zones allowed vs his mix): weekly snapshots `uv run python -m nba_ladders.sources.shot_profile --seasons 2026-27` (run with each slate; spots fetches the latest Monday on demand), test `uv run python -m nba_ladders.shot_profile`, tonight `--team SAC` / `--player X --opponent SAC` (docs/shot_profile.md)
- Spreads (blowout minutes, ~1 credit): `uv run python -m nba_ladders.sources.odds_api spreads` (take with each snapshot)
- Odds (The Odds API, key in `.env` as ODDS_API_KEY): `uv run python -m nba_ladders.sources.odds_api coverage|snapshot|historical` (hard credit budget per run; never print the key)
- Market vs model: `uv run python -m nba_ladders.market [--player X] [--all]` (needs a snapshot; flags are leads, not bets, until backtested)
- **Spots (the slate, situation-first)**: `uv run python -m nba_ladders.spots --date YYYY-MM-DD` → `docs/slates/<date>-spots.{md,html}`; grade after the games with `--grade`. A spot needs a reason (lineup role change incl. last season's matching games, conversion bounce on normal volume); projection from matching games; honest fair = calibrated market moved toward the model by a flat confidence 0.15 (14 Nov review: live log loss best at 0.1-0.2); grade A = **fresh absence for a role player** (first game without a key teammate, or late news, normal minutes < 24, EV 10%+: the backtested edge), measured roles (3+ games without him) card only at EV 8%+; touches (usage bump) is in every projection but no longer a spot on its own; stakes quarter-Kelly on the honest p (1u = 1% bankroll, 0.1-1u, `spots.stake`); friend's tips top 5. Take a closing odds snapshot ~30 min before the first tip so `--grade` can report CLV (`spots.closing_prices`); SGMs priced off AU-median legs (0.9×). Take a fresh odds snapshot + spreads first. If fewer than 3 tips make the card it also writes `<date>-next-best.html` (best of the rest, one per player: unused spots/leans and IF bets). Price plays (no-angle projection vs price) are off: they lose at every confidence in the 2024-26 backtest (`spots.PRICE_N`).
- **Lachy slate** (the user's own style as rules: role players who rebound + a role trigger, 2-3 leg SGMs $4-15; profile matches 19 of 20 past bets): `uv run python -m nba_ladders.lachy --date YYYY-MM-DD` → `docs/slates/<date>-lachy.{md,html}`. Run with each slate; prices are estimates, the edge is a quote at or above 'take at' before the book moves.
- Game-day write-up / candidates (older model-vs-market slate): `uv run python -m nba_ladders.candidates [--date YYYY-MM-DD]` → `docs/slates/<date>.md` + `.html` (model vs market, $3-$10 bets table, game cards; no backtest adjustments; take an odds snapshot first)
- Calibrated blend (book + model, fit on the market backtest): `uv run python -m nba_ladders.blend fit`
- Grade a slate after the games (pull first): `uv run python -m nba_ladders.grade --date YYYY-MM-DD`
- Usage redistribution (teammates out → per-minute pts/ast bump; league prior + player-specific pairs across seasons): `uv run python -m nba_ladders.usage [--player X --out "A,B" --date D]`; in spots rate priors (docs/usage.md)
- Friend's tips (their trend-first model, filtered to assist trends with minutes flat; on the slate): `uv run python -m nba_ladders.friend_tips --date D` (src/nba_ladders/friend_tips.py, friend_model/)
- Availability (carry-forward of missed games, uncertain teammates weighted by P(sits)): `src/nba_ladders/availability.py`
- B2B rest (who sits second nights; tonight's risks): `uv run python -m nba_ladders.rest [--date YYYY-MM-DD]` (candidates adds unlisted resters as Out/Questionable)
- Price a ladder: `uv run python -m nba_ladders.price "Player Name" [--starter-out] [--opponent MEM] [--combos 10p/10r,12r]` (see `docs/simulator.md`)
- Install: `uv sync`
- Test: `uv run pytest -q`
- Lint: `uv run ruff check .`

## Conventions
- Python 3.11, type hints, small pure functions; network I/O isolated in `src/nba_ladders/sources/`.
- Prefer polars/duckdb for tabular work, parquet for storage.
- Python pinned to 3.11 (`.python-version`). HTTPS uses `truststore` (OS cert store) so requests work behind TLS-inspecting proxies — don't disable cert verification.
