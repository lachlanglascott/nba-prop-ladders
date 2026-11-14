# Team-news watcher — design (to build on the personal Mac)

**Why:** the 14 Nov review found the edge is *fresh* news. A measured role (3+ games without the teammate) is
priced (−16% at Sportsbet 2024-26). A first-game absence for a role player (normal minutes < 24) is −1% overall
and +15% where the model's EV > 10%, and live late-scratch IF bets went 8 hits vs 5.1 expected. The backtest prices
were ~2h before tip, after most news, so betting right after the news should do better. The watcher's job is to
get from "player named out" to "price the replacement, ping the phone" in a few minutes.

## Where it runs
The user's personal Mac, not the work machine (project hard rule: no employer systems). A `launchd` agent (or a
`tmux` loop) runs it on game days from ~10:00 to the last tip (US Eastern).

## Shape
```
sources (pollers) ──> events ──> filter (key player, new status) ──> price replacements ──> push + log
```

### 1. Sources → one event stream
Event = `{player, team, status, reason, source, seen_at, source_time, raw}`.

| Source | How | Latency | Notes |
|---|---|---|---|
| **Official NBA injury report** (day one) | `sources/injury_report.py` already fetches and parses the PDFs (every 15 min on game days, cached, never overwritten) | 15–60 min behind news | Free, ToS-clean. The confirmation source. |
| **Underdog NBA on X** (@UnderdogNBA) | X API (paid read tier; check current pricing) | Seconds to minutes | Not a scraper: scraping breaks X's terms, gets accounts locked, and breaks often. Parse free text ("X (ankle) is out tonight", "will start", "questionable → available") with a small rule set plus an LLM fallback; keep the raw post. |
| Later, optional | team PR accounts, beat writers (same X client) | | Add per-team if Underdog misses things. |

Each poller writes raw responses to `data/raw/news/<source>/` (append-only, like every other source) and emits
events. Dedupe on (player, status, game date): an X post and the official report confirming it are one event with
two sources. The X version alerts first, and the official one is marked "confirmed".

### 2. Filter: is it news?
- Status moves to **Out or Doubtful** (or "won't play" / "ruled out" in text), or a "starting" announcement for a
  backup.
- The player is **key**: 24+ mpg or a regular starter this season (spots' `KEY_SHARE` / `ROT_MPG` logic).
- It's **fresh**: he played in most recent games (otherwise teammates' roles already reflect it).
- First priority: a **starting centre out → backup big's P/R ladder** (the headline alert in AGENTS.md).

### 3. Price the replacement
- Re-run spots for that game with the player forced out (`spots.build(day, extra_out={team: {pid}})`, the IF
  machinery). This gives the replacement's minutes (matching games, or the freed-minutes estimate), rates (usage,
  angle H, angle K), honest p, Kelly stake and take-at price.
- Odds: use the latest cached snapshot. Optionally take a fresh snapshot for that one event (~7 credits) inside the
  existing per-run budget, at most N per day.
- Tier label: `fresh` (role player) is the alert that matters; `fresh_starter` and "measured" are lower priority.

### 4. Push and log
- Push: ntfy.sh (free, phone app) or Pushover/Telegram. One line, the action first:
  `Gafford OUT (CLE) → Lively 12p/10r fair $3.40, bet $3.60+ · A · 0.6u · [X 6:42pm, official pending]`
- Log every alert to `data/processed/news_alerts.parquet`: event, sources and times, bets, price at alert, and
  (filled at grading) the closing price and result. **Alert price vs close is the measure of the speed edge.**
- Never auto-bet. The user places bets and logs them (`log-bet` skill).

## Error handling
- Pollers fail soft (log and retry with backoff); a dead source shows in a heartbeat push once a day.
- Parse uncertainty (X text): alert with "unconfirmed" and the raw text; never price a guessed player name. Match
  names with `player_key`, and ask if there's no unique match.
- Rate limits: stats.nba.com throttle unchanged; X API per its tier; odds credit budget as now.

## Testing
- Offline fixtures: saved official PDFs (already cached) and saved X posts → parsed events.
- Replay: run the filter and pricing over a past day's cached injury reports in time order, and check the alerts
  match what a human would want (e.g. 13 Nov late scratches Klay Thompson / Pelle Larsson).

## Build order
1. Official-report poller + filter + spots pricing + ntfy push + alert log (works anywhere, free).
2. X/Underdog source on the personal Mac.
3. Grade alerts: alert price vs close, hit rate by tier. Feeds the "timing" test from the review.
