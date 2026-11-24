# Optimisation notes (live lessons → changes)

Running log of what the live slates taught us and what changed. Newest first. Live record
from 4 Nov 2026 (card + triggered "if they sit" bets, 1u flat).

## 24 Nov (later): honest live record
- Every slate run now saved append-only (data/processed/spots/runs/<day>/<UTC>.parquet, `saved_at` column).
- Grading (`pregame_rows`, `grade_day`): only rows shown before that game's tip; each bet once at its first showing;
  IF bets at the first price after the bet was shown (else not in the P&L); SGMs not in the P&L (estimated prices);
  CLV only from a snapshot after the bet and <= 60 min before tip.
- Honest live record to 23 Nov: 16/51 at real prices (expected 15.5), +9.2u; 21 more graded but unpriced.
  (Old hand tally said 27/78, +33.5u.)
- P(sits) recalibrated with the suffix fix (Questionable 0.50, Probable 0.08). Remaining audit items: docs/future_improvements.md.

## 24 Nov: five audits (docs/audits/) and one change switched on
- Edge Auditor: in the 664k-rung backtest bigger model-vs-market edges did NOT do better (every bucket hits at the market rate; model coef 0.04). Live: card + triggered IF 70 bets +30% (CI +2 to +68%); everything off the card -19%; price plays 0/12.
- Confidence Checker: raw model ~40% overconfident on selected bets; de-vigged market and the honest p (c=0.15) well calibrated; no correction beats honest p out of sample.
- Backtest Investigator: live +32.5u is overstated: +13.0u from IF bets graded at pre-news prices, +6.7u from SGMs at estimated builder prices; card singles at real prices 48 bets +12.8u (16 hits vs 14.8 expected). Backtests use realised absences (~3 pts of hindsight on starter-out). Re-runs overwrite the daily card; CLV mostly unmeasured; traded players flagged absent (28% of 2025-26 flags); P(sits) table still has the suffix bug.
- Feature Eliminator: honest blend beats market by only 3e-4 nats/rung. Keep conversion, angle H, usage, blowout, spread, freed minutes; lineup-matched RATES hurt every stat in every season (removable); opponent bigs out = noise. Two engine bugs: unshrunk rates when no baseline (Battle 0.0 pts), NaN when the matching sample is only 0-minute games (would crash a slate).
- Model Improvement Tester: this-season matching games weighted more in the minutes blend: holdout minutes MAE -4%, rung log loss -1%; 2026-27 rebounds slightly worse. **Switched on at 3x (THIS_SEASON_MIN_MULT = 3.0), user approved 24 Nov; re-check on 2026-27 in December.** Role-ratio scaling (LAST_ROLE_EXP) null, stays off.
- Next (proposed, not done): split the live record by price honesty and save every run; re-score fresh/starter-out on 5 PM reports; fix the two engine bugs; drop lineup-matched rates; re-run status calibration with the suffix fix; fix traded-player absences.

## 23 Nov (after 21-22 Nov): 21 Nov 2/4 +3.6u (Risacher 6+ reb W, Fears IF W; Jerome, Wells L); 22 Nov 1/2 +2.4u (Hart 6+ ast W, Richard L); user Portis 2/5 (10/6, 10/8 W) at about double the closing prices; live 27/78, +33.5u, honest expected 22.6
- Bridges: last season's Anunoby-out games (17.5 pts) overstated him twice (12, 8); this season's role is smaller. Open: discount older-season matching games when the role has shrunk.
- Same-game pair (Jerome + Wells) missed together, as flagged; minutes misses (Richard 17 vs 25, Jerome 27 vs 32).
- 22 Nov late closing snapshot failed (Odds API timeouts); scheduled retry was blocked by permissions.

## 21 Nov (after 19-20 Nov): 19 Nov card 0/1 (Santos 12+ pts $3.80, closed $2.90); user's large bets on Santos/Hendricks lost (28-pt blowout); 20 Nov day off, replay 0 spots; live 24/72, +27.5u, honest expected 20.9
- Staking, not the read: two correlated legs sized large cost ~1/3 of bankroll; my reads now quote honest EV + units (memory: staking-and-confidence).
- CLV 8/8 measurable card bets 17-19 Nov; results 4 W 4 L.
- Bug: 0-minute OT games gave NaN tracking (0/0 regulation rescale) -> crashed conditional builds (Kolek). Fixed with test.
- Open: blowout minutes for role players at wide-ish spreads.

## 19 Nov (after 18 Nov): card 1/3, -0.1u (Okoro 12+ pts W; Sensabaugh 3+ 3PM 14 min, Poeltl 10+ reb 9 reb L); 3/3 beat the real close (Poeltl $4.30 -> $3.10); early Dort 3+ 3PM W; live 24/71, +28.5u, honest expected 20.6
- First real closing snapshots: CLV positive on every card bet for two days (6/6 plus Dort).
- Confirmed role reads held 5/6 (Hezonja 28, Huerter 36, Jenkins 36, Bailey 27, LaRavia 30; Sensabaugh 14 lost his to Bailey).
- Engine short on Poeltl minutes again (23 vs 29): matching-game minutes should outweigh his last games with the absentee playing. Open.
- Bug: the late closing snapshot bought in-play prices for 8 started games (/events lists live games); snapshot now skips them.

## 18 Nov (after 17 Nov): final card one lean (McDaniels 20+ pts W, 0.2u); across runs 2/3 (Sion James 6+ reb W, McDaniels W, Grimes L), all three beat the close; user 0/1 (Poeltl 10p/7r, Barnes played); live 23/68, +28.7u
- Role read bet before the news: Poeltl +10 min in every Barnes-out game, but Barnes (Q) played 34 min. Role reads on a Questionable absence = IF bets.
- My asked-about reads 4/6: Diabaté 12+ reb (Kessler out, 16 reb), Bamba 15+ pts Picklebet $4.10 and 1+ 3PM (starter as Hayes out; 15 Nov the matching game), Holiday 6+ ast SB $4.25 W; Wagler 2+ 3PM, Bamba 2+ 3PM L.
- Opposing big out -> rebounds (Diabaté 16; Clingan 12 and RWIII 8 with Avdija out): only a multiplier in the engine; test as an angle.
- Built: board role reads (per-game minutes, steady flag, confounds who play tonight, drops gainers out tonight); slate_totals (+ refs, Cup) and game_totals (not wired); export_props; injury-report suffix fix.
- Done 18 Nov: board marks role reads on a Questionable absence "IF only"; opponent-big-out FRESH tested as a spot: reb overs -12.7%
  (3,908 rungs, 308 games) vs -7.9% not fresh: books price it, stays a multiplier; closing snapshots scheduled (cron) before both tip waves.

## 17 Nov (after 16 Nov): card 1/2 +2.6u (Edey 10+ reb $4.60 W, Meleek Thomas 18+ pts L); IF 0/1 (VanVleet); live 23/68, +28.7u, honest expected 19.5
- The 6pm re-run made the card: the early run had 0 spots, the fresh absences came with the 5pm report. Edey minutes exact (21), Thomas 30 vs 23.
- Angle H passes 3/3 right (RW3, Clingan, Robinson). User asks Melton 4+ ast (sharp move already priced, 1 ast), Goodwin 3s (1/3), Edgecombe PRA (27, at books' line) all passed correctly or at the line.
- **Bug (all season):** injury-report names with a glued suffix ("MurphyIII,Trey") never matched `player_key`, so 21 players' report status
  was ignored (only the missed-last-game carry-forward caught Outs). Fixed with a test. Murphy (Out) showed as 30% on the board.
- Questionables 1/4 sat at "55%"; IF bets 2 of 2 short on minutes in losses (Murray, VanVleet). No closing snapshot again.
- Open: Cenac first-name mismatch; calibrate Questionable on 2026-27; closing snapshot as a scheduled step.

## 16 Nov (after 15 Nov): card 0/9 across both runs; user 2/2 (Risacher 10p/5r $9.50, Okongwu 15p/10r $6.50); live 22/65, +27.1u, honest expected 18.7
- User beat the card with a pre-news absence (Kyrie, Aldama out on a B2B) and a backup big with the starter out
  (Landale). They passed our tips after checking. Our card's EV was mostly one book's price vs the median (conf 0.15).
- Kyrie's B2B rest rate was 33% but `rest.tonight` listed only 50%+. Calibration 2025-27: 25-35% honest
  (0.29 -> 0.27, n=164), 35-50% over-predicts (0.41 -> 0.26). Now listed from 25%, calibrated below SIT_OUT.
- New method (docs/plans/2026-11-16-thesis-first-slate-design.md): **Who might miss** board first (board.py: P(sits),
  who gains, EV now blending sits/plays; backup bigs first; "bet now" needs a 10%+ lift, not price-led, no angle H gate),
  then thesis tips (one primary reason enough), then engine leans.
- Bug: a pull mid-game stored OKC@SAC's half-time box. Games with WL empty are now skipped.
- Mara 10+ reb passed on angle H, 13 reb. One game vs a two-season −12 to −14%: rule stays.
- Open: model p > market p gate for tips; combo default for minutes theses; per-category record; re-run all games after 5 PM.

## 15 Nov (after 14 Nov): card 1/1 +1.05u (Klay 20+ pts, 0.25u Kelly); IF void x2; next best 0/4; live 22/62, +30.1u, honest expected 17.7
- User reads: Dosunmu potentials (stale tracking, 0 ast) and Naji on CLE right; Gafford's CLE spot right on paper, 17 min.
- Bug: rebound chances are counted differently by season (per 36 11.1 / 9.4 / 12.2), so rebound projections ran ~18% high
  this season. Conversion is now season-normalised (out of sample 0.82 -> 1.01).
- Same day: method review (flat 0.15, fresh tier, quarter-Kelly), angle K, OT and blowout minutes, tracking backfill and
  warning, opponent's bigs out (x1.02 / x1.09), rare-this-season rule. Opponent last-5 trend tested null.
- Open: no-angle next-best fallback 0/4 on night one (as the backtest predicts); keep at 0.25u and labelled, or make it watch-only.

## 14 Nov (after 13 Nov): card 3/5 +7.7u (exp 1.7); live 20/59, +23.5u, honest expected 17.1
- User: Proctor 8p/3r/3a Betr $7.50 W (22/4/3, 27 min). I'd cautioned on his 1/8 record at 18-23 min, but the bet was the
  extra minutes, and the model's 32% was closer than my read.
- Passes right: Coward 20p/4a, Sheppard threes, Cardwell (13 min), Portis (15 min vs 24 projected).
- Misses: Stirtz 12 min (OKC 10-deep in a 1-pt game); Clingan 13 pts (16+). Davion Mitchell (C, estimated role) 17 ast.
- Friend's tips night 1: assist trend Giddey 11+ W (1/1); threes ideas 1/12 (market exp 2.2); rebound ideas 3/7 (mkt 1.7).
- Open: treat rebounding forwards (~11+ reb/36) as bigs everywhere (Portis), with opposition and usage backtests re-run.

## 13 Nov: open items closed
- **Touches spot** (`touches`): flat minutes but a player-specific usage bump of +2% with 3+ own games, or +4% prior-only.
  Sub-margin alone at Sportsbet (−5 to −7%; −4% with angle H), so it's graded C, or B with an angle H boost.
- **Rebound share** in usage.py: only a big rebounder's absence (rebounds above 5 a game) frees boards, +2-6% per minute.
  Rebound deviance now improves (−24 / −27 / −6 by season).
- **Price plays off**: 0/12 live, and the rule loses at every confidence on 2024-26 no-angle rungs (c 0.25: −13%,
  CI −19 to −7%). The model's weight given the book there is 0.04 ± 0.03. Next-best no longer uses no-angle players.
- **Friend's tips** section (`friend_tips.py`): their trend-first model filtered to what backtests. Assist trends
  +0.9% (base −14%), minutes flat +8%; rebound trends −21% (dropped); threes untested. Graded as FT (bet) / FW (watch).

## 12 Nov: card 2/4 +3.6u, price plays 0/2 (now 0/12, exp 3.3); live 17/54, +15.8u, honest expected 15.4
- **Angle H** (opposition by position, docs/opp_position.md): in the projection for every stat and group (weights
  `opp_position.OPP_W`), plus an overlay. Bigs' P/R are passed below 1.02 (−12 to −14% at Sportsbet, starting bigs too),
  and G/W assists and wing points are graded down below 0.97. First live pass: Poeltl 16+ pts → 9 pts (user called it).
- **Usage redistribution** (docs/usage.md): player-specific pts/ast per-minute bump when teammates sit, shrunk to a
  league prior; held-out 2025-26 deviance pts −537 (prior −433). It scales the rate prior in spots.
- User 2/2: Edgecombe 7r/5a $8.50 (LeBron out; model leaned but no spot: touches up, minutes flat), Diabaté 12+ reb.
- Open: a "touches" spot for flat minutes with usage/potentials up; a rebound-share prior; price-play confidence.

## 11 Nov
- **Backup big's games without the starting big** (Kalkbrenner 12 Nov: his only Miller/Schröder-out game had
  Diabaté out too, 35 min / 15 reb, and Diabaté plays tonight; user caught it). Relative lineup weights can't
  discount a game when it's the only one → a big's matching game is dropped if a bigger-minute big was out then
  and plays tonight. Listed forwards with 11+ reb/36 count as bigs (Diabaté F 11.4).
- **Price plays 0/10** over 10-11 Nov (honest expected 2.9, market 2.5, raw model 4.2): one per game and one
  per stat now. Seven of the ten were rebound overs. Review the pool's confidence at ~30.
- User 3 bets 2/3: LaRavia 6a/8r (matchup), Black 7r/7a $10 (Suggs out: usage went to Black, not Carter),
  Sharpe lost to a +34 blowout.

## 11 Nov (after 10 Nov): card 2/3 +3.7u, IF 0/2, price plays 0/5 (exp 1.3); live 14/44, +12.8u, honest expected 12.4
- Stirtz 9+ / McCain 18+ (OKC without 4 starters) W; Bridges 4+ ast L in a 32-pt NYK win (17 min); da Silva void.
- **Hand overrides lost to the engine:** Cain 20 min (engine 19, my scaling 28); Collier 24 min (my read from last season 32).
  Rule: no hand-scaled minutes. The joint-absence fallback (Suggs + da Silva → 3 last-season games) gets a backtest before
  any change.
- Peterson 25 pts: market median 21-22 vs model 15.9 on a rookie's usage jump. Market right; passing was right.
- Drummond 10+ reb at Betr $5.90 (others $3.30-4.00) W with 14 reb in 16 min: the outlier price was live.
- Price plays 0/5 night one (all big rebound overs). Judge at ~30 bets; consider one per game / per stat.

## 10 Nov evening: price plays section; side-aware blowout minutes; singles lead
- **Price plays (top 5)** on the slate: no-angle projection-vs-price bets, one per player, honest EV ≥ +4%, Kelly-ranked,
  0.25u, graded as `PP`. 12-15 mpg players (backup bigs) now enter this pool only (spots still need 15+).
- **Blowout minutes by side** (`blowout.CURVE_SIDE`, 69k player-games 2023-26): starters lose 2-6 min at 15+ either side;
  the *winners'* 12-18 mpg bench does not gain (+1.0 close → +0.0-0.4 at 10-25); the losers' bench (+1.2-2.8) and the
  deep bench (<12, both sides at 25+) do. The simulator draws a signed margin ~ N(−spread, 12.5).
- **Card bet leads with the best firm single** on the spot's stats; combos stay listed (user call, 10 Nov). Replay 4-9 Nov:
  same 9/28 hits, honest exp 7.9 → 8.4, P&L +7.9 → +5.9u (McDaniels' SGM win became a 20+ pts loss).
- TODO: last season's matching games only count on the same team. Jaquez without Herro at MIA 2025-26 (47 games: 30.0 min
  vs 25.5, 20+ pts 36% vs 18%) is invisible now that both are at MIL → match on the teammate, not the team.

## 10 Nov (after 9 Nov): card 0/5 (expected 1.4), IF 2/6 +2.4u; live 12/39, +11.1u, honest expected 10.8
- **Own status costs minutes:** Allen (Q knee) 19 min vs 31 projected. 2025-26, 20+ mpg players who played: Questionable
  −2.15 min vs previous 10 (all games −0.33), Probable/Available −1.1; 14% lost 8+ min (vs 9%) → `OWN_STATUS_MIN`
  (Q 1.8, P/Available 0.8; rest listings excluded). Previously only confidence was cut.
- **Strong-leg single vs combo, live:** combos 0/6 (exp 1.1, −6.0u), same-stat singles 1/6 (exp 2.0, −2.9u). Amen 9r/4a L
  with 9 reb. Proposed: bounce spots lead with the single on the bounce stat (awaiting the user's call).
- **50/50 star teammate:** Davis (55%) played, 44 pts; George had the minutes (35) but 2 ast. Watch: a role spot next to a
  coin-flip star is really a conditional.
- **Estimated role** (Thybulle, no game without Grimes) 23 vs 31 min: third miss; C grade size was right.
- **Pull bug:** raw snapshots were keyed by local date, so the AU-morning pull (US games live) was reused all day →
  refresh now refetches unless the snapshot is < 1 hour old (later same-day files get a time suffix; raw stays append-only).

## 10 Nov: per-minute volume in a new role (Dosunmu TODO) — answer: flatter, not more recent
- Tested offline (`uv run python -m nba_ladders.rate_eval`): 21k games 2024-26 where a key teammate (24+ mpg) was out,
  predicting rebound chances / potential assists / points (count given actual minutes) from his earlier games without
  that teammate, shrunk to his normal-lineup rate.
- **Shorter recency was worse** (half-life 1.5: +1-6% error). Best at every sample size (1-2, 3-6, 7+ matching games):
  **half-life 10 with no lineup discount** (−1 to −3% error on all three stats vs half-life 3 × lineup weights).
  De-inflating games by a measured per-absence lift was worse than either (lifts are noisy).
- Change: rates in matching games use `RATE_HALF = 10` and no lineup weights; **minutes keep half-life 3 and the
  position-overlap lineup weights** (not re-tested here).
- Replay 4-8 Nov: identical card (23 tips, 8 hits), honest p moved ≤0.5pp. Dosunmu's rebound-chance projection goes
  10.7 → 11.0: his 4/5-chance games are treated as noise until they persist. Keep watching; if he's under 7 chances for
  another 3-4 games, the role really has changed and the matching sample will show it.

## 9 Nov night: lineup weights for tank-season samples
- Extra absences now discount a matching game **by position overlap** (same position ×0.5, guard-wing ×0.65, wing-big ×0.75,
  guard-big ×0.9) with a **0.25 floor**, replacing the flat 0.5 per absence (Achiuwa's 15 games had been weighted 0.03-0.13).
- Last season's matching games use a **recency half-life of 8 games** (was 3, which made 15 games count like ~2).
- Achiuwa without Sabonis: 26.8 → 27.4 min. Most of his 31-min games also had Keegan Murray (a big) and Cardwell out, so the
  discount is partly justified; he played 36 on the night. Not tuned further on one game.
- Card replay 4-8 Nov (hindsight, final reports): 8/23, +7.0u, honest expected 7.0. Traore 16+ pts (W) now beats his rare 4+ reb.

## 9 Nov evening: your style → engine tweaks
- **Your style** (bets you raised): late lineup news; singles on the player's strength in a new role or trend (Acuff, Burries,
  Sharpe 3/3); uneven R/A combos (Black 2/4, +6.8u); P/R combos for bigs (Oso x2, Okongwu, Achiuwa 0/4, the points leg failed every time).
- **Lineup-news switch:** `spots --start NAME --bench NAME --out NAME` → start/bench ±3.5 min (same both ways), out = absent.
  A news-only role grades C. Conditionals inherit the news.
- **Trend category** (minutes AND chances up over the last 3) labelled in next best, weight 1.2. Replay 4-8 Nov: 0 picks cleared
  +4% (Burries was a trend but honest EV ~0%), so it rarely fires. Next-best picks are now saved and graded.
- **Weak-leg rule REJECTED:** a 35-50% leg hit-rate rule dropped Black's and Poeltl's winners (old-role history), and tonight's
  leg chances didn't separate wins from losses on 11 combos. Kept a 20% floor per leg instead, plus the strong-leg single
  shown next to every combo.
- **Picklebet in the odds feed** (`picklebet_au`, fanatics dropped to keep 10 books). Its ladders aren't confirmed yet
  (props weren't posted at check time); Picklebet SGM builder uncalibrated.
- *(fixed 9 Nov, see below)* Achiuwa without Sabonis had 15 last-season games (~31 min), but the full-lineup weighting cut them to almost
  nothing (late-season SAC had many absences) → projection 26.8 min; he played 36. Look at how lineup weights treat
  tank-season samples.

## 9 Nov (after 8 Nov): record 10/28, +13.7u, honest expected 7.9; card 2/4
- **Strength bets won, combos lost on the weaker leg:** Achiuwa 8+ reb (14) W but 10p/7r L (7 pts); Ausar 11 reb but 3 ast (7r/5a L);
  Keyonte 6r/6a one rebound short. Burries 8+ reb, Sharpe 5+ ast, Acuff 9+ ast all W. TODO: combo weak leg needs own hit rate ≥ 35%.
- **Dosunmu without Edwards is a scorer:** 1/2/4 reb (21/26/26 pts) in his last 3. TODO: weight recent rebound chances more when the role is new.
- **Bench news over-reaction:** pulled Ziaire 13+ pts; he scored 17 in 21 min. Rule: start/bench = ±3-4 min both ways; don't pull a tip
  unless the price passes its take-at.
- Paul Reed: 10 reb in 20 min straight after the "deferral, not luck" read. One game; keep watching.

## 8 Nov late: P/R ladder for bigs
- **Rare lines can't be card tips** (own hit rate < 15%): Sharpe 8+ ast (2/9, 0/62) reached the card because ranking only
  penalised rare lines among a player's own bets. They're now leans (filler, 0.25u).
- **Real games, bigs (6+ reb, 167 player-seasons): P and R link far more than R/A**: 12p/10r 1.14x steady / 1.36x volatile minutes,
  18p/10r 1.20x / 1.55x. The simulator has ~1.13-1.21x for Clingan (minutes sd 7.5) → real-game table used for volatile bigs.
- **But builders charge for it:** Ighodaro 10p/7r $7 = 0.75-0.80x the book's legs; 8p/7r/3a $9 = 0.82-0.86x. So P/R is about
  fairly priced on correlation, and the value has to come from the spot (minutes/role the market hasn't caught). Builder factors:
  P/R 0.78x, 3-leg 0.84x, uneven R/A 1.10x, even R/A 0.95x, long legs 0.80x. Okongwu 18p/10r $5 excluded (0.35x legs; the lines
  probably moved after Jalen Johnson was ruled out).
- P/R ladder on every big (projected 6+ reb) in a spot: 8/7 … 18/10, 12/12. Replay 4-7 Nov: +EV combos 2/13 (expected 2.2, +6.1u
  on the two Poeltl hits). On expectation; track live.

## 8 Nov evening: your method review (high-variance players, ladders, R/A)
- **Ladder tails as single bets are NOT mispriced in our favour** (two seasons, upper rungs $3-15): −13% to −21%
  blind across stat-dispersion terciles. High-dispersion far tails (2sd+) −19% vs low −29%: right direction, still negative.
- **R/A combos for guards/wings who do both (real games, 147 player-seasons): R and A land together more than independent**:
  6r/6a 1.13x steady / 1.19x volatile minutes; 7r/7a 1.18x / 1.31x. The simulator's lift (1.05-1.20) is close
  for steady players and under for volatile ones → the SGM link is now max(sim, real-game table) for combo players.
- **Builder pricing (Black slips, bets/sgm_quotes.csv):** priced off the book's own legs. Uneven R/A combos (7r/5a, 5r/7a)
  1.08-1.28x the legs (no correlation charged); 6r/6a 0.95x; 8r/8a 0.78x. Our estimates now match the slips
  (7r/5a est $7.62 vs $7.50, 6r/6a $5.22 vs $5.25). Old estimate (0.9x median) under-priced the uneven ones.
- **The SGM finder never offered uneven combos** (each leg had to be 50%+ alone) → new R/A ladder on every combo
  guard/wing spot (5/5 … 7/7) with fair, bet-at and builder estimate; card tips show the best +EV combos.
- **Rare lines rank at half weight** (own hit rate < 15%), to lean into what he's good at.
- Replay 4-7 Nov (hindsight): R/A ladder +EV combos 4/23 (expected 3.3, +1.4u at builder estimates); uneven-only 1/10.
  Too few to call. Keep logging builder quotes and grade the R/A ladder live.

## 8 Nov (after 7 Nov): record 8/24, +11.0u, honest expected 6.4; card 3/13 vs 3.6
- **Record bug:** save() flagged every spot's top bet as a card bet (7 Nov: 12 vs 5 shown). Fixed; 7 Nov saved file
  corrected. Earlier nights were unaffected (5 or fewer spots).
- **Blowouts:** 6 of the 10 card losses involved one (Camara 21 min, POR +5.5 lost by 22). TODO: test fatter blowout
  tails for role players.
- **Rare-line role bets:** Traore 4+ reb (1/8 this season) passed only through the minutes waiver; he scored 19.
  TODO: under 15% own hit rate, prefer the near-fair alternative in a stat he produces.
- Every tip now lists his other stats (best rung each, fair or better) with a Kelly stake.

- **Projections anchored to a stale lineup (Kenrich Williams).** He's played 24/17/21/31/29/19 min since Holmgren,
  J. Williams and Wallace went out, but his "normal lineup" games were October's 7/6/7. With Jaylin Williams newly out,
  only 2 games matched and the shrink pulled him to 11.5 min. Fix: teammates out 3+ straight games are the
  *established* lineup. The projection shrinks towards his games in that setup (3 pseudo-games), plus 1 pseudo-game
  of the old lineup. Kenrich is now 22.6 min / 4.9 reb (market agrees, so no bet).
  Replay of the live nights with the fix: card 4/13 (+0.9u, honest expected 3.9) vs actual 1/8 (−4.5u). It's in
  hindsight (final reports), so it's a direction check, not proof.
- **Games already tipped are excluded** (commence before the odds snapshot: DEN@IND was on the re-run card).

## 7 Nov (after 6 Nov results): record 6/19, +8.8u, honest expected 5.0
- **No 3+ rebound or assist singles (8 Nov, your call):** reb/ast singles start at 4+ (Wendell Carter 3+ ast was on the card). SGM legs can still use 3s.
- **Star filter back on (8 Nov):** you preferred second-tier players only once Harden and Mobley reached the card. Stars can still be priced on request.
- *(7 Nov, reverted)* **Star filter removed** (20+ ppg last season were skipped; Sengun on a tear wasn't even looked at).
  Tested on 6 and 7 Nov: the 6 Nov card was unchanged; 7 Nov gains Franz Wagner 8+ reb (A, Suggs out). Guard:
  a star with no lineup angle gets half weight in the next-best ranking, so Wembanyama and Sengun don't push out
  second-tier plays (Clingan, Dybantsa).
- **Bet choice ranked by raw EV favoured long prices.** Kyshawn George (if Davis sits): 8+ reb $7.75
  (+24%, 16% chance) was shown over 20+ pts $3.70 (+14%, 31%); he scored 33. Klay 19+ over 17+
  (5 Nov) was the same thing. Kelly growth rates the George pair about equal, so **show both**:
  - ranking is Kelly growth everywhere (card, IF list, next best)
  - IF list: best bet **per stat**, up to 2 per player
  - every tip has an "Also:" line with his best bet in another stat
- **Same-game stacking.** 4 CHA tips (one angle) in a +9.5 game, which they lost by 39 → max 2 card tips per
  game and max 1 from an 8.5+ underdog.
- **Estimated roles are overconfident.** No game yet without the missing teammate: live 2/11 vs model 4.5
  (honest 2.9); measured spots 4/8 vs honest 2.1 → estimated roles confidence ≤ 0.15, grade ≤ C.
- **"Never got it" guard.** 0 hits in 6+ games this season now blocks a line even if last season
  had them (Clingan 4+ ast 0/8).
- Next-best doc counts only firm tips (not leans or IF bets) towards the 3.
- Record counts a bet once even with two triggers (Poeltl: Barnes or Quickley).

## 6 Nov
- **Odds snapshot cap hid 4 of 9 games** (40 credits ÷ 7 per game) → default 100; check events-with-props
  count against the schedule every run.
- **Absences under 20 mpg were invisible** (Missi 19.5, Stewart 18.3) → 16 mpg.
- **Long absences dropped**: "new" absence required ≥50% games played (Edwards 4/9) → 30%.
- **Spots without props were silently dropped** → "waiting for prices" section with bet-at rungs.
- Pull with one season wiped the others → pull keeps unpulled seasons.

## 5 Nov
- **Will Richard**: matching games ignored other absences (Horford, Williams also out 2 Nov) → full
  lineup weighting (12+ mpg teammates; each extra absence halves the game's weight).
- **"Starting" overreaction**: priced from 24+ minute games (circular). He started, played 16, 0 reb.
  Rule: starting news for a bench player ≈ +3–4 min, wide range; never quote huge EVs on late news.
  TODO: pull starter flags from box scores so "games he started" can be measured.
- Blowouts cut fringe players' minutes (GSW +20).

## 4 Nov and before
- Guard rebounds vs extreme opponents underweighted (Dosunmu vs HOU) → OPP_W_REB_G 1.3, de-opponented samples.
- Volume-only role spots need ≥5 matching games; plausibility guard (Clingan/Gobert 4+ ast).
- Bounce baseline = half career, half this season (Coulibaly's slump was structural).

## Open questions / next
- Starter flags (box score START_POSITION) for starting-news pricing.
- Blowout weight on fringe minutes, for favourites' benches as well as underdogs.
- Dosunmu without Edwards: rebound chances 16, 16, 4, 5, 7 (8 Nov). Backtest says don't chase two games
  (10 Nov); revisit if it stays under 7 for 3-4 more.
- Minutes weighting in matching games (half-life 3, lineup weights) hasn't had the rate_eval treatment: test it the same way.
- Recalibrate the model (raw model expected 7.2 vs 6 actual) once there are ~50 live bets.
