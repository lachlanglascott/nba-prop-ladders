# Thesis-first slate + "who might miss" board (design, 16 Nov 2026)

## Why
15 Nov: the user won on Risacher (bet *before* Kyrie and Aldama were ruled out on a B2B, blowout risk) and
Okongwu 15p/10r $6.50 (Landale out, soft MIL matchup for bigs). They skipped the card after checking it (early card
0/4, Jaquez lost). Diagnosis:
1. Honest fair = market + 0.15 x (model - market), so card EV is mostly one book's price vs the median ("nice odds").
2. The engine knows P(sits) (rest.py, availability.py) but only uses it for "if he sits" bets, which wait for the news.
3. Single high rungs, though the bet log and angles.md say combos and timing are where the edge is.
4. The insight was there but only surfaced when asked.

## The slate, in order
1. **Who might miss** (new, C)
2. **Thesis tips** (A): 2-4 a night, each a named story
3. **Engine leans**: today's spots, trimmed, tagged "price-led" when one book is the whole edge
4. Friend's tips (unchanged)

## 1. Who might miss
- Every rotation player with P(sits) >= 25% before the report: B2B rest pattern, carry-forward, Q/D status,
  minutes restriction after a return. One plain line of why ("B2B second night, sat 4 of 6 last season → 65%").
- His beneficiaries (minutes + usage from games without him) with their current lines.
- Bet now vs wait: EV now = P(sits)·EV|out + (1-P)·EV|in at today's price, vs expected EV after the news (book moved).
- Blowout bench minutes as an upside (spread ~12+).

## 2. Thesis tips
- **Primary reason, one is enough:** fresh absence, likely pre-news absence, backup big with the starter out,
  assist luck (the tested edges).
- **Supporting reasons, stack only:** angle H matchup, blowout bench, pace, usage bump. Each one raises the grade/stake.
- Gap must be in *chances*: model p must clear the market's p, not only the best book's price. Price sets "take at".
- Combo shape by default when the thesis is minutes (P/R, P/R/A at moderate rungs); singles for one-stat theses.
- Written as a paragraph: the story, what has to happen, what kills it.

## 3. Engine leans
- Kept, capped, labelled. The re-run after the 5 PM ET report covers every game, not only the late ones.

## Measuring
- Track thesis tips, board early bets and engine leans separately, by number of reasons, with CLV
  (closing snapshot every day). User bets logged under the thesis they used.

## Build order
1. Who-might-miss board (on the 16 Nov slate)
2. Thesis tips + "model p > market p" gate + combo default
3. Re-run-all-games after 5 PM; per-category record in grading
