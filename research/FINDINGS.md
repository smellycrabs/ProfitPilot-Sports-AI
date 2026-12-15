# Accuracy research: what changed and why

This branch upgrades how the NFL Picks tab estimates a fair price. Every
change below was tested first, either on real NFL closing lines or on a
simulated market where the true probabilities are known.

## Summary

| Change | Evidence | Effect |
|---|---|---|
| Additive (Shin) no-vig instead of multiplicative | 5,487 NFL closing moneylines, 2006–2026 | Best-calibrated (slope 1.00 vs 1.04); multiplicative understates big favourites |
| Sharp-book weighting on game lines (Pinnacle ×6, Circa ×4, Betfair ×3…) | Simulation, 3 margin models × 3 seeds | Flagged bets truly +EV: 63–85% → 91–97%; displayed EV becomes honest |
| Pinnacle added to the feed at no extra credit cost | Odds API pricing: up to 10 named books = 1 region | Gives the sharp weighting something to weight |
| NFL key-number line conversion (−6 vs −6.5) | Leave-one-season-out on 7,483 games | Push at 3 predicted 8.8% (actual 8.9%); a bell curve says 3.0% |
| Push-aware EV on whole-number spreads/totals | Same tables | EV no longer ignores the ~9% push chance at 3 |
| Stale-quote filter (market `last_update`) | Odds API returns market-level timestamps | Old quotes no longer drag the consensus |
| Confidence label; parlays use only Medium/High legs | Simulation | Low-confidence 3-leg parlays showed +19.5% EV but were worth +4.4% |
| Default minimum EV 2% → 3% | Threshold sweep | Raising the bar raises the share of real edges (80% → 86–94% at 4%) |
| Closing line value (CLV) in the paper tracker | Published studies (below) | The fastest reliable read on whether picks have an edge |

**End-to-end check of the shipped code** (`exp_engine.py`, the app's old vs new
`screen_prices` on the simulated market, game lines, minimum 3 books, 2% bar):

| Feed | Engine | Shown EV | True EV | Truly +EV |
|---|---|---|---|---|
| With Pinnacle | old | +6.2% | +1.3% | 62% |
| With Pinnacle | **new** | +5.6% | **+5.2%** | **93%** |
| Soft books only | old | +6.4% | −0.2% | 54% |
| Soft books only | **new** | +5.7% | **+3.3%** | **74%** |

With the old engine and only soft books, flagged game-line picks were on
average worth nothing even though the screen showed +6%. Props barely change
(74% → 73% truly +EV), which is expected: props stay equal-weighted (see below).

## 1. Which way to remove the margin

`exp_devig.py`: 5,487 NFL games with closing moneylines and results
(nflverse, 2006–2026, median overround 2.5%).

| Method | Log loss | Calibration slope (ideal 1.00) |
|---|---|---|
| Multiplicative (old default) | 0.60936 | 1.038 |
| Additive / Shin | 0.60921 | **1.001** |
| Power | 0.60920 | 0.982 |

Favourites priced at 80–90% by the multiplicative method won 84.9% of the
time; multiplicative said 84.2%, additive 85.1%. The log-loss differences are
small and not statistically significant at this low margin (bootstrap CI
includes zero), but the calibration slope and every favourite bucket favour
additive. The gap grows with the margin, so it matters more for props and soft
books (7–10% margins). This matches published comparisons: a 64,670-market
study found multiplicative "the clear worst"; Štrumbelj (2014) and Clarke,
Kovalchik & Ingram (2017) found Shin/power beat basic normalisation.

## 2. Sharp-book weighting

`sim_market.py`, `exp_robust.py`: each simulated event has a true probability;
one sharp book and six soft books quote it with noise (soft books share a
"copy feed" error), soft books are sometimes stale, and margins are 2.5%
(sharp) / 4.8% (soft) for sides and 5% / 8.5% for props. To avoid rigging the
test, books add margin three different ways (power, multiplicative, additive)
and every estimator is scored under all three.

Share of flagged bets (estimated EV ≥ 2%) that were truly +EV:

| Estimator | Sides | Props |
|---|---|---|
| Equal-weight mean, multiplicative (old) | 63–85% | 80–83% |
| Equal-weight mean, additive | 81–86% | 80–81% |
| Median, additive | 83–87% | 80% |
| **Sharp ×4–×8, additive** | **91–97%** | **87–89%** |

This lines up with published evidence: DataGolf found the best predictions
from all books' closing odds put 95–100% of the weight on Pinnacle; Buchdahl
found a near one-to-one link between Pinnacle's no-vig closing probabilities
and results.

**Why props stay equal-weighted:** practitioners and prop-accuracy trackers
agree there is no reliably sharp book for NFL player props (Pinnacle and
Bookmaker hang low prop limits; one live tracker has Pinnacle trailing the
market average on props). Weighting a book that isn't actually sharper would
hurt, so the app only applies sharp weights to game lines and game props.

## 3. Key numbers and line conversion

`exp_lines.py`, `exp_push.py`, `scripts/build_nfl_line_tables.py`.

Books often hang different numbers (−6 vs −6.5). The old engine threw those
quotes away. The new one infers the expected margin implied by each book's
price and re-prices the target line from the historical distribution of NFL
final margins for games with a similar spread, which keeps key numbers.

Chance the favourite wins by exactly the key number (season held out):

| Key | Actual | Key-number model | Normal (bell curve) |
|---|---|---|---|
| 3 | 8.9% | 8.8% | 3.0% |
| 7 | 6.2% | 6.0% | 3.0% |

Examples from the shipped tables (fair 50% at the first line):

| Move | Win chance after | Push chance after |
|---|---|---|
| −2.5 → −3 | 45.3% | 8.6% |
| −4.5 → −5 | 48.9% | 2.2% |
| −6 → −6.5 | 48.2% | 0% |

Converted quotes count at 0.75 weight and only within 3 points.

Also tested: averaging the moneyline with the spread-implied win probability.
It did not improve accuracy significantly (log loss −0.0002, CI includes zero),
so it was not added.

## 4. Parlays and thresholds

`exp_sim2.py`. Estimation error compounds across legs:

| Sides, same book | Shown EV | True EV | Truly +EV |
|---|---|---|---|
| 3 legs, old estimator | +19.5% | +4.4% | 64% |
| 3 legs, sharp-weighted | +17.7% | +16.7% | 99% |

Raising the minimum EV filter raises precision (props, sharp-weighted): 2% →
88% truly +EV, 4% → 94%, 6% → 97%. The default is now 3%.

With no sharp book in the feed, more books help a lot (sides, additive): 3
books → +1.6% true EV, 8 books → +3.8%.

## 5. Closing line value

A 98,493-match study found bet-by-bet returns rose one-for-one with the return
CLV implies (slope 1.02), and that telling a 2% edge from zero takes about
24,000 bets by profit but about 76 by CLV. CLV is much weaker on props and
niche markets, because their closing lines are less efficient.

The tracker now stores the consensus at save time and refreshes it on every
scan until kickoff; the last pre-game scan becomes the closing line. Scan
shortly before kickoff to capture it.

## Caveats

* The real-data tests use one closing line per game (as published by
  nflverse), not every book, so they test the no-vig method and key numbers,
  not the multi-book consensus. The consensus results come from simulation;
  the direction is robust across margin models and seeds, but the absolute EV
  numbers depend on the simulated noise and stale-line rates and are likely
  optimistic for real soft books.
* Nothing here shows that the app is profitable. It shows that what it flags
  is more likely to be a real price discrepancy than before.

## Next steps (not built yet)

1. **Backtest on real multi-book history.** The Odds API historical endpoint
   (paid plans; 10 credits per region per market) can replay the screen a few
   hours before kickoff and score each pick by CLV against Pinnacle's close.
   One snapshot covers every game for the featured markets; at 30 credits a
   snapshot (3 markets, 10 books) and a pre-game plus a closing snapshot for
   each kickoff window, a season is roughly 4,000–6,000 credits.
   This is the single most valuable next test.
2. **Learn book weights from CLV.** Once CLV data accumulates, fit each book's
   weight from how well it predicts the close instead of fixed weights.
3. **Prop line conversion.** Convert prop lines (64.5 vs 70.5 yards) with
   per-stat distributions from nflverse player stats, then test it the same
   way as spreads.
4. **Stake sizing.** Suggest fractional (¼) Kelly stakes scaled by
   confidence; published comparisons find full Kelly fails in practice because
   the true probability is never known.
5. **Correlated same-game parlays.** Price SGPs with simulated correlations
   rather than excluding them.

## Rerun everything

```bash
pip install numpy pandas scipy statsmodels
cd research
python exp_devig.py        # no-vig calibration on real NFL lines
python exp_lines.py        # line conversion, cross-market test
python exp_push.py         # push probabilities at 3 and 7
python exp_robust.py       # simulation across margin models
python exp_sim2.py         # no-sharp feeds, thresholds, parlays
python exp_engine.py       # old vs new app engine on the simulation
```

The real-data scripts download nflverse's `games.csv` from GitHub; set
`NFL_GAMES_CSV` to a local copy to skip the download. Rebuild the line tables
with `python scripts/build_nfl_line_tables.py`.

## Sources

* upside.tools, "Which Devig Method Is Most Accurate? 64,670 Markets"
* Štrumbelj (2014), International Journal of Forecasting; Clarke, Kovalchik &
  Ingram (2017) — via howprosbet.com and sharperpoints.com summaries
* DataGolf, "How sharp are bookmakers?"
* Buchdahl / football-data.co.uk, "The Efficiency of the Pinnacle.com Closing Line"
* open-familyoffice.com, "Does Closing Line Value Predict Betting Profit?
  Evidence From 98,000 Football Matches"
* Unabated, "The Biggest Mistake You're Making When Betting NFL Player Props";
  Establish The Run, "Understanding the Current Ecosystem of NFL Player Props";
  PropLine sportsbook accuracy report
* The Odds API docs: v4 guide, historical odds, bookmaker list
* Uhrín et al. (2021), "Optimal sports betting strategies in practice"
* nflverse/nfldata `games.csv` (closing lines and results)
