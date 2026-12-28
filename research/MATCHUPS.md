# What predicts an NFL player's game?

Data: nflverse play-by-play, snap counts, injuries and coverage charting,
2018 to December 2026 (59,000 player-games). Every test predicts a season
using only earlier seasons.

## What helps

| Input | Finding |
|---|---|
| Role (targets, carries, snaps) | By far the largest part. |
| His season so far, and his role right now (last couple of games against his usual share, place on the depth chart, days of rest) | Raised carries R² from .467 to .481, rushing yards from .322 to .332, passing yards from .119 to .144 and catches from .314 to .320. Better in all four seasons for catches, receiving yards and carries; rushing and passing yards got slightly worse in 2026. |
| Being listed as questionable | Regulars sat out 30% of the time (1,636 cases, 2021-26): 13% after a full practice, 29% after a limited one, 55% after none. Those who played finished at 91% of their prediction, between .91 and .92 whichever seasons it is measured on, so predictions are cut to 91%. That helped every player market on average, though not in every season. |
| Being a big favorite with a high passing prediction | Teams favored by 6.5 or more, predicted for 265+ yards: 267 actual against 278 (93 games, 2022-26). The correction helped in four of five seasons and got 2025 slightly worse. |
| Who is out, and who the quarterback is | Second. Raised carries R² from .39 to .43 and catches from .306 to .318. |
| Point spread and total | Small help for everyone, most for rushing and passing yards. |
| What the defense gives up to that position, adjusted for who it has faced | Same direction in all five seasons, 2021-25. The softest tenth of matchups produced 8% more catches and 10% more rushing yards than predicted. The toughest tenth produced 4% fewer catches and 11% fewer rushing yards. |
| Cornerbacks out | About 5% more catches in the most depleted tenth. |
| Rain, wind | Rain: 9% fewer catches, 12% fewer receiving yards. Wind hurts in every season. |
| Man/zone fit | Catches only, about 3% in the best tenth. Same direction every season, but close to noise (t = 2.1). |

## What doesn't

- Man/zone fit for **yards**: no effect (t = 0.9).
- Single-high or two-high safety shells: no effect.
- Blitz rate, pressure rate, defenders in the box: no effect once role and
  opponent are known.
- Extra weight on the very last game, or on recent seasons: no gain.
- A separate correction for stars, whose biggest games run about 5% above the
  prediction: no gain on seasons it wasn't fitted on.
- What a defense allows in touchdowns: made predictions worse in every season,
  so the touchdown model ignores the opponent.

Why coverage disappoints: a receiver's gap between man and zone barely repeats
from one season to the next (r = .22, against .53 for his yards per route versus man).
Defenses do keep their scheme within a season (r = .81), but the player side of the
matchup is mostly noise.

## Accuracy, 2023-26

| | Average miss | Using his 8-game average |
|---|---|---|
| Catches | 1.57 | 1.67 |
| Receiving yards | 21.7 | 22.9 |
| Carries | 3.83 | 4.46 |
| Rushing yards | 23.4 | 25.6 |
| Passing yards | 56.0 | 61.4 |

The stated chances are reliable overall. Over 141,000 checks in 2024-26:

| It said | It happened |
|---|---|
| 55% | 55% |
| 65% | 65% |
| 78% | 79% |
| 83% | 83% |
| 93% | 93% |

Two markets lean one way. Passing yards run 2 to 4 points too high (65% happened
62% of the time), because league-wide passing swings from year to year. Carries run
2 to 6 points too low.

## Prices

The Best Bets tab does not trust the model alone. It averages the other sportsbooks'
no-vig chances, moved to the same line, and goes a quarter of the way toward the
model (in log-odds, never more than a quarter of 1.0). That quarter is a cautious
guess: no free archive of old player lines was found to fit it on. With the
`ODDS_API_KEY` secret set, each game's last prices are saved and graded, and after
1,000 graded lines the measured weight replaces the guess.

## Legs from the same game

`research/exp_links.py` measures how two players' results move together after
allowing for how good each one is. The largest links: a quarterback's passing yards
with his receiver's yards (.34), his tight end's yards (.29) and his receiver's
touchdown (.18). Opposing running backs pull against each other (-.13).

Fitted on 2021-24 and tested on pairs from 2025-26, the links beat multiplying the
two chances (log loss .5845 against .5865). For a quarterback and his receiver both
going over, multiplying said 31%, the links said 36%, and it happened 34% of the time.

## Parlays without prices

`research/exp_parlays.py` replays the app's own parlay ideas on every game from 2022 to
2026, with chances that only know earlier seasons. Each leg is a mark the model gives
58-78%, and legs where the model is furthest above the player's season average come first.

A yardage or catch leg is left out if the player reached the mark in fewer than 3 of his
last 5 games, if his last three games of targets, carries or passes are more than 15%
below his season's, if he played under 55% of the snaps last game, or if players in his
spot have reached the mark against this defense in under half its games. His spot is his place among available teammates at his position
by share of targets or carries, so a second receiver is compared with second receivers.
A player is only in one idea per game.

| Legs | With a touchdown: said, hit | Hit without the screen | No touchdown: said, hit | Hit without the screen |
|---|---|---|---|---|
| 2 | 28.0%, 30.0% | 28.8% | 48.5%, 51.3% | 47.3% |
| 3 | 20.8%, 24.6% | 19.9% | 34.1%, 38.1% | 33.8% |
| 4 | 15.9%, 20.5% | 14.1% | 24.2%, 29.6% | 24.6% |

Each cell covers 950 to 3,100 parlays. Some of the gain comes from picking likelier legs:
the model already weighs form, workload and the defense. On 31,768 past bets
(checked against the lead player at the position), those with two warning signs hit 60%
and the model said 60%. Touchdown legs show
the same record but aren't screened. On 2,042 past touchdown bets the model gave 38% or
more, those passing all three checks hit 47.0% (47.3% said) and the rest 44.8% (44.6%
said), so the checks added nothing the model didn't know.

The record against his own spot adds a little. Over 44,894 past bets the model gave
50-80%, those where it was 65% or better hit 71% (68% said). Where it was 35% or worse
they hit 60% (61% said).

Among bets that pass the other checks, full-time players hit 71.2% (68.2% said, 17,464
bets) and part-time ones 69.0% (66.7% said, 3,461 bets).

For yards and catches, where a season average alone gave these legs 59-64%, the model
said 69-70% and 70-74% hit. That beats a season average, not a sportsbook.

## Against Kalshi

`model/kalshi_check.py` matches settled Kalshi markets to the prediction the model would
have made from earlier seasons only, and to Kalshi's bid and ask half an hour before
kickoff. It reports who was closer, how much weight the model deserves, and what buying
returned after fees. Errors treat each game as one observation, and each player and stat
counts once.

Until it has run, the only evidence is December 27: 134 marks in five games, from prices
copied by hand that morning. The model was closer than Kalshi (log loss .659 against
.689), but buying whenever it was above the price, once per player and stat, won 14 of 27
at an average of 52 cents: a loss of 6% after fees, give or take 33%. That proves nothing
either way.

Looked at after the first six live games and left out, because they didn't help on past
seasons: correcting each player, team or position for its own recent misses, and adding
the spread, roof and exact wind to kicker projections or the opposing quarterback and
pass rush to defense projections (gains within the noise).

## Limits

- Not yet tested against sportsbook lines, which already use most of this. A likely
  result is not automatically a good bet: compare the price with the "fair odds".
- The tests know who was active. A live prediction relies on injury reports. For
  questionable regulars it also saves a second set of numbers for their teammates,
  which the app swaps in when you pick them under "Anyone ruled out?".
- Starting quarterbacks come from daily depth charts. In 2026 that named the right one
  in 409 of 418 starts, against 377 for "whoever started last", and in 38 of the 46
  games where the starter changed, against 5. A new starter with no games this season
  gets no projection.
- Coverage for a season is published after it ends. `model/man_rates.json` can
  hold current rates; otherwise a team's last charted rate is used.
- The matchup corrections are small. They improve R² by about .002 to .005.
