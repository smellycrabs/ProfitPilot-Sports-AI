# What predicts an NFL player's game?

Data: nflverse play-by-play, snap counts, injuries and coverage charting,
2018 to December 2026 (59,000 player-games). Every test predicts a season
using only earlier seasons.

## What helps

| Input | Finding |
|---|---|
| Role (targets, carries, snaps) | By far the largest part. |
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
- What a defense allows in touchdowns: made predictions worse in every season,
  so the touchdown model ignores the opponent.

Why coverage disappoints: a receiver's gap between man and zone barely repeats
from one season to the next (r = .22, against .53 for his yards per route versus man).
Defenses do keep their scheme within a season (r = .81), but the player side of the
matchup is mostly noise.

## Accuracy, 2023-26

| | Average miss | Using his 8-game average |
|---|---|---|
| Catches | 1.58 | 1.67 |
| Receiving yards | 21.9 | 22.9 |
| Carries | 3.90 | 4.46 |
| Rushing yards | 23.7 | 25.6 |
| Passing yards | 56.6 | 61.4 |

The stated chances are reliable. Over 141,000 checks in 2024-26:

| It said | It happened |
|---|---|
| 55% | 55% |
| 65% | 65% |
| 77% | 78% |
| 83% | 83% |
| 93% | 93% |

## Limits

- Not compared with sportsbook lines, which already use most of this. A likely
  result is not automatically a good bet: compare the price with the "fair odds".
- The tests know who was active. A live prediction relies on injury reports.
- Coverage for a season is published after it ends. `model/man_rates.json` can
  hold current rates; otherwise a team's last charted rate is used.
- The matchup corrections are small. They improve R² by about .002 to .005.
