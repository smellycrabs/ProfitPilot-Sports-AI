"""Build NFL margin and total-points distributions for line conversion.

Reads nflverse's games.csv (closing spread and total for every game since
1999) and writes data/nfl_line_tables.json:

* ``spread``: for each expected margin x (a team's spread line, as points
  that team is expected to win by) the probability of each final margin.
* ``total``: for each total line, the probability of each final total.

Each row is a kernel-weighted histogram of the *actual* final margins (or
totals) of games with a similar closing line, so key numbers such as 3, 7
and 10 keep their real frequency instead of being smoothed away.

Usage:
    python scripts/build_nfl_line_tables.py [path-or-url-to-games.csv]
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GAMES_URL = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"
OUT = Path(__file__).resolve().parents[1] / "data" / "nfl_line_tables.json"

MARGINS = np.arange(-60, 61)
TOTALS = np.arange(0, 121)
SPREAD_GRID = np.round(np.arange(-20, 20.01, 0.5), 1)
TOTAL_GRID = np.round(np.arange(30, 60.01, 0.5), 1)
BANDWIDTH = 1.0


def kernel_rows(lines, values, grid, support, bandwidth=BANDWIDTH):
    rows = {}
    index = np.clip(values - support[0], 0, len(support) - 1).astype(int)
    for x in grid:
        weights = np.exp(-0.5 * ((lines - x) / bandwidth) ** 2)
        hist = np.bincount(index, weights=weights, minlength=len(support))
        hist = hist + 1e-4 * weights.sum() / len(support)
        rows[f"{x:g}"] = np.round(hist / hist.sum(), 6).tolist()
    return rows


def main(source=GAMES_URL):
    games = pd.read_csv(source)
    games = games.dropna(subset=["result", "spread_line"])
    # nflverse: result = home - away; spread_line > 0 means home favoured.
    # Use both teams' perspectives so the table is symmetric.
    lines = np.r_[games.spread_line.values, -games.spread_line.values]
    margins = np.r_[games.result.values, -games.result.values]
    spread = kernel_rows(lines, margins, SPREAD_GRID, MARGINS)

    totals = games.dropna(subset=["total", "total_line"])
    total = kernel_rows(
        totals.total_line.values, totals.total.values, TOTAL_GRID, TOTALS
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "source": "nflverse games.csv closing lines",
        "games": int(len(games)),
        "seasons": [int(games.season.min()), int(games.season.max())],
        "bandwidth": BANDWIDTH,
        "spread": {"support_min": int(MARGINS[0]), "rows": spread},
        "total": {"support_min": int(TOTALS[0]), "rows": total},
    }, separators=(",", ":")))
    print(f"wrote {OUT} from {len(games)} games")


if __name__ == "__main__":
    main(*sys.argv[1:])
