"""Convert NFL spread and total probabilities between nearby lines.

Books often hang slightly different numbers (Jaguars -6 at one book, -6.5 at
another). Instead of throwing those quotes away, we read each book's no-vig
probability at its own line, infer the expected margin (or total) that the
price implies, and re-price the target line from the historical distribution
of NFL final margins. The distribution keeps key numbers (3, 7, 10, ...), so
crossing a 3 is worth far more than crossing a 5.

Tables come from data/nfl_line_tables.json, built by
scripts/build_nfl_line_tables.py from nflverse closing lines.
"""

import json
import math
from functools import lru_cache
from pathlib import Path

TABLE_PATH = Path(__file__).resolve().parent / "data" / "nfl_line_tables.json"

# How far apart two lines can be and still be converted.
MAX_SHIFT = {"spreads": 3.0, "totals": 3.0}

CONVERTIBLE_MARKETS = ("spreads", "totals")


@lru_cache(maxsize=1)
def _tables():
    try:
        raw = json.loads(TABLE_PATH.read_text())
    except (OSError, ValueError):
        return None
    tables = {}
    for kind in ("spread", "total"):
        block = raw[kind]
        grid = sorted((float(x), row) for x, row in block["rows"].items())
        cumulative = []
        for _, row in grid:
            running, acc = 0.0, []
            for prob in row:
                running += prob
                acc.append(running)
            cumulative.append(acc)
        tables[kind] = {
            "xs": [x for x, _ in grid],
            "rows": [row for _, row in grid],
            "cdf": cumulative,
            "support_min": block["support_min"],
        }
    return tables


def available():
    return _tables() is not None


def _cdf(table, index, value):
    """P(outcome <= value) for grid row ``index``."""
    position = int(math.floor(value)) - table["support_min"]
    if position < 0:
        return 0.0
    cdf = table["cdf"][index]
    return cdf[min(position, len(cdf) - 1)]


def _row_probs(table, index, threshold, over):
    below_or_at = _cdf(table, index, threshold)
    if threshold == math.floor(threshold):
        push = below_or_at - _cdf(table, index, threshold - 1)
    else:
        push = 0.0
    if over:
        return 1 - below_or_at, push
    return below_or_at - push, push


def _side_probability(kind, x, line, over):
    """No-push win probability and push probability at expected value x."""
    table = _tables()[kind]
    xs = table["xs"]
    if x <= xs[0]:
        lo = hi = 0
        weight = 0.0
    elif x >= xs[-1]:
        lo = hi = len(xs) - 1
        weight = 0.0
    else:
        hi = next(i for i, value in enumerate(xs) if value >= x)
        lo = hi - 1
        weight = (x - xs[lo]) / (xs[hi] - xs[lo])
    win_lo, push_lo = _row_probs(table, lo, line, over)
    win_hi, push_hi = _row_probs(table, hi, line, over)
    win = (1 - weight) * win_lo + weight * win_hi
    push = (1 - weight) * push_lo + weight * push_hi
    decided = 1 - push
    return (win / decided if decided > 0 else 0.5), push


def _setup(market_key, outcome_name, point):
    """Map an outcome to (table kind, threshold, over?, sign of x)."""
    if market_key == "spreads":
        # Team +point covers when team margin > -point.
        return "spread", -point, True
    if market_key == "totals":
        return "total", point, outcome_name.lower() == "over"
    raise ValueError(f"{market_key} lines cannot be converted")


def implied_center(market_key, outcome_name, point, probability):
    """Expected margin (spreads) or total (totals) implied by a fair price."""
    kind, threshold, over = _setup(market_key, outcome_name, point)
    xs = _tables()[kind]["xs"]
    lo, hi = xs[0], xs[-1]
    # Win probability rises with x for 'over' sides and falls otherwise.
    for _ in range(60):
        mid = (lo + hi) / 2
        p, _ = _side_probability(kind, mid, threshold, over)
        if (p < probability) == over:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def convert(market_key, outcome_name, from_point, probability, to_point):
    if market_key == "spreads":
        outcome_name = ""          # the team name does not change the maths
    return _convert_cached(
        market_key, outcome_name.lower(), float(from_point),
        round(float(probability), 5), float(to_point),
    )


@lru_cache(maxsize=50000)
def _convert_cached(market_key, outcome_name, from_point, probability, to_point):
    """Re-price one side from ``from_point`` to ``to_point``.

    Returns (no-push win probability, push probability) at ``to_point``,
    or None when the lines are too far apart or tables are missing.
    """
    if not available() or market_key not in CONVERTIBLE_MARKETS:
        return None
    if abs(from_point - to_point) > MAX_SHIFT[market_key]:
        return None
    probability = min(max(probability, 0.01), 0.99)
    center = implied_center(market_key, outcome_name, from_point, probability)
    kind, threshold, over = _setup(market_key, outcome_name, to_point)
    return _side_probability(kind, center, threshold, over)


def push_probability(market_key, outcome_name, point, probability):
    """Chance the bet pushes at ``point`` given its fair no-push probability."""
    if (
        not available()
        or market_key not in CONVERTIBLE_MARKETS
        or point is None
        or point != math.floor(point)
    ):
        return 0.0
    result = convert(market_key, outcome_name, point, probability, point)
    return result[1] if result else 0.0
