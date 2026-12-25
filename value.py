"""Compare the matchup model with live prices, and build parlays to a payout.

The sportsbooks' own agreement is the starting point: every book's price is
turned into a no-vig chance and moved to the same line. The model then nudges
that number by MODEL_WEIGHT. A bet is only good if one book pays more than the
blended chance deserves.
"""

import math
from itertools import combinations

import numpy as np
from scipy.stats import multivariate_normal, norm

from betting import (_book_probabilities, _event_quotes, _expit, _logit, american_odds,
                     decimal_odds, has_started)
from dfs import event_game, normalize_name, td_chance, team_code

MARKETS = {"player_receptions": "rec", "player_reception_yds": "ry",
           "player_rush_yds": "ruy", "player_pass_yds": "py", "player_anytime_td": "td"}
WORDS = {"rec": "catches", "ry": "receiving yards", "ruy": "rushing yards",
         "py": "passing yards", "td": "touchdown"}
# How far to move from the books' number toward the model's. This is a cautious
# guess, not a fitted value: there is no free archive of old player lines to
# fit it on. Once enough saved lines are graded, results.json has a measured one.
MODEL_WEIGHT = 0.25
MAX_GAP = 1.0            # in log-odds; a wider gap usually means news the model lacks
MIN_OTHER_BOOKS = 2
STALE_MINUTES = 30

# How results for two players in one game move together, measured on held-out
# 2021-26 predictions (research/exp_links.py). Anything not listed was near zero.
LINKS = {
    ("py_QB", "ry_WR", "mate"): .34, ("py_QB", "ry_TE", "mate"): .29,
    ("py_QB", "rec_WR", "mate"): .28, ("py_QB", "rec_TE", "mate"): .24,
    ("py_QB", "ry_RB", "mate"): .22, ("py_QB", "rec_RB", "mate"): .18,
    ("py_QB", "td_WR", "mate"): .18, ("py_QB", "td_TE", "mate"): .13,
    ("py_QB", "ruy_RB", "mate"): -.11, ("ruy_RB", "ry_RB", "mate"): -.10,
    ("rec_RB", "ruy_RB", "mate"): -.14, ("rec_RB", "td_RB", "mate"): -.08,
    ("rec_WR", "ruy_RB", "mate"): -.06, ("rec_TE", "ruy_RB", "mate"): -.07,
    ("ruy_RB", "ry_WR", "mate"): -.05, ("ruy_RB", "ry_TE", "mate"): -.05,
    ("td_TE", "td_WR", "mate"): -.05, ("td_RB", "td_WR", "mate"): -.04,
    ("py_QB", "py_QB", "opp"): .11, ("py_QB", "td_WR", "opp"): .07,
    ("ruy_RB", "ruy_RB", "opp"): -.13, ("ruy_RB", "td_RB", "opp"): -.05,
}


def model_chance(item, market, line):
    """The model's chance of beating ``line`` (a .5 line, or None for a touchdown)."""
    if market == "td":
        return item["chance"].get("1")
    marks = item.get("curve") or item["chance"]
    points = sorted((float(k), v) for k, v in marks.items())
    least = math.floor(line) + 1                     # the result needed to win
    if not points or least < points[0][0] * .5 or least > points[-1][0]:
        return None
    xs, ys = [0.0] + [p for p, _ in points], [.995] + [v for _, v in points]
    return min(max(float(np.interp(least, xs, ys)), .005), .995)


def _shifted(chance, at, to):
    """Move a book's chance from its own line to another, along the model's curve."""
    return _expit(_logit(chance) + _logit(to) - _logit(at))


def _quotes(event):
    """(player, market) -> {book: {"line", "over", "under", "chance"}}."""
    found = {}
    _, _, stale = _event_quotes(event, set(MARKETS), "additive", STALE_MINUTES)
    for book in event.get("bookmakers", []):
        key = book.get("key") or book.get("title")
        name = book.get("title") or key
        for market in book.get("markets", []):
            kind = MARKETS.get(market.get("key"))
            if not kind or (key, market["key"]) in stale:
                continue
            if kind == "td":
                for outcome in market.get("outcomes", []):
                    if str(outcome.get("name", "")).lower() == "yes" and outcome.get("price"):
                        who = normalize_name(outcome.get("description"))
                        found.setdefault((who, kind), {})[name] = {
                            "line": None, "over": outcome["price"], "under": None,
                            "chance": td_chance(outcome["price"])}
                continue
            sides = {}
            for outcome, chance in _book_probabilities(market, "additive").values():
                who, point = normalize_name(outcome.get("description")), outcome.get("point")
                side = str(outcome.get("name", "")).lower()
                if who and point is not None and side in ("over", "under"):
                    sides.setdefault((who, float(point)), {})[side] = (outcome["price"], chance)
            for (who, point), pair in sides.items():
                if len(pair) < 2 or float(point).is_integer():
                    continue                         # a push would need its own maths
                quote = {"line": point, "over": pair["over"][0], "under": pair["under"][0],
                         "chance": pair["over"][1]}
                mine = found.setdefault((who, kind), {})
                if name not in mine or abs(quote["chance"] - .5) < abs(mine[name]["chance"] - .5):
                    mine[name] = quote               # keep the main line
    return found


def picks(events, latest, weight=None, unders=False):
    """Every bet both the books and the model cover, best value first."""
    weight = MODEL_WEIGHT if weight is None else weight
    covered = {(normalize_name(p["name"]), team_code(p["team"])): p for p in latest["players"]}
    games = {f'{team_code(g["away"])}@{team_code(g["home"])}': g for g in latest["games"]}
    rows = []
    for event in events:
        game = event_game(event)
        if game not in games or has_started(event):
            continue
        for (who, market), books in _quotes(event).items():
            player = next((covered[(who, t)] for t in game.split("@") if (who, t) in covered), None)
            item = player and player["markets"].get(market)
            if not item:
                continue
            own = {book: model_chance(item, market, q["line"]) for book, q in books.items()}
            for book, quote in books.items():
                if own[book] is None:
                    continue
                others = [_shifted(q["chance"], own[b], own[book]) for b, q in books.items()
                          if b != book and own[b] is not None]
                if len(others) < MIN_OTHER_BOOKS:
                    continue
                market_view = _expit(sum(map(_logit, others)) / len(others))
                gap = _logit(own[book]) - _logit(market_view)
                blended = _expit(_logit(market_view) + weight * min(max(gap, -MAX_GAP), MAX_GAP))
                for side in ("over", "under") if unders and market != "td" else ("over",):
                    up = side == "over"
                    chance = blended if up else 1 - blended
                    price = quote[side]
                    label = ("Anytime touchdown" if market == "td" else
                             f'{side.capitalize()} {quote["line"]:g} {WORDS[market]}')
                    rows.append({
                        "player": player["name"], "id": player["id"], "pos": player["pos"],
                        "team": player["team"], "game": game, "kickoff": games[game]["kickoff"],
                        "market": market, "side": side, "line": quote["line"], "bet": label,
                        "book": book, "odds": price,
                        "books": market_view if up else 1 - market_view,
                        "model": own[book] if up else 1 - own[book], "chance": chance,
                        "other_books": len(others), "far_apart": abs(gap) > MAX_GAP,
                        "value": chance * decimal_odds(price) - 1})
    return sorted(rows, key=lambda row: -row["value"])


def strength(row):
    """Value for the risk taken (the Kelly fraction), so longshots don't crowd the top."""
    return row["value"] / (decimal_odds(row["odds"]) - 1) if row["value"] > 0 else row["value"]


def best_per_bet(rows):
    """One row per player and market: the book and line with the most value."""
    best = {}
    for row in rows:
        key = (row["id"], row["market"], row["side"])
        if key not in best or row["value"] > best[key]["value"]:
            best[key] = row
    return sorted(best.values(), key=strength, reverse=True)


def link(a, b):
    """Correlation between two players' legs. Different games are independent."""
    if a["game"] != b["game"]:
        return 0.0
    kind = "mate" if a["team"] == b["team"] else "opp"
    one, two = f'{a["market"]}_{a["pos"]}', f'{b["market"]}_{b["pos"]}'
    value = LINKS.get((one, two, kind), LINKS.get((two, one, kind), 0.0))
    return value if a["side"] == b["side"] else -value


def joint_chance(legs):
    """Chance that every leg wins, allowing for links inside a game."""
    total = 1.0
    for game in sorted({leg["game"] for leg in legs}):
        group = [leg for leg in legs if leg["game"] == game]
        matrix = np.eye(len(group))
        for i, j in combinations(range(len(group)), 2):
            matrix[i, j] = matrix[j, i] = link(group[i], group[j])
        if np.array_equal(matrix, np.eye(len(group))):
            total *= math.prod(leg["chance"] for leg in group)
            continue
        smallest = np.linalg.eigvalsh(matrix).min()
        if smallest < .01:                           # keep the matrix usable
            matrix = (matrix + (.01 - smallest) * np.eye(len(group))) / (1.01 - smallest)
        limits = norm.ppf([leg["chance"] for leg in group])
        total *= float(multivariate_normal(np.zeros(len(group)), matrix, seed=1).cdf(limits))
    return total


def _worth_using(row):
    """Skip clearly overpriced legs. Touchdown prices carry a bigger cut."""
    return not row["far_apart"] and row["value"] >= (-.16 if row["market"] == "td" else -.06)


def parlays(rows, payout, legs=(2, 4), touchdown=False, same_game=False, limit=3, pool=16):
    """The likeliest parlays paying at least ``payout`` (decimal odds).

    All legs come from one sportsbook, one per player. Without ``same_game``
    there is one leg per game, and the price is the product of the legs. Books
    pay less than that product for linked legs, so same-game parlays need
    checking against ``fair``.
    """
    options = []
    for book in sorted({row["book"] for row in rows}):
        mine = best_per_bet([r for r in rows if r["book"] == book and _worth_using(r)])
        scorers = [r for r in mine if r["market"] == "td"][:pool // 2]
        mine = [r for r in mine if r["market"] != "td"][:pool] + scorers
        for size in range(legs[0], legs[1] + 1):
            for combo in combinations(mine, size):
                if len({leg["id"] for leg in combo}) < size:
                    continue
                if touchdown and not any(leg["market"] == "td" for leg in combo):
                    continue
                if not same_game and len({leg["game"] for leg in combo}) < size:
                    continue
                price = math.prod(decimal_odds(leg["odds"]) for leg in combo)
                if price >= payout:
                    options.append((math.prod(leg["chance"] for leg in combo), price, book, combo))
    options.sort(key=lambda option: -option[0])
    found = []
    for _, price, book, combo in options[:300]:
        chance = joint_chance(combo)
        found.append({"book": book, "legs": combo, "decimal": price,
                      "odds": american_odds(price), "chance": chance,
                      "fair": american_odds(1 / chance), "value": chance * price - 1,
                      "same_game": len({leg["game"] for leg in combo}) < len(combo)})
    chosen = []
    for parlay in sorted(found, key=lambda p: -p["chance"]):
        bets = {(leg["id"], leg["market"]) for leg in parlay["legs"]}
        shared = [len(bets & {(leg["id"], leg["market"]) for leg in other["legs"]})
                  for other in chosen]
        if all(count <= max(len(bets) - 2, 1) for count in shared):   # real alternatives
            chosen.append(parlay)
        if len(chosen) == limit:
            break
    return chosen
