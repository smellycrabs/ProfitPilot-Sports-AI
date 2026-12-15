"""Market-consensus bet research helpers; these are not predictive models.

Every price is compared with a leave-one-book-out consensus: the no-vig
probability for the same selection (same market, player or team, side and
line) from the other bookmakers that offer it.

Accuracy features (see research/FINDINGS.md for the tests behind them):

* Additive no-vig by default. On 5,487 NFL closing moneylines it was the
  best-calibrated method; multiplicative understates big favourites.
* Sharp-book weighting for game lines (Pinnacle, Circa, Betfair...). In
  simulation it raised the share of flagged bets that were truly +EV from
  roughly 63-85% to 91-97% and made the displayed EV close to the real one.
  Player props stay equal-weighted: no book is reliably sharp on props.
* NFL spreads and totals at nearby lines (-6 vs -6.5) are converted with
  the historical margin distribution (key numbers kept) instead of ignored.
* Quotes much older than the freshest quote for the same market are left
  out of the consensus.
* Whole-number spreads and totals account for the chance of a push.
"""

import math
from datetime import datetime, timedelta, timezone
from itertools import combinations

import lines


# ---------------- MARKET CATALOGUE ----------------

GAME_LINE_MARKETS = {
    "h2h": "Moneyline",
    "spreads": "Spread",
    "totals": "Total",
}

GAME_PROP_MARKETS = {
    "team_totals": "Team total",
    "h2h_h1": "1st half moneyline",
    "spreads_h1": "1st half spread",
    "totals_h1": "1st half total",
    "h2h_q1": "1st quarter moneyline",
    "spreads_q1": "1st quarter spread",
    "totals_q1": "1st quarter total",
}

NFL_PLAYER_PROP_MARKETS = {
    "player_pass_yds": "Pass yards",
    "player_pass_tds": "Pass TDs",
    "player_pass_completions": "Pass completions",
    "player_pass_attempts": "Pass attempts",
    "player_pass_interceptions": "Interceptions thrown",
    "player_rush_yds": "Rush yards",
    "player_rush_attempts": "Rush attempts",
    "player_receptions": "Receptions",
    "player_reception_yds": "Receiving yards",
    "player_rush_reception_yds": "Rush + rec yards",
    "player_anytime_td": "Anytime TD",
}

MARKET_LABELS = {
    **GAME_LINE_MARKETS,
    **GAME_PROP_MARKETS,
    **NFL_PLAYER_PROP_MARKETS,
}


DEVIG_METHODS = ("additive", "multiplicative", "power", "conservative")

# Relative weight of each book in the consensus for game lines and game props.
# Keys are The Odds API bookmaker keys; unlisted books weigh 1.
SHARP_BOOK_WEIGHTS = {
    "pinnacle": 6.0,
    "circasports": 4.0,
    "betfair_ex_eu": 3.0,
    "betfair_ex_uk": 3.0,
    "matchbook": 2.0,
    "lowvig": 2.0,
    "betonlineag": 1.5,
    "novig": 1.5,
    "prophetx": 1.5,
}
SHARP_WEIGHT_FLOOR = 3.0      # a book at or above this counts as "sharp"
CONVERTED_LINE_WEIGHT = 0.75  # converted quotes count a bit less than exact ones
CONFIDENCE_ORDER = {"Low": 0, "Medium": 1, "High": 2}


def uses_sharp_weights(market_key):
    return not market_key.startswith("player_")


def market_label(market_key):
    return MARKET_LABELS.get(
        market_key,
        market_key.replace("_", " ").capitalize(),
    )


def market_group(market_key):
    """Coarse bet type used by the paper tracker."""
    if market_key.startswith("player_"):
        return "Player prop"
    if market_key in GAME_PROP_MARKETS or market_key.startswith("team_totals"):
        return "Game prop"
    if market_key.startswith("spreads"):
        return "Spread"
    if market_key.startswith("totals"):
        return "Over / Under"
    return "Moneyline"


# ---------------- ODDS MATH ----------------

def decimal_odds(american_odds):
    odds = int(american_odds)
    if odds == 0:
        raise ValueError("American odds cannot be zero.")
    if odds > 0:
        return 1 + odds / 100
    return 1 + 100 / abs(odds)


def american_odds(decimal_price):
    price = float(decimal_price)
    if price <= 1:
        raise ValueError("Decimal odds must be greater than 1.")
    if price >= 2:
        return round((price - 1) * 100)
    return -round(100 / (price - 1))


# ---------------- OUTCOME IDENTITY ----------------

def _point(outcome):
    point = outcome.get("point")
    if point is None:
        return None
    try:
        return float(point)
    except (TypeError, ValueError):
        return None


def _pair_key(market_key, outcome):
    """Outcomes sharing this key are the two (or more) sides of one bet.

    Spreads pair Team A -3.5 with Team B +3.5, so they share abs(line).
    Totals, team totals and player props pair Over/Under at the same line
    for the same team or player (``description``).
    """
    point = _point(outcome)
    if point is not None and market_key.startswith(
        ("spreads", "alternate_spreads")
    ):
        point = abs(point)
    return (market_key, outcome.get("description"), point)


def _selection_key(market_key, outcome):
    """Identity of one side, comparable across bookmakers."""
    return (
        market_key,
        outcome.get("description"),
        outcome.get("name"),
        _point(outcome),
    )


def selection_label(market_key, outcome):
    name = outcome.get("name", "")
    description = outcome.get("description")
    point = _point(outcome)

    if market_key.startswith("spreads"):
        text = f"{name} {point:+g}" if point is not None else name
    elif point is not None:
        text = f"{name} {point:g}"
    else:
        text = name

    if description:
        text = f"{description} {text}"
    if market_key != "h2h":
        text = f"{text} ({market_label(market_key)})"
    return text


def _power_devig(implied):
    lo, hi = 0.5, 3.0
    for _ in range(60):
        k = (lo + hi) / 2
        if sum(p ** k for p in implied) > 1:
            lo = k
        else:
            hi = k
    k = (lo + hi) / 2
    return [p ** k for p in implied]


def no_vig(implied, method="additive"):
    """Fair probabilities from implied probabilities (which sum above 1)."""
    total = sum(implied)
    multiplicative = [p / total for p in implied]
    if method == "multiplicative" or total <= 1:
        return multiplicative

    additive = [p - (total - 1) / len(implied) for p in implied]
    if min(additive) <= 0:
        additive = multiplicative          # additive breaks on extreme prices
    if method == "additive":
        return additive

    power = _power_devig(implied)
    if method == "power":
        return power
    if method == "conservative":
        # Lowest fair probability any method gives: fewest false positives.
        return [min(values) for values in zip(multiplicative, additive, power)]
    raise ValueError(f"Unknown no-vig method: {method}")


def _no_vig_probabilities(outcomes, method="additive"):
    """Map name -> no-vig probability for one group of competing outcomes."""
    implied = {}
    for outcome in outcomes:
        try:
            price = int(outcome["price"])
            if price:
                implied[outcome["name"]] = 1 / decimal_odds(price)
        except (KeyError, TypeError, ValueError):
            continue

    if len(implied) < 2 or sum(implied.values()) <= 0:
        return {}
    names = list(implied)
    return dict(zip(names, no_vig([implied[n] for n in names], method)))


def _book_probabilities(market, method="additive"):
    """Return selection_key -> (outcome, no-vig probability) for one book."""
    market_key = market.get("key", "")
    groups = {}
    for outcome in market.get("outcomes", []):
        if not isinstance(outcome, dict) or "name" not in outcome:
            continue
        groups.setdefault(_pair_key(market_key, outcome), []).append(outcome)

    result = {}
    for outcomes in groups.values():
        probabilities = _no_vig_probabilities(outcomes, method)
        for outcome in outcomes:
            name = outcome["name"]
            if name in probabilities:
                result[_selection_key(market_key, outcome)] = (
                    outcome,
                    probabilities[name],
                )
    return result


# ---------------- EVENTS ----------------

def _parse_time(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def has_started(event, now=None):
    """True when the event's start time has passed (live odds are skipped)."""
    start = _parse_time(event.get("commence_time"))
    if start is None:
        return False
    now = now or datetime.now(timezone.utc)
    return start <= now


def merge_event_markets(events):
    """Combine several API responses for the same games into one list.

    The featured-markets endpoint returns many games; the event-odds endpoint
    returns one game with props. Bookmakers are matched by key and their
    markets concatenated (later copies of the same market key are ignored).
    """
    merged = {}
    order = []
    for event in events:
        if not isinstance(event, dict) or not event.get("id"):
            continue
        event_id = event["id"]
        if event_id not in merged:
            merged[event_id] = {
                **{k: v for k, v in event.items() if k != "bookmakers"},
                "bookmakers": [],
            }
            order.append(event_id)
        target = merged[event_id]
        books = {
            book.get("key") or book.get("title"): book
            for book in target["bookmakers"]
        }
        for book in event.get("bookmakers", []):
            book_key = book.get("key") or book.get("title")
            if book_key not in books:
                books[book_key] = {
                    **{k: v for k, v in book.items() if k != "markets"},
                    "markets": [],
                }
                target["bookmakers"].append(books[book_key])
            existing = {m.get("key") for m in books[book_key]["markets"]}
            for market in book.get("markets", []):
                if market.get("key") not in existing:
                    books[book_key]["markets"].append(market)
                    existing.add(market.get("key"))
    return [merged[event_id] for event_id in order]


# ---------------- SCREENING ----------------

def _logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _expit(x):
    return 1 / (1 + math.exp(-x))


def _event_quotes(event, wanted, method, stale_minutes):
    """book_key -> {selection_key: (outcome, probability)} minus stale quotes."""
    per_book, titles, updated = {}, {}, {}
    for book in event.get("bookmakers", []):
        book_key = book.get("key") or book.get("title") or ""
        titles[book_key] = book.get("title") or book_key
        for market in book.get("markets", []):
            market_key = market.get("key")
            if wanted is not None and market_key not in wanted:
                continue
            seen = _parse_time(market.get("last_update") or book.get("last_update"))
            if seen is not None:
                updated[(book_key, market_key)] = seen
            per_book.setdefault(book_key, {}).update(
                _book_probabilities(market, method)
            )

    stale = set()
    if stale_minutes is not None and updated:
        freshest = {}
        for (book_key, market_key), seen in updated.items():
            if market_key not in freshest or seen > freshest[market_key]:
                freshest[market_key] = seen
        limit = timedelta(minutes=stale_minutes)
        stale = {
            key for key, seen in updated.items()
            if freshest[key[1]] - seen > limit
        }
    return per_book, titles, stale


def _peer_estimates(per_book, stale, target_book, key, convert_lines):
    """[(book_key, probability, exact?)] from every other book."""
    market_key, description, name, point = key
    peers = []
    for other_key, selections in per_book.items():
        if other_key == target_book or (other_key, market_key) in stale:
            continue
        if key in selections:
            peers.append((other_key, selections[key][1], True))
            continue
        if not convert_lines or point is None:
            continue
        if market_key not in lines.CONVERTIBLE_MARKETS:
            continue
        for (m, d, n, other_point), (_, probability) in selections.items():
            if (m, d, n) != (market_key, description, name) or other_point is None:
                continue
            converted = lines.convert(
                market_key, name, other_point, probability, point
            )
            if converted:
                peers.append((other_key, converted[0], False))
                break
    return peers


def _consensus(peers, market_key, book_weights):
    weights = book_weights if uses_sharp_weights(market_key) else {}
    total = weighted = 0.0
    sharp = False
    for book_key, probability, exact in peers:
        weight = weights.get(book_key, 1.0)
        sharp = sharp or weight >= SHARP_WEIGHT_FLOOR
        if not exact:
            weight *= CONVERTED_LINE_WEIGHT
        total += weight
        weighted += weight * _logit(probability)
    return _expit(weighted / total), sharp


def confidence_label(reference_books, sharp_reference):
    if sharp_reference and reference_books >= 3:
        return "High"
    if sharp_reference or reference_books >= 4:
        return "Medium"
    return "Low"


def expected_value(market_key, outcome_name, point, fair_probability, odds):
    """EV per $1, counting the push chance on whole-number NFL lines."""
    push = 0.0
    if point is not None:
        push = lines.push_probability(
            market_key, outcome_name, point, fair_probability
        )
    return (1 - push) * (fair_probability * decimal_odds(odds) - 1), push


def screen_prices(
    events,
    markets=None,
    min_ev=0.02,
    min_reference_books=2,
    now=None,
    include_started=False,
    devig="additive",
    book_weights=None,
    stale_minutes=30,
    convert_lines=True,
):
    """Every price whose estimated EV clears ``min_ev``, at every book.

    One selection can appear several times (once per book that beats the
    consensus). Use :func:`best_prices` for one row per selection, and pass
    this full list to :func:`suggest_parlays` so parlays can be priced at a
    single book.
    """
    wanted = set(markets) if markets else None
    weights = SHARP_BOOK_WEIGHTS if book_weights is None else book_weights
    candidates = []

    for event in events:
        if not include_started and has_started(event, now):
            continue

        per_book, titles, stale = _event_quotes(
            event, wanted, devig, stale_minutes
        )

        for book_key, selections in per_book.items():
            for key, (outcome, _) in selections.items():
                try:
                    odds = int(outcome["price"])
                    if odds == 0:
                        continue
                except (KeyError, TypeError, ValueError):
                    continue

                peers = _peer_estimates(
                    per_book, stale, book_key, key, convert_lines
                )
                if len(peers) < min_reference_books:
                    continue

                market_key = key[0]
                fair_probability, sharp = _consensus(peers, market_key, weights)
                ev, push = expected_value(
                    market_key, outcome.get("name", ""), key[3],
                    fair_probability, odds,
                )
                if ev < min_ev:
                    continue

                price = decimal_odds(odds)
                candidates.append({
                    "event_id": event.get("id"),
                    "event": (
                        f'{event.get("away_team", "Away")} @ '
                        f'{event.get("home_team", "Home")}'
                    ),
                    "commence_time": event.get("commence_time"),
                    "market": market_key,
                    "market_label": market_label(market_key),
                    "bet_type": market_group(market_key),
                    "description": outcome.get("description"),
                    "point": key[3],
                    "selection": selection_label(market_key, outcome),
                    "selection_key": key,
                    "bookmaker": titles[book_key],
                    "bookmaker_key": book_key,
                    "odds": odds,
                    "fair_probability": fair_probability,
                    "push_probability": push,
                    "implied_probability": 1 / price,
                    "edge": fair_probability - 1 / price,
                    "expected_value": ev,
                    "reference_books": len(peers),
                    "converted_references": sum(1 for p in peers if not p[2]),
                    "sharp_reference": sharp,
                    "confidence": confidence_label(len(peers), sharp),
                })

    return sorted(
        candidates,
        key=lambda item: item["expected_value"],
        reverse=True,
    )


def consensus_probability(
    event,
    selection_key,
    devig="additive",
    book_weights=None,
    stale_minutes=30,
    convert_lines=True,
):
    """Fair probability for one selection from all books (used for CLV)."""
    weights = SHARP_BOOK_WEIGHTS if book_weights is None else book_weights
    market_key = selection_key[0]
    per_book, _, stale = _event_quotes(event, {market_key}, devig, stale_minutes)
    peers = _peer_estimates(per_book, stale, None, tuple(selection_key), convert_lines)
    if not peers:
        return None
    return _consensus(peers, market_key, weights)[0]


def closing_line_value(odds, closing_probability):
    """Expected return per $1 of a bet at ``odds`` if the close is fair."""
    if closing_probability is None:
        return None
    return closing_probability * decimal_odds(odds) - 1


def best_prices(candidates):
    """Keep the highest-EV book for each (event, selection)."""
    best = {}
    for candidate in candidates:
        key = (candidate["event_id"], candidate["selection_key"])
        current = best.get(key)
        if current is None or candidate["expected_value"] > current["expected_value"]:
            best[key] = candidate
    return sorted(
        best.values(),
        key=lambda item: item["expected_value"],
        reverse=True,
    )


def recommend_bets(events, markets=None, **kwargs):
    """One best-priced row per selection across the requested markets."""
    return best_prices(screen_prices(events, markets=markets, **kwargs))


def recommend_moneyline_bets(events, min_ev=0.02, min_reference_books=2, **kwargs):
    """Backward-compatible moneyline-only screen."""
    return recommend_bets(
        events,
        markets=("h2h",),
        min_ev=min_ev,
        min_reference_books=min_reference_books,
        **kwargs,
    )


# ---------------- PARLAYS ----------------

def suggest_parlays(
    candidates,
    max_legs=3,
    limit=5,
    per_book_candidates=8,
    min_confidence="Medium",
):
    """Build small parlays that could actually be placed at one sportsbook.

    * Every leg comes from the same bookmaker, at that book's own price.
    * At most one leg per game, because legs from the same game (for example
      a QB's passing yards and his team's moneyline) are correlated and
      sportsbooks price same-game parlays differently.
    * The hit chance multiplies consensus estimates, assuming independence.
    * Only legs at or above ``min_confidence``: estimation error compounds
      across legs, and in simulation low-confidence parlays showed several
      times their real EV.
    """
    floor = CONFIDENCE_ORDER.get(min_confidence, 0) if min_confidence else 0
    by_book = {}
    for candidate in candidates:
        event_id = candidate.get("event_id")
        if event_id is None:
            continue
        level = CONFIDENCE_ORDER.get(candidate.get("confidence", "High"), 0)
        if level < floor:
            continue
        book = candidate.get("bookmaker_key") or candidate.get("bookmaker")
        games = by_book.setdefault(book, {})
        current = games.get(event_id)
        if current is None or candidate["expected_value"] > current["expected_value"]:
            games[event_id] = candidate

    parlays = []
    for book, games in by_book.items():
        legs_pool = sorted(
            games.values(),
            key=lambda item: item["expected_value"],
            reverse=True,
        )[:per_book_candidates]

        for leg_count in range(2, min(max_legs, len(legs_pool)) + 1):
            for legs in combinations(legs_pool, leg_count):
                decimal_price = 1.0
                fair_probability = 1.0
                for leg in legs:
                    decimal_price *= decimal_odds(leg["odds"])
                    # A pushed leg drops out of the parlay; approximate it as
                    # a win at even money by folding pushes into the hit rate.
                    push = leg.get("push_probability", 0.0)
                    fair_probability *= (
                        leg["fair_probability"] * (1 - push)
                        + push / decimal_odds(leg["odds"])
                    )

                expected_value = fair_probability * decimal_price - 1
                if expected_value <= 0:
                    continue
                parlays.append({
                    "bookmaker": legs[0].get("bookmaker") or book,
                    "legs": legs,
                    "decimal_odds": decimal_price,
                    "american_odds": american_odds(decimal_price),
                    "fair_probability": fair_probability,
                    "expected_value": expected_value,
                })

    return sorted(
        parlays,
        key=lambda item: item["expected_value"],
        reverse=True,
    )[:limit]
