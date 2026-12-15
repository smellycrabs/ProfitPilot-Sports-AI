"""Market-consensus bet research helpers; these are not predictive models.

Every price is compared with a leave-one-book-out consensus: the no-vig
probability for the *same* selection (same market, player or team, side and
line) averaged across the other bookmakers that offer it.
"""

from datetime import datetime, timezone
from itertools import combinations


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


def _no_vig_probabilities(outcomes):
    """Map name -> no-vig probability for one group of competing outcomes."""
    implied = {}
    for outcome in outcomes:
        try:
            price = int(outcome["price"])
            if price:
                implied[outcome["name"]] = 1 / decimal_odds(price)
        except (KeyError, TypeError, ValueError):
            continue

    total = sum(implied.values())
    if len(implied) < 2 or total <= 0:
        return {}
    return {name: probability / total for name, probability in implied.items()}


def _book_probabilities(market):
    """Return selection_key -> (outcome, no-vig probability) for one book."""
    market_key = market.get("key", "")
    groups = {}
    for outcome in market.get("outcomes", []):
        if not isinstance(outcome, dict) or "name" not in outcome:
            continue
        groups.setdefault(_pair_key(market_key, outcome), []).append(outcome)

    result = {}
    for outcomes in groups.values():
        probabilities = _no_vig_probabilities(outcomes)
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

def screen_prices(
    events,
    markets=None,
    min_ev=0.02,
    min_reference_books=2,
    now=None,
    include_started=False,
):
    """Every price whose estimated EV clears ``min_ev``, at every book.

    One selection can appear several times (once per book that beats the
    consensus). Use :func:`best_prices` for one row per selection, and pass
    this full list to :func:`suggest_parlays` so parlays can be priced at a
    single book.
    """
    wanted = set(markets) if markets else None
    candidates = []

    for event in events:
        if not include_started and has_started(event, now):
            continue

        # book_key -> {selection_key: (outcome, probability)}
        per_book = {}
        titles = {}
        for book in event.get("bookmakers", []):
            book_key = book.get("key") or book.get("title") or ""
            titles[book_key] = book.get("title") or book_key
            for market in book.get("markets", []):
                if wanted is not None and market.get("key") not in wanted:
                    continue
                per_book.setdefault(book_key, {}).update(
                    _book_probabilities(market)
                )

        for book_key, selections in per_book.items():
            for key, (outcome, _) in selections.items():
                try:
                    odds = int(outcome["price"])
                    if odds == 0:
                        continue
                except (KeyError, TypeError, ValueError):
                    continue

                peers = [
                    other[key][1]
                    for other_key, other in per_book.items()
                    if other_key != book_key and key in other
                ]
                if len(peers) < min_reference_books:
                    continue

                fair_probability = sum(peers) / len(peers)
                price = decimal_odds(odds)
                expected_value = fair_probability * price - 1
                if expected_value < min_ev:
                    continue

                market_key = key[0]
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
                    "point": _point(outcome),
                    "selection": selection_label(market_key, outcome),
                    "selection_key": key,
                    "bookmaker": titles[book_key],
                    "bookmaker_key": book_key,
                    "odds": odds,
                    "fair_probability": fair_probability,
                    "implied_probability": 1 / price,
                    "edge": fair_probability - 1 / price,
                    "expected_value": expected_value,
                    "reference_books": len(peers),
                })

    return sorted(
        candidates,
        key=lambda item: item["expected_value"],
        reverse=True,
    )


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

def suggest_parlays(candidates, max_legs=3, limit=5, per_book_candidates=8):
    """Build small parlays that could actually be placed at one sportsbook.

    * Every leg comes from the same bookmaker, at that book's own price.
    * At most one leg per game, because legs from the same game (for example
      a QB's passing yards and his team's moneyline) are correlated and
      sportsbooks price same-game parlays differently.
    * The hit chance multiplies consensus estimates, assuming independence.
    """
    by_book = {}
    for candidate in candidates:
        event_id = candidate.get("event_id")
        if event_id is None:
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
                    fair_probability *= leg["fair_probability"]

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
