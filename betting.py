"""Market-consensus bet research helpers; these are not predictive models."""

from itertools import combinations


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


def _no_vig_probabilities(outcomes):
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


def recommend_moneyline_bets(events, min_ev=0.02, min_reference_books=2):
    """Find positive-EV NFL moneyline prices versus a leave-one-book-out consensus.

    The probability estimate is the mean of peers' no-vig probabilities. The
    book offering a candidate price is excluded from that estimate.
    """
    recommendations = []

    for event in events:
        event_books = []
        for book in event.get("bookmakers", []):
            market = next(
                (
                    item
                    for item in book.get("markets", [])
                    if item.get("key") == "h2h"
                ),
                None,
            )
            if market is None:
                continue

            fair_probabilities = _no_vig_probabilities(
                market.get("outcomes", [])
            )
            if fair_probabilities:
                event_books.append((book, market, fair_probabilities))

        for book, market, _ in event_books:
            book_key = book.get("key") or book.get("title") or ""
            for outcome in market.get("outcomes", []):
                try:
                    selection = outcome["name"]
                    odds = int(outcome["price"])
                    if odds == 0:
                        continue
                    market_probability = [
                        probabilities[selection]
                        for other_book, _, probabilities in event_books
                        if (other_book.get("key") or other_book.get("title") or "")
                        != book_key
                        and selection in probabilities
                    ]
                except (KeyError, TypeError, ValueError):
                    continue

                if len(market_probability) < min_reference_books:
                    continue

                fair_probability = sum(market_probability) / len(market_probability)
                expected_value = (
                    fair_probability * decimal_odds(odds) - 1
                )
                if expected_value < min_ev:
                    continue

                recommendations.append({
                    "event_id": event.get("id"),
                    "event": (
                        f'{event.get("away_team", "Away")} @ '
                        f'{event.get("home_team", "Home")}'
                    ),
                    "commence_time": event.get("commence_time"),
                    "selection": selection,
                    "bookmaker": book.get("title") or book_key,
                    "odds": odds,
                    "fair_probability": fair_probability,
                    "implied_probability": 1 / decimal_odds(odds),
                    "edge": fair_probability - 1 / decimal_odds(odds),
                    "expected_value": expected_value,
                })

    best_prices = {}
    for recommendation in recommendations:
        key = (recommendation["event_id"], recommendation["selection"])
        current = best_prices.get(key)
        if current is None or recommendation["expected_value"] > current["expected_value"]:
            best_prices[key] = recommendation

    return sorted(
        best_prices.values(),
        key=lambda item: item["expected_value"],
        reverse=True,
    )


def suggest_parlays(recommendations, max_legs=3, limit=5):
    """Build small parlays from distinct games, assuming leg independence."""
    best_by_event = {}
    for recommendation in recommendations:
        event_id = recommendation.get("event_id")
        if event_id is None:
            continue
        current = best_by_event.get(event_id)
        if current is None or recommendation["expected_value"] > current["expected_value"]:
            best_by_event[event_id] = recommendation

    candidates = sorted(
        best_by_event.values(),
        key=lambda item: item["expected_value"],
        reverse=True,
    )[:8]
    parlays = []

    for leg_count in range(2, min(max_legs, len(candidates)) + 1):
        for legs in combinations(candidates, leg_count):
            decimal_price = 1.0
            fair_probability = 1.0
            for leg in legs:
                decimal_price *= decimal_odds(leg["odds"])
                fair_probability *= leg["fair_probability"]

            expected_value = fair_probability * decimal_price - 1
            if expected_value <= 0:
                continue
            parlays.append({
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
