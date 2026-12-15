import unittest

from datetime import datetime, timezone

from betting import (
    american_odds,
    decimal_odds,
    merge_event_markets,
    recommend_bets,
    recommend_moneyline_bets,
    screen_prices,
    suggest_parlays,
)


def event(event_id, prices):
    """Build an Odds API-shaped event from book -> outcome -> American odds."""
    return {
        "id": event_id,
        "away_team": "Away",
        "home_team": "Home",
        "bookmakers": [
            {
                "key": book,
                "title": book,
                "markets": [{
                    "key": "h2h",
                    "outcomes": [
                        {"name": selection, "price": odds}
                        for selection, odds in outcomes.items()
                    ],
                }],
            }
            for book, outcomes in prices.items()
        ],
    }


class BettingMathTests(unittest.TestCase):
    def test_american_decimal_conversions(self):
        self.assertEqual(decimal_odds(-110), 1 + 100 / 110)
        self.assertEqual(decimal_odds(150), 2.5)
        self.assertEqual(american_odds(2.5), 150)
        self.assertEqual(american_odds(1.5), -200)

    def test_zero_american_odds_are_rejected(self):
        with self.assertRaises(ValueError):
            decimal_odds(0)

    def test_recommendation_excludes_offering_book_from_consensus(self):
        games = [event("game-1", {
            "ValueBook": {"Away": 110, "Home": -130},
            "ReferenceA": {"Away": -110, "Home": -110},
            "ReferenceB": {"Away": -110, "Home": -110},
        })]

        recommendations = recommend_moneyline_bets(
            games,
            min_ev=0.02,
            min_reference_books=2,
        )

        self.assertEqual(len(recommendations), 1)
        pick = recommendations[0]
        self.assertEqual(pick["selection"], "Away")
        self.assertEqual(pick["bookmaker"], "ValueBook")
        self.assertAlmostEqual(pick["fair_probability"], 0.5)
        self.assertGreater(pick["expected_value"], 0.04)

    def test_recommendation_requires_enough_other_books(self):
        games = [event("game-1", {
            "ValueBook": {"Away": 110, "Home": -130},
            "ReferenceA": {"Away": -110, "Home": -110},
        })]
        self.assertEqual(
            recommend_moneyline_bets(games, min_reference_books=2),
            [],
        )

    def test_parlays_do_not_reuse_same_game(self):
        picks = [
            {
                "event_id": "game-1",
                "selection": "Away",
                "odds": 110,
                "fair_probability": 0.5,
                "expected_value": 0.05,
            },
            {
                "event_id": "game-1",
                "selection": "Home",
                "odds": 120,
                "fair_probability": 0.5,
                "expected_value": 0.04,
            },
            {
                "event_id": "game-2",
                "selection": "Away",
                "odds": 110,
                "fair_probability": 0.5,
                "expected_value": 0.05,
            },
        ]

        parlays = suggest_parlays(picks)
        self.assertEqual(len(parlays), 1)
        self.assertEqual(len(parlays[0]["legs"]), 2)
        self.assertEqual(
            {leg["event_id"] for leg in parlays[0]["legs"]},
            {"game-1", "game-2"},
        )
        self.assertEqual(parlays[0]["american_odds"], 341)


def market_event(event_id, market_key, books, commence_time=None):
    """Build an event from book -> list of outcome dicts for one market."""
    data = {
        "id": event_id,
        "away_team": "Away",
        "home_team": "Home",
        "bookmakers": [
            {
                "key": book,
                "title": book,
                "markets": [{"key": market_key, "outcomes": outcomes}],
            }
            for book, outcomes in books.items()
        ],
    }
    if commence_time:
        data["commence_time"] = commence_time
    return data


def over_under(player, line, over, under):
    return [
        {"name": "Over", "description": player, "point": line, "price": over},
        {"name": "Under", "description": player, "point": line, "price": under},
    ]


class MarketScreeningTests(unittest.TestCase):
    def test_player_prop_matches_player_and_line(self):
        games = [market_event("g1", "player_reception_yds", {
            "ValueBook": over_under("Receiver One", 64.5, 120, -150),
            "RefA": over_under("Receiver One", 64.5, -110, -110),
            "RefB": over_under("Receiver One", 64.5, -110, -110),
            # Same player at a different line must not join the consensus.
            "RefC": over_under("Receiver One", 70.5, 150, -190),
        })]

        picks = recommend_bets(
            games, markets=["player_reception_yds"], min_ev=0.05
        )

        self.assertEqual(len(picks), 1)
        pick = picks[0]
        self.assertEqual(pick["bookmaker"], "ValueBook")
        self.assertEqual(pick["bet_type"], "Player prop")
        self.assertEqual(pick["description"], "Receiver One")
        self.assertEqual(pick["point"], 64.5)
        self.assertEqual(pick["reference_books"], 2)
        self.assertIn("Receiver One Over 64.5", pick["selection"])

    def test_spread_sides_pair_by_line(self):
        def spread(away_line, away_price, home_price):
            return [
                {"name": "Away", "point": away_line, "price": away_price},
                {"name": "Home", "point": -away_line, "price": home_price},
            ]

        games = [market_event("g1", "spreads", {
            "ValueBook": spread(3.5, 115, -140),
            "RefA": spread(3.5, -110, -110),
            "RefB": spread(3.5, -110, -110),
            "RefC": spread(2.5, -130, 110),
        })]

        picks = recommend_bets(games, markets=["spreads"])
        self.assertEqual(len(picks), 1)
        self.assertEqual(picks[0]["selection"], "Away +3.5 (Spread)")
        self.assertEqual(picks[0]["reference_books"], 2)

    def test_one_sided_prop_is_skipped(self):
        yes_only = [{"name": "Yes", "description": "Back One", "price": 200}]
        games = [market_event("g1", "player_anytime_td", {
            "A": yes_only, "B": yes_only, "C": yes_only,
        })]
        self.assertEqual(recommend_bets(games), [])

    def test_started_games_are_skipped(self):
        books = {
            "ValueBook": over_under("QB", 250.5, 120, -150),
            "RefA": over_under("QB", 250.5, -110, -110),
            "RefB": over_under("QB", 250.5, -110, -110),
        }
        now = datetime(2026, 12, 14, 20, 0, tzinfo=timezone.utc)
        live = market_event("live", "player_pass_yds", books, "2026-12-14T18:00:00Z")
        later = market_event("later", "player_pass_yds", books, "2026-12-14T21:00:00Z")

        picks = recommend_bets([live, later], now=now)
        self.assertEqual({pick["event_id"] for pick in picks}, {"later"})

    def test_parlays_only_combine_legs_from_one_book(self):
        games = [
            event("g1", {
                "BookA": {"Away": 120, "Home": -140},
                "BookB": {"Away": -110, "Home": -110},
                "R1": {"Away": -110, "Home": -110},
                "R2": {"Away": -110, "Home": -110},
            }),
            event("g2", {
                "BookA": {"Away": -110, "Home": -110},
                "BookB": {"Away": 120, "Home": -140},
                "R1": {"Away": -110, "Home": -110},
                "R2": {"Away": -110, "Home": -110},
            }),
        ]
        candidates = screen_prices(games, markets=["h2h"])
        # Each game's value is at a different book, so no placeable parlay.
        self.assertEqual(suggest_parlays(candidates), [])

        games[1]["bookmakers"][0]["markets"][0]["outcomes"][0]["price"] = 120
        parlays = suggest_parlays(screen_prices(games, markets=["h2h"]))
        self.assertTrue(parlays)
        for parlay in parlays:
            books = {leg["bookmaker"] for leg in parlay["legs"]}
            self.assertEqual(books, {parlay["bookmaker"]})

    def test_merge_event_markets_joins_lines_and_props(self):
        lines = event("g1", {"BookA": {"Away": 120, "Home": -140}})
        props = market_event("g1", "player_pass_yds", {
            "BookA": over_under("QB", 250.5, -110, -110),
            "BookB": over_under("QB", 250.5, -110, -110),
        })

        merged = merge_event_markets([lines, props])

        self.assertEqual(len(merged), 1)
        books = {book["key"]: book for book in merged[0]["bookmakers"]}
        self.assertEqual(
            [m["key"] for m in books["BookA"]["markets"]],
            ["h2h", "player_pass_yds"],
        )
        self.assertEqual(
            [m["key"] for m in books["BookB"]["markets"]],
            ["player_pass_yds"],
        )


if __name__ == "__main__":
    unittest.main()
