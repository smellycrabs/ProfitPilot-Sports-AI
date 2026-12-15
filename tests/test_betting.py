import unittest

from betting import (
    american_odds,
    decimal_odds,
    recommend_moneyline_bets,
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


if __name__ == "__main__":
    unittest.main()
