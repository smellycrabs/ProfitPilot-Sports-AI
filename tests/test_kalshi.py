import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import kalshi
import value

try:
    import pandas as pd

    from model import kalshi_check
except ImportError:
    kalshi_check = None


def raw(ticker, title, bid="0.5500", ask="0.5600", result=""):
    return {"ticker": ticker, "title": title, "yes_sub_title": title.split("+")[0] + "+",
            "yes_bid_dollars": bid, "yes_ask_dollars": ask, "result": result}


MEYERS = raw("KXNFLRECYDS-26DEC27JACDAL-JACJMEYERS3-40", "Jakobi Meyers: 40+ receiving yards")
GAME = ("2026-12-27", "JAX", "DAL")


class ReadTests(unittest.TestCase):
    def test_reads_a_market(self):
        self.assertEqual(kalshi.read_market(MEYERS), {
            "ticker": MEYERS["ticker"], "game": GAME, "player": "Jakobi Meyers", "market": "ry",
            "step": 40, "bid": .55, "ask": .56, "result": ""})

    def test_teams_and_odd_tickers(self):
        read = lambda *a: kalshi.read_market(raw(*a))
        self.assertEqual(read("KXNFLREC-26OCT25LARSF-SFGKITTLE85-5", "George Kittle: 5+ receptions")["game"],
                         ("2026-10-25", "LAR", "SF"))
        self.assertEqual(read("KXNFLREC-26OCT25LASEA-SEAJSMITH-NJIGBA11-5", "Jaxon Smith-Njigba: 5+")["step"], 5)
        self.assertIsNone(read("KXNFLTDPROT-26DEC27JACDAL-JACJMEYERS3-1", "Jakobi Meyers: 1+"))
        self.assertIsNone(read("KXNFLREC-26DEC27XXXYYY-ABC-5", "Someone: 5+"))
        self.assertIsNone(read("KXNFLREC", "Nothing"))

    def test_finds_players_by_name(self):
        find = kalshi.finder([(GAME, "1", "Kenneth Walker III"), (GAME, "2", "Cameron Ward"),
                              (GAME, "3", "Josh Allen"), (GAME, "4", "Josh Allen"), (GAME, "5", "D.J. Moore")])
        self.assertEqual(find(GAME, "Kenneth Walker"), "1")
        self.assertEqual(find(GAME, "Cam Ward"), "2")                # first initial and last name
        self.assertIsNone(find(GAME, "Josh Allen"))                  # two of them
        self.assertEqual(find(GAME, "DJ Moore"), "5")
        self.assertIsNone(find(("2026-12-20", "JAX", "DAL"), "Cam Ward"))

    def test_live_prices_follow_every_page(self):
        latest = {"games": [{"id": "g", "kickoff": "2026-12-27 20:20", "away": "JAX", "home": "DAL"}],
                  "players": [{"id": "1", "name": "Jakobi Meyers", "game": "g"}]}
        wide = raw("KXNFLRECYDS-26DEC27JACDAL-JACJMEYERS3-80", "Jakobi Meyers: 80+", "0.10", "0.30")
        last = raw("KXNFLRECYDS-26DEC27JACDAL-JACJMEYERS3-50", "Jakobi Meyers: 50+", "0.42", "0.44")

        def get(path, series_ticker, cursor="", **_):
            if series_ticker != "KXNFLRECYDS":
                return {"markets": [], "cursor": ""}
            return {"markets": [last], "cursor": ""} if cursor else {"markets": [MEYERS, wide], "cursor": "x"}
        self.assertEqual(kalshi.live(latest, get), {("1", "ry"): {40: (.55, .56), 50: (.42, .44)}})


class PickTests(unittest.TestCase):
    def latest(self, **changes):
        record = {"recent": [45, 60, 41, 20, 70], "trend": 1.0, "allowed": [50, 60, 41, 45, 20, 48], "snaps": .8}
        curve = {"20": .9, "40": .66, "60": .40, "100": .1}
        return {"players": [{"id": pid, "name": pid, "pos": "WR", "team": "JAX", "game": "g", "markets": {
            "ry": {"mean": 50.0, "chance": curve, "curve": curve, "record": {**record, **changes}, "why": []}}}
            for pid in "abcdefg"]}

    def test_needs_the_model_on_its_side(self):
        prices = {("a", "ry"): {40: (.55, .56)}, ("b", "ry"): {40: (.70, .71)}, ("c", "ry"): {40: (.67, .69)}}
        rows = value.kalshi_legs(self.latest(), {"g"}, prices, .4, .8)
        self.assertEqual([row["id"] for row in rows], ["a"])
        row = rows[0]
        self.assertTrue(.555 < row["chance"] < row["model"])          # only part of the way to the model
        self.assertAlmostEqual(row["value"], row["chance"] / (.56 + .07 * .56 * .44) - 1)
        self.assertEqual(value.kalshi_legs(self.latest(), {"g"}, prices, .57, .8), [])
        self.assertEqual(value.kalshi_legs(self.latest(snaps=.3), {"g"}, prices, .4, .8), [])

    def test_no_player_is_in_two_tickets(self):
        prices = {(pid, "ry"): {40: (.55, .56)} for pid in "abcdefg"}
        found = value.kalshi_ideas(value.kalshi_legs(self.latest(), {"g"}, prices), 3, False)
        used = [leg["id"] for ticket in found for leg in ticket["legs"]]
        self.assertEqual((len(found), len(used)), (2, len(set(used))))
        self.assertAlmostEqual(found[0]["pays"], 1 / .56 ** 3)


@unittest.skipIf(kalshi_check is None, "model packages aren't installed")
class CheckTests(unittest.TestCase):
    def test_uses_the_price_from_before_kickoff(self):
        candle = lambda end, bid, ask, tail="_dollars": {
            "end_period_ts": end, "yes_bid": {"close" + tail: bid}, "yes_ask": {"close" + tail: ask}}
        candles = [candle(100, ".50", ".52"), candle(200, ".55", ".56"), candle(300, ".98", ".99")]
        self.assertEqual(kalshi_check.before_kickoff(candles, 250), (.55, .56))
        self.assertEqual(kalshi_check.before_kickoff([candle(100, ".50", ".52", "")], 250), (.50, .52))
        self.assertIsNone(kalshi_check.before_kickoff(candles, 50))
        self.assertIsNone(kalshi_check.before_kickoff([candle(100, ".20", ".60")], 250))

    def test_score_counts_one_bet_per_player_and_doubts_small_samples(self):
        rows = pd.DataFrame([{"game": f"g{i % 10}", "pid": f"p{i}", "market": "ry", "step": step, "bid": .49,
                              "ask": .51, "model": .60 + step / 1000, "hit": i % 2 == 0, "ours": i % 2 == 0,
                              "clean": True} for i in range(40) for step in (40, 50)])
        found = kalshi_check.score(rows)
        self.assertEqual((found["marks"], found["games"], found["weight"]), (80, 10, None))
        bets = found["bets"][0]
        self.assertEqual((bets["n"], bets["hit"]), (40, .5))
        self.assertLess(bets["return"], 0)                            # half won at 51 cents, plus fees


if __name__ == "__main__":
    unittest.main()
