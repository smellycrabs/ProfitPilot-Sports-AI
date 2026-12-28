import json
import os
import sys
import tempfile
import unittest
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import value
from betting import decimal_odds
from model import predict, prices, run


def player(name, pos, team, game, **markets):
    return {"id": name, "name": name, "pos": pos, "team": team, "opp": "", "game": game,
            "status": "", "role": [], "markets": {
                m: {"mean": 5, "chance": c, "why": []} for m, c in markets.items()}}


LATEST = {
    "season": 2030, "made": "2030-12-27 09:00",
    "games": [{"id": "g1", "week": 16, "away": "BUF", "home": "MIA", "kickoff": "2030-12-27 13:00"},
              {"id": "g2", "week": 16, "away": "LA", "home": "SEA", "kickoff": "2030-12-28 16:30"}],
    "players": [
        player("Slot Guy", "WR", "BUF", "g1", rec={"3": .8, "4": .65, "5": .5, "6": .35}, td={"1": .3}),
        player("Big Arm", "QB", "BUF", "g1", py={"200": .7, "225": .55, "250": .4}),
        player("Lead Back", "RB", "LA", "g2", rec={"2": .7, "3": .5, "4": .3}, td={"1": .5})],
    "unavailable": []}


def event(away, home, books, start="2030-12-27T18:00:00Z"):
    return {"id": away + home, "away_team": away, "home_team": home, "commence_time": start,
            "bookmakers": [{"key": key, "title": key, "markets": markets}
                           for key, markets in books.items()]}


def over_under(market, who, line, over, under, **extra):
    return {"key": market, **extra, "outcomes": [
        {"name": "Over", "description": who, "point": line, "price": over},
        {"name": "Under", "description": who, "point": line, "price": under}]}


def bills(**books):
    return event("Buffalo Bills", "Miami Dolphins", books)


def catches(line=4.5, over=-110, under=-110, **extra):
    return [over_under("player_receptions", "Slot Guy", line, over, under, **extra)]


class PickTests(unittest.TestCase):
    def test_model_chance_reads_between_marks_and_refuses_beyond_them(self):
        item = {"chance": {"200": .7, "225": .5}}
        self.assertAlmostEqual(value.model_chance(item, "py", 199.5), .7)
        self.assertAlmostEqual(value.model_chance(item, "py", 212.5), .596, places=3)
        self.assertIsNone(value.model_chance(item, "py", 260.5))

    def test_books_lead_and_model_nudges(self):
        rows = value.picks([bills(a=catches(), b=catches(), c=catches(over=120, under=-150))], LATEST)
        best = rows[0]
        self.assertEqual((best["book"], best["odds"]), ("c", 120))
        self.assertAlmostEqual(best["books"], .5)       # c's own price isn't in its consensus
        self.assertAlmostEqual(best["chance"], .5)      # the model says .5 too
        self.assertAlmostEqual(best["value"], .1)
        model_likes = value.picks([bills(a=catches(3.5), b=catches(3.5), c=catches(3.5))], LATEST)[0]
        self.assertTrue(.5 < model_likes["chance"] < .56)   # books .50, model .65

    def test_other_lines_are_moved_before_comparing(self):
        rows = value.picks([bills(a=catches(3.5, -186, 150), b=catches(3.5, -186, 150),
                                  c=catches(4.5, 100, -120))], LATEST)
        mine = next(r for r in rows if r["book"] == "c")
        self.assertTrue(.45 < mine["books"] < .5)        # 63% to beat 3.5 is about 48% to beat 4.5

    def test_needs_other_books_and_skips_stale_started_and_unknown(self):
        self.assertEqual(value.picks([bills(a=catches(), b=catches())], LATEST), [])
        fresh, old = "2030-12-27T15:00:00Z", "2030-12-27T12:00:00Z"
        rows = value.picks([bills(a=catches(last_update=fresh), b=catches(last_update=fresh),
                                  c=catches(last_update=fresh), d=catches(over=300, last_update=old))],
                           LATEST)
        self.assertNotIn("d", {r["book"] for r in rows})
        started = event("Buffalo Bills", "Miami Dolphins", dict.fromkeys("abc", catches()),
                        "2020-01-01T00:00:00Z")
        self.assertEqual(value.picks([started], LATEST), [])

    def test_wide_disagreement_is_capped_and_flagged(self):
        long_shot = catches(4.5, 500, -900)
        row = value.picks([bills(a=long_shot, b=long_shot, c=long_shot)], LATEST)[0]
        self.assertTrue(row["far_apart"])
        self.assertLess(row["chance"], row["books"] + .05)
        self.assertEqual(value.parlays([row], 2), [])

    def test_unders_mirror_overs(self):
        rows = value.picks([bills(**dict.fromkeys("abc", catches()))], LATEST, unders=True)
        sides = {r["side"]: r for r in rows if r["book"] == "a"}
        self.assertAlmostEqual(sides["over"]["chance"] + sides["under"]["chance"], 1)


def leg(who, market="rec", pos="WR", team="BUF", game="g1", chance=.5, odds=120, book="a",
        side="over"):
    return {"id": who, "player": who, "market": market, "pos": pos, "team": team, "game": game,
            "chance": chance, "odds": odds, "book": book, "side": side, "far_apart": False,
            "value": chance * decimal_odds(odds) - 1}


class ParlayTests(unittest.TestCase):
    def test_links_raise_and_lower_the_joint_chance(self):
        qb = leg("q", "py", "QB")
        self.assertGreater(value.joint_chance([qb, leg("w", "ry")]), .28)
        self.assertLess(value.joint_chance([qb, leg("w", "ry", side="under")]), .22)
        self.assertAlmostEqual(value.joint_chance([qb, leg("w", "ry", game="g2")]), .25)

    def test_reaches_payout_from_one_book_with_one_leg_per_game(self):
        rows = [leg("a1", game="g1"), leg("a2", game="g2", team="LA"), leg("a3", game="g3", team="KC"),
                leg("a4", game="g3", team="KC", chance=.55), leg("b1", game="g4", book="b")]
        found = value.parlays(rows, 10)
        self.assertEqual(len(found[0]["legs"]), 3)
        self.assertGreaterEqual(found[0]["decimal"], 10)
        self.assertIn("a4", {l["id"] for l in found[0]["legs"]})
        self.assertTrue(all(not p["same_game"] and p["book"] == "a" for p in found))

    def test_touchdown_and_same_game_options(self):
        rows = [leg("w"), leg("q", "py", "QB"), leg("t", "td", "RB", chance=.4, odds=130)]
        self.assertEqual(value.parlays(rows, 3), [])
        found = value.parlays(rows, 3, touchdown=True, same_game=True)
        self.assertTrue(found and all("t" in {l["id"] for l in p["legs"]} for p in found))
        self.assertTrue(found[0]["same_game"])

    def test_overpriced_legs_are_left_out(self):
        self.assertEqual(value.parlays([leg("x", chance=.3), leg("y", game="g2")], 2), [])


class PriceTests(unittest.TestCase):
    def fake(self, left=400):
        calls = []

        def get(path, **params):
            calls.append(path)
            events = [bills(**dict.fromkeys("ab", catches()), c=catches(over=125, under=-155)),
                      event("Los Angeles Rams", "Seattle Seahawks", {}, "2030-12-28T21:30:00Z")]
            return (events if path == "/events" else events[0]), left
        return get, calls

    def test_saves_only_games_about_to_start_and_keeps_a_reserve(self):
        now = datetime(2030, 12, 27, 11, 40)
        get, calls = self.fake()
        saved = prices.collect(LATEST, now, get=get)
        self.assertEqual(list(saved), ["g1"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(saved["g1"]["picks"][0]["odds"], 125)
        self.assertNotIn("book", json.dumps(saved["g1"]["picks"]))
        self.assertEqual(prices.collect(LATEST, now, done={"g1"}, get=get), {})
        self.assertEqual(prices.collect(LATEST, now, get=self.fake(204)[0]), {})

    def test_measured_weight_needs_enough_lines(self):
        lines = [("rec", .5, .7, i % 10 < 7) for i in range(prices.ENOUGH)]
        self.assertGreater(prices.grade(lines, [])["weight"], .9)
        self.assertIsNone(prices.grade(lines[:50], [])["weight"])
        out = prices.grade([], [(150, .45, True), (-110, .55, False)])
        self.assertEqual((out["won"], out["profit"]), (1, .5))

    def test_saved_prices_survive_a_newer_prediction_and_get_graded(self):
        import pandas as pd
        saved = {"lines": [{"id": "Slot Guy", "market": "rec", "line": 4.5, "books": .5, "model": .5},
                           {"id": "Slot Guy", "market": "td", "line": None, "books": .3, "model": .3},
                           {"id": "Sat Out", "market": "rec", "line": 1.5, "books": .5, "model": .5}],
                 "picks": [{"id": "Slot Guy", "player": "Slot Guy", "bet": "", "market": "rec",
                            "line": 4.5, "odds": 125, "chance": .5}]}
        with tempfile.TemporaryDirectory() as folder:
            run.save_history(folder, LATEST, {"g1": saved})
            run.save_history(folder, LATEST)
            self.assertEqual(run.saved_prices(folder, LATEST), {"g1"})
            result = pd.DataFrame([{"game_id": "g1", "pid": "Slot Guy", "rec": 5, "td": 0, "dk": 9}])
            graded = run.grade(folder, result)["prices"]
        self.assertEqual((graded["lines"], graded["won"], graded["profit"]), (2, 1, 1.25))
        self.assertEqual({m["market"]: m["hit"] for m in graded["markets"]}, {"rec": 1, "td": 0})

    def test_unusual_seasons_are_levelled(self):
        import pandas as pd
        tested = pd.DataFrame({"season": [1, 1, 2, 2], "mean": [200.] * 4, "py": [210., 230, 180, 180]})
        _, results = predict.past_results(tested, "py")
        self.assertAlmostEqual(results[:2].mean(), results[2:].mean())


class IdeaTests(unittest.TestCase):
    def latest(self):
        def player(pid, chance, usual, td, **more):
            return {"id": pid, "name": pid, "pos": "WR", "team": "BUF", "game": "g1", "markets": {
                "rec": {"mean": 5.0, "chance": {"3": .9, "4": chance, "6": .3},
                        "usual": {"3": .8, "4": usual, "6": .2}, "why": ["x"],
                        "record": {"recent": [4, 5, 2, 6, 4], "trend": 1.0, "allowed": [5, 3, 6, 4, 8, 2]}},
                "td": {"mean": .4, "chance": {"1": td}, "why": []}}, **more}
        return {"players": [player("a", .68, .40, .30), player("b", .70, .69, .50),
                            player("c", .66, .55, .20), player("d", .67, .30, .60, plays=.7),
                            player("e", .69, .60, .10), player("f", .95, .10, .10)]}

    def test_best_matchups_come_first(self):
        found = value.ideas(self.latest(), ["g1"], 3, True)
        self.assertEqual([leg["id"] for leg in found[0]["legs"]], ["b", "a", "c"])   # scorer, then help
        self.assertEqual([leg["bet"] for leg in found[0]["legs"]][:2], ["Anytime touchdown", "4+ catches"])
        self.assertAlmostEqual(found[0]["chance"], .50 * .68 * .66, delta=.02)
        used = [(leg["id"], leg["market"]) for idea in found for leg in idea["legs"]]
        self.assertEqual(len(used), len(set(used)))
        self.assertNotIn("d", {pid for pid, _ in used})                              # might not play

    def test_warning_signs_rule_a_bet_out(self):
        item = self.latest()["players"][0]["markets"]["rec"]
        self.assertEqual(value.record(item, "4"),
                         {"hits": 4, "games": 5, "allowed": 4, "faced": 6, "trend": 1.0, "snaps": None})
        self.assertEqual(value.warnings(item, "4"), [])
        for change in ({"recent": [4, 5, 2, 3, 1]}, {"trend": .7}, {"snaps": .3}, {"allowed": [1, 2, 3, 3, 9, 2]}):
            latest = self.latest()
            latest["players"][0]["markets"]["rec"]["record"].update(change)
            self.assertEqual(len(value.warnings(latest["players"][0]["markets"]["rec"], "4")), 1)
            legs, _ = value.matchup_legs(latest, {"g1"})
            self.assertNotIn("a", {leg["id"] for leg in legs})
        self.assertTrue(value.warnings({"chance": {}}, "4"))

    def test_ideas_need_enough_legs(self):
        self.assertEqual(value.ideas(self.latest(), ["g2"], 2, True), [])
        self.assertEqual(value.ideas(self.latest(), ["g1"], 5, False), [])
        self.assertEqual(len(value.ideas(self.latest(), ["g1"], 4, False)), 1)


if __name__ == "__main__":
    unittest.main()
