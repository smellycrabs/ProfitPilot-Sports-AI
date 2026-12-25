import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

import dfs
import matchups_tab
from test_dfs import salary_csv

try:
    from model import predict, run
except ImportError:                                  # the app doesn't need LightGBM
    predict = run = None


def saved_player(name="A One", pid="1", game="g1", dk=10.0):
    return {"id": pid, "name": name, "pos": "WR", "team": "BUF", "opp": "MIA", "game": game,
            "status": "", "role": [], "dk": {"mean": dk, "sd": 7.0},
            "markets": {"rec": {"mean": 4.0, "chance": {"2": .9, "4": .55, "8": .06}, "why": []},
                        "td": {"mean": .4, "chance": {"1": .33, "2": .05}, "why": []}}}


class TabTests(unittest.TestCase):
    def test_fair_odds(self):
        self.assertEqual(matchups_tab.fair_odds(.5), "-100")
        self.assertEqual(matchups_tab.fair_odds(.8), "-400")
        self.assertEqual(matchups_tab.fair_odds(.25), "+300")

    def test_likely_picks_the_highest_mark(self):
        table = matchups_tab.likely([saved_player()], .5, {"rec", "td"})
        self.assertEqual(list(table.Result), ["4+ catches"])
        table = matchups_tab.likely([saved_player()], .3, {"td"})
        self.assertEqual(list(table.Result), ["Scores a touchdown"])
        self.assertTrue(matchups_tab.likely([saved_player()], .95, {"rec"}).empty)


class LineupTests(unittest.TestCase):
    def test_model_fills_in_and_rules_out(self):
        _, players = dfs.parse_salaries(salary_csv())
        latest = {"players": [{**saved_player("BUF WR A"), "dk": {"mean": 13.3, "sd": 8.0}}],
                  "unavailable": [{"name": "BUF RB A", "team": "BUF", "why": "Practice squad"}]}
        rain = {"BUF@MIA": {"rain": True, "wind": 20}}
        found = {p["name"]: p for p in dfs.project_players(players, [], rain, latest)}
        self.assertEqual((found["BUF WR A"]["source"], found["BUF WR A"]["projection"]),
                         ("Matchup model", 13.3))     # weather isn't counted twice
        self.assertEqual((found["BUF RB A"]["source"], found["BUF RB A"]["projection"]),
                         ("Practice squad", 0))
        self.assertEqual(found["BUF WR B"]["source"], "Season average")

    def test_cheaper_captain(self):
        _, players = dfs.parse_salaries(salary_csv(True))
        players = dfs.project_players(players, [])
        # Make one player so good he is captain in every ordinary lineup.
        star = max(players, key=lambda p: p["cpt_salary"])
        star["projection"] = 60.0
        for count in (2, 5):
            plain = dfs.optimize(players, "showdown", count=count)
            mixed = dfs.optimize(players, "showdown", count=count, cheap_captain=True)
            cost = [x["slots"][0][1]["cpt_salary"] for x in mixed]
            self.assertEqual(len(mixed), len(plain))
            self.assertLessEqual(min(cost), dfs.CHEAP_CAPTAIN * cost[0])
            self.assertEqual(len({(x["slots"][0][1]["key"], frozenset(x["keys"])) for x in mixed}), count)
            self.assertTrue(all(x["salary"] <= 50000 for x in mixed))


@unittest.skipIf(run is None, "model requirements are not installed")
class ModelTests(unittest.TestCase):
    def test_chance_matches_similar_games(self):
        rng = np.random.default_rng(0)
        means = rng.uniform(1, 9, 20000)
        results = rng.poisson(means).astype(float)
        self.assertAlmostEqual(predict.chance(means, results, 4.0, 3), .762, delta=.03)
        ladder = [predict.chance(means, results, 4.0, step) for step in range(1, 9)]
        self.assertEqual(ladder, sorted(ladder, reverse=True))

    def test_history_freezes_and_grades(self):
        with tempfile.TemporaryDirectory() as folder:
            games = [{"id": "g1", "week": 16}, {"id": "g2", "week": 16}]
            first = {"season": 2026, "made": "early", "games": games, "players": [
                saved_player(), saved_player("B Two", "2", "g2"), saved_player("C Three", "3")]}
            run.save_history(folder, first)
            # g1 has kicked off, so only g2 is predicted again.
            run.save_history(folder, {**first, "made": "late", "games": games[1:],
                                      "players": [saved_player("B Two", "2", "g2", 14.0)]})
            saved = json.load(open(os.path.join(folder, "history", "2026_16.json")))["games"]
            self.assertEqual((saved["g1"]["made"], saved["g2"]["made"]), ("early", "late"))
            history = pd.DataFrame([{"game_id": "g1", "pid": "1", "dk": 16.0, "rec": 5.0, "td": 1.0}])
            graded = run.grade(folder, history)
            self.assertEqual((graded["graded_games"], graded["did_not_play"]), (1, 1))
            self.assertEqual(graded["biggest_misses"][0]["got"], 16.0)
            self.assertEqual(graded["positions"][0]["typical_miss"], 6.0)
            self.assertEqual(sum(row["n"] for row in graded["chances"]), 2)


if __name__ == "__main__":
    unittest.main()
