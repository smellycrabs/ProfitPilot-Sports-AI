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
    from model import data, predict, run
    from model.record import Records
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
class InjuryTests(unittest.TestCase):
    def output(self):
        def item(mean):
            return {"mean": mean, "chance": {"40": .5}, "why": ["x"]}
        return {"players": [
            {"id": "starter", "name": "Starter", "team": "CIN", "markets": {"ruy": item(60)},
             "dk": {"mean": 15, "sd": 8}},
            {"id": "backup", "name": "Backup", "team": "CIN", "markets": {"ruy": item(28)},
             "dk": {"mean": 7, "sd": 6}, "without": {
                 "starter": {"ruy": {"mean": 55, "chance": {"40": .7}}, "dk": {"mean": 13, "sd": 7}},
                 "other": {"ruy": {"mean": 31, "chance": {"40": .52}}}}},
            {"id": "rival", "name": "Rival", "team": "IND", "markets": {"ruy": item(50)}}],
            "unavailable": []}

    def test_ruling_a_player_out_moves_his_work(self):
        original = self.output()
        changed = matchups_tab.without(original, ["starter", "other"])
        self.assertEqual([p["id"] for p in changed["players"]], ["backup", "rival"])
        backup = changed["players"][0]
        self.assertEqual((backup["markets"]["ruy"]["mean"], backup["dk"]["mean"]), (55, 13))
        self.assertEqual(changed["unavailable"][0]["why"], "Ruled out")
        self.assertEqual(original, self.output())            # the cached copy is untouched
        self.assertIs(matchups_tab.without(original, []), original)

    def test_only_real_changes_are_saved(self):
        players = {"b": {"markets": {"ruy": {"mean": 28}, "rec": {"mean": 2.0}}, "dk": {"mean": 7}}}
        run.add_changes(players, {("s", "b"): {
            "ruy": {"mean": 55}, "rec": {"mean": 2.05}, "td": {"mean": .5}, "dk": {"mean": 7.1}}})
        self.assertEqual(set(players["b"]["without"]["s"]), {"ruy", "td"})

    def test_play_chances_follow_practice(self):
        raw = {"injuries": pd.DataFrame({
            "gsis_id": ["a", "b", "c", "a"], "team": "CIN", "week": [16, 16, 16, 15],
            "practice_status": ["Full Participation in Practice", None,
                                "Did Not Participate In Practice", "Limited Participation in Practice"]})}
        status = {"a": "Questionable", "b": "Questionable", "c": "Out"}
        self.assertEqual(data.play_chances(raw, status, {"CIN": 16}), {"a": .87, "b": .70})

    def test_depth_chart_names_the_starter(self):
        depth = pd.DataFrame([
            ("2026-12-20", "ATL", "old", "QB", 1), ("2026-12-27", "ATL", "new", "QB", 1),
            ("2026-12-27", "ATL", "old", "QB", 2), ("2026-12-27", "NO", "hurt", "QB", 1),
            ("2026-12-27", "NO", "next", "QB", 2), ("2026-12-27", "NO", "back", "RB", 1)],
            columns=["dt", "team", "gsis_id", "pos_abb", "pos_rank"])
        self.assertEqual(data.named_starters(depth, {"hurt"}), {"ATL": "new", "NO": "next"})
        self.assertEqual(data.named_starters(pd.DataFrame(), set()), {})

    def test_high_passing_signal_is_only_for_big_favorites(self):
        rows = pd.DataFrame({"favoured_by": [9.5, 3.0, 9.5]})
        predict._set_base(rows, np.array([300.0, 300.0, 240.0]), "py")
        self.assertAlmostEqual(rows.easy_win[0], 35 / 300)
        self.assertEqual(list(rows.easy_win[1:]), [0, 0])


class ModelTests(unittest.TestCase):
    def test_chance_matches_similar_games(self):
        rng = np.random.default_rng(0)
        means = rng.uniform(1, 9, 20000)
        results = rng.poisson(means).astype(float)
        self.assertAlmostEqual(predict.chance(means, results, 4.0, 3), .762, delta=.03)
        ladder = [predict.chance(means, results, 4.0, step) for step in range(1, 9)]
        self.assertEqual(ladder, sorted(ladder, reverse=True))

    def test_records_look_back_at_the_same_spot(self):
        rows = pd.DataFrame([
            {"season": 2026, "week": week, "game_id": f"g{week}", "team": "BUF", "pid": pid, "opp": "MIA",
             "pos": "WR", "rec": np.nan if week == 8 else rec, "ry": 0.0, "ruy": 0.0, "py": 0.0, "td": 0.0,
             "tgt": tgt, "car": 0.0, "att": 0.0, "tgt_share_now": tgt / 10, "car_share_now": 0.0}
            for week in range(1, 9) for pid, rec, tgt in (("first", week, 8), ("second", 1, 2))])
        records, ahead = Records(rows), rows[rows.week == 8].set_index("pid", drop=False)
        self.assertEqual(records(ahead.loc["first"], "rec"),
                         {"recent": [3, 4, 5, 6, 7], "trend": 1.0, "allowed": [1, 2, 3, 4, 5, 6, 7], "snaps": None})
        self.assertEqual(records(ahead.loc["second"], "rec")["allowed"], [1] * 7)
        early = rows[(rows.week == 4) & (rows.pid == "first")].iloc[0]
        self.assertIsNone(records(early, "rec"))                  # too few games

    def test_parlays_are_saved_and_graded(self):
        def player(pid, chance):
            item = {"mean": 5.0, "chance": {"4": chance}, "usual": {"4": .5}, "why": [],
                    "record": {"recent": [5, 5, 5, 5, 5], "trend": 1.0, "allowed": [5, 5, 5, 5, 5]}}
            return {**saved_player(pid, pid), "markets": {
                "rec": item, "td": {"mean": .4, "chance": {"1": chance - .3}, "why": []}}}
        with tempfile.TemporaryDirectory() as folder:
            run.save_history(folder, {"season": 2026, "made": "now", "games": [{"id": "g1", "week": 16}],
                                      "players": [player("a", .75), player("b", .70), player("c", .65)]})
            saved = json.load(open(os.path.join(folder, "history", "2026_16.json")))["games"]["g1"]
            self.assertEqual([len(p["legs"]) for p in saved["parlays"]], [2, 3])
            self.assertNotIn("usual", saved["players"][0]["markets"]["rec"])
            rows = [{"game_id": "g1", "pid": pid, "dk": 9.0, "rec": rec, "td": td}
                    for pid, rec, td in (("a", 1.0, 1.0), ("b", 4.0, 0.0), ("c", 3.0, 0.0))]
            sizes = run.grade(folder, pd.DataFrame(rows))["parlays"]["sizes"]
            self.assertEqual([(row["legs"], row["n"], row["hit"]) for row in sizes], [(2, 1, 1), (3, 1, 0)])
            # Someone sat out, so his parlay is void.
            sizes = run.grade(folder, pd.DataFrame(rows[:2])).get("parlays", {}).get("sizes", [])
            self.assertEqual([row["legs"] for row in sizes], [2])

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
