import csv
import io
import random
import unittest
from datetime import datetime

import dfs
import weather

GAMES = [("BUF", "MIA", "12/27/2026 01:00PM ET"), ("KC", "DEN", "12/27/2026 04:25PM ET"),
         ("DAL", "PHI", "12/27/2026 08:20PM ET")]
HEADER = ["Position", "Name + ID", "Name", "ID", "Roster Position", "Salary",
          "Game Info", "TeamAbbrev", "AvgPointsPerGame"]


def salary_csv(showdown=False):
    rng, out, dk_id = random.Random(1), io.StringIO(), 1000
    writer = csv.writer(out)
    writer.writerow(HEADER)
    for away, home, when in GAMES[:1] if showdown else GAMES:
        for team in (away, home):
            for position, number in (("QB", 2), ("RB", 3), ("WR", 5), ("TE", 2),
                                     ("DST", 1)) + ((("K", 1),) if showdown else ()):
                for n in range(number):
                    average = round(rng.uniform(4, 22) / (n + 1), 1)
                    salary = 100 * round(25 + average * 2.4)
                    name = f"{team} {position} {'ABCDE'[n]}"
                    for slot, times in ((("CPT", 1.5), ("FLEX", 1)) if showdown
                                        else ((position, 1),)):
                        dk_id += 1
                        writer.writerow([position, f"{name} ({dk_id})", name, dk_id, slot,
                                         int(salary * times), f"{away}@{home} {when}",
                                         team, average])
    return out.getvalue()


def event(props=(), total=48.0, home_spread=-3.0):
    markets = {}
    for player, market, line, over, under in props:
        outcomes = markets.setdefault(market, [])
        if market == "player_anytime_td":
            outcomes.append({"name": "Yes", "description": player, "price": over})
        else:
            outcomes += [{"name": "Over", "description": player, "point": line, "price": over},
                         {"name": "Under", "description": player, "point": line, "price": under}]
    markets["spreads"] = [{"name": "Miami Dolphins", "point": home_spread, "price": -110},
                          {"name": "Buffalo Bills", "point": -home_spread, "price": -110}]
    markets["totals"] = [{"name": n, "point": total, "price": -110} for n in ("Over", "Under")]
    return {"id": "e", "away_team": "Buffalo Bills", "home_team": "Miami Dolphins",
            "bookmakers": [{"key": "dk", "title": "dk", "markets": [
                {"key": k, "outcomes": v} for k, v in markets.items()]}]}


class ParseTests(unittest.TestCase):
    def test_classic_and_showdown(self):
        mode, players = dfs.parse_salaries(salary_csv().encode("utf-8-sig"))
        self.assertEqual((mode, len(players)), ("classic", 78))
        self.assertEqual(players[0]["opponent"], "MIA")
        mode, players = dfs.parse_salaries(salary_csv(True))
        self.assertEqual((mode, len(players)), ("showdown", 28))
        self.assertTrue(all(p["cpt_id"] and p["cpt_id"] != p["id"] for p in players))

    def test_entries_template_offset(self):
        rows = list(csv.reader(io.StringIO(salary_csv())))
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["Entry ID", "Contest Name", "QB"])
        writer.writerows([[""] * 5 + row for row in rows])
        self.assertEqual(len(dfs.parse_salaries(out.getvalue())[1]), 78)

    def test_rejects_other_files(self):
        with self.assertRaises(ValueError):
            dfs.parse_salaries("a,b\n1,2\n")

    def test_names(self):
        self.assertEqual(dfs.normalize_name("Marvin Harrison Jr."), dfs.normalize_name("Marvin Harrison"))
        self.assertEqual(dfs.normalize_name("Ja'Marr Chase"), "jamarrchase")
        self.assertEqual(dfs.normalize_name("A.J. Brown"), dfs.normalize_name("AJ Brown"))


class ProjectionTests(unittest.TestCase):
    def test_distribution_inverts(self):
        mean = dfs._gamma_mean(60.5, 0.55, 0.67)
        shape = 1 / 0.67 ** 2
        self.assertAlmostEqual(dfs.gamma.sf(60.5, shape, scale=mean / shape), 0.55, 6)
        self.assertAlmostEqual(dfs.poisson.sf(1, dfs._poisson_mean(1.5, 0.6)), 0.6, 6)

    def test_receiver_points(self):
        points = dfs.points_from_props("WR", {
            "player_reception_yds": [(70.5, 0.5)], "player_receptions": [(5.5, 0.5)],
            "player_anytime_td": [(None, 0.40)]})
        # ~8 yards pts + ~5.7 catches + 3.1 TD + ~0.7 bonus
        self.assertTrue(16.5 < points < 18.5, points)

    def test_sources(self):
        _, players = dfs.parse_salaries(salary_csv(True))
        projected = {p["name"]: p for p in dfs.project_players(players, [event([
            ("BUF WR A", "player_reception_yds", 60.5, -110, -110),
            ("BUF RB A", "player_rush_yds", 60.5, -110, -110),
            ("BUF WR A", "player_anytime_td", None, 150, None)])])}
        self.assertEqual(projected["BUF WR A"]["source"], "Props")
        self.assertEqual(projected["BUF WR B"]["projection"], 0)
        # Passing yards weren't scanned, so quarterbacks aren't ruled out.
        self.assertEqual(projected["BUF QB A"]["source"], "Season average")
        # Miami favoured by 3 in a 48 total: 25.5 - 22.5
        self.assertAlmostEqual(projected["BUF DST A"]["projection"], 16.90 - 0.483 * 25.5, 1)
        self.assertGreater(projected["MIA K A"]["projection"], projected["BUF K A"]["projection"])


class WeatherTests(unittest.TestCase):
    def test_adjustment(self):
        rain, wind = {"rain": True, "wind": 5}, {"rain": False, "wind": 20}
        adjust = dfs.weather_adjusted
        self.assertAlmostEqual(adjust(20, "QB", "Season average", rain), 17.2)
        self.assertAlmostEqual(adjust(20, "QB", "Props", rain), 18.6)
        self.assertAlmostEqual(adjust(10, "WR", "Season average", wind), 9.4)
        self.assertAlmostEqual(adjust(8, "K", "Game line", {"rain": True, "wind": 15}), 6.8)
        self.assertEqual(adjust(15, "RB", "Props", rain), 15)
        self.assertEqual(adjust(15, "QB", "Props", {"rain": False, "wind": 14}), 15)
        self.assertEqual(adjust(15, "QB", "Props", None), 15)

    def test_only_the_wet_game_changes(self):
        _, players = dfs.parse_salaries(salary_csv())
        dry = {p["key"]: p for p in dfs.project_players(players, [])}
        wet = dfs.project_players(players, [], {"BUF@MIA": {"rain": True, "wind": 0}})
        for p in wet:
            same = p["projection"] == dry[p["key"]]["projection"]
            self.assertEqual(same, p["game"] != "BUF@MIA" or p["position"] in ("RB", "DST"))

    def test_forecast_window(self):
        times = [f"2026-12-25T{h:02d}:00" for h in range(24)]
        wet = [1.0 if 1 <= h <= 4 else 0.0 for h in range(24)]
        hourly = {"time": times, "rain": wet, "showers": [0] * 24,
                  "precipitation_probability": [90 * w for w in wet],
                  "wind_speed_10m": [18 if w else 3 for w in wet]}
        # 8:15 PM Eastern on the 24th is 01:15 GMT on the 25th.
        self.assertEqual(weather.summarize(hourly, datetime(2026, 12, 24, 20, 15)),
                         {"rain": True, "wind": 18})
        self.assertEqual(weather.summarize(hourly, datetime(2026, 12, 25, 13, 0)),
                         {"rain": False, "wind": 3})
        self.assertIsNone(weather.summarize(hourly, datetime(2027, 1, 25, 13, 0)))
        self.assertEqual(weather.forecast("DAL", None), {"rain": False, "wind": 0})


class OptimizerTests(unittest.TestCase):
    def setUp(self):
        self.players = dfs.project_players(dfs.parse_salaries(salary_csv())[1], [])

    def check(self, lineup):
        chosen = [p for _, p in lineup["slots"]]
        self.assertEqual(len({p["key"] for p in chosen}), 9)
        self.assertLessEqual(lineup["salary"], 50000)
        self.assertEqual(lineup["salary"], sum(p["salary"] for p in chosen))
        for slot, p in lineup["slots"]:
            self.assertIn(p["position"], ("RB", "WR", "TE") if slot == "FLEX" else (slot,))
        self.assertGreaterEqual(len({p["game"] for p in chosen}), 2)

    def test_stacks_locks_and_exposure(self):
        lock, out = self.players[20]["key"], self.players[4]["key"]
        lineups = dfs.optimize(self.players, count=6, stack=2, bring_back=1, randomness=0.4,
                               max_exposure=0.5, min_unique=2, locks=[lock], excludes=[out],
                               rank_by="ceiling")
        self.assertEqual(len(lineups), 6)
        used = {}
        for lineup in lineups:
            self.check(lineup)
            self.assertIn(lock, lineup["keys"])
            self.assertNotIn(out, lineup["keys"])
            qb = lineup["slots"][0][1]
            chosen = [p for _, p in lineup["slots"]]
            self.assertGreaterEqual(sum(p["team"] == qb["team"] and p["position"] in ("WR", "TE")
                                        for p in chosen), 2)
            self.assertTrue(any(p["team"] == qb["opponent"] and p["position"] != "DST"
                                for p in chosen))
            dst = lineup["slots"][-1][1]
            self.assertFalse(any(p["team"] == dst["opponent"] for p in chosen))
            for key in lineup["keys"] - {lock}:
                used[key] = used.get(key, 0) + 1
        self.assertLessEqual(max(used.values()), 3)
        self.assertEqual(len({frozenset(x["keys"]) for x in lineups}), 6)

    def test_plain_best_is_ordered(self):
        lineups = dfs.optimize(self.players, count=3)
        scores = [x["projection"] for x in lineups]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for lineup in lineups:
            self.check(lineup)

    def test_flex_is_latest_kickoff(self):
        slots = dfs.optimize(self.players)[0]["slots"]
        flex = slots[7][1]
        same = [p for _, p in slots if p["position"] == flex["position"]]
        self.assertEqual(flex["kickoff"], max(p["kickoff"] for p in same))

    def test_impossible_returns_nothing(self):
        quarterbacks = [p["key"] for p in self.players if p["position"] == "QB"][:2]
        self.assertEqual(dfs.optimize(self.players, locks=quarterbacks), [])

    def test_showdown_and_upload(self):
        _, players = dfs.parse_salaries(salary_csv(True))
        lineups = dfs.optimize(dfs.project_players(players, []), "showdown", count=4)
        self.assertEqual(len(lineups), 4)
        for lineup in lineups:
            self.assertLessEqual(lineup["salary"], 50000)
            self.assertEqual(len(lineup["keys"]), 6)
            self.assertEqual(len({p["team"] for _, p in lineup["slots"]}), 2)
        rows = list(csv.reader(io.StringIO(dfs.upload_csv(lineups))))
        self.assertEqual(rows[0], ["CPT"] + ["FLEX"] * 5)
        self.assertIn(f'({lineups[0]["slots"][0][1]["cpt_id"]})', rows[1][0])


if __name__ == "__main__":
    unittest.main()
