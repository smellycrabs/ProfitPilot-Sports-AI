"""Predict the coming week and grade past predictions.

    python -m model.run OUTPUT_FOLDER [--cache FOLDER]

Writes to OUTPUT_FOLDER:
    latest.json               predictions the app shows
    history/SEASON_WEEK.json  the last prediction made before each kickoff
    results.json              how those predictions turned out
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

import value
from model import data, features, predict, prices
from model.record import WORK, Records

UNITS = {"rec": "catches", "ry": "receiving yards", "ruy": "rushing yards",
         "car": "carries", "py": "passing yards", "dk": "fantasy points"}
CURVES = {"ry": range(5, 176, 5), "ruy": range(5, 176, 5), "py": range(120, 381, 10)}
REGULAR = .3             # share of snaps that makes a questionable player worth a second look
MOST_DOUBTS = 3          # per team
CHANGED = .07            # smallest change worth showing when a teammate sits
SETTLED = 4              # games before a season average means much
PARLAY_SIZES = (2, 3, 4)  # one of each is saved per game, to be graded
BUCKETS = (.5, .6, .7, .8, .9, 1.01)


def read(path):
    with open(path) as handle:
        return json.load(handle)


def write(path, content, **style):
    with open(path, "w") as handle:
        json.dump(content, handle, **style)


def forecasts(ahead):
    """Rain and wind for outdoor games, from the app's own weather module."""
    import weather
    result = {}
    for game in ahead.itertuples():
        code = "LAR" if game.home_team == "LA" else game.home_team
        try:
            found = weather.forecast(code, game.kickoff.to_pydatetime())
        except Exception as error:                   # the model runs without it
            print("No forecast for", game.game_id, error)
            continue
        if found:
            result[game.game_id] = found
    return result


def reasons(row, market, effects):
    """Plain sentences for the matchup signals that move this prediction."""
    lines = []
    for signal, change in effects.items():
        if abs(change) < .015 or not np.isfinite(change):
            continue
        effect = f"{change:+.0%}"
        if signal.startswith("vs_"):
            level = row[signal] - 1
            what = UNITS.get(signal[3:], "production")
            lines.append(f"{row['opp']} gives up {abs(level):.0%} {'more' if level > 0 else 'fewer'} "
                         f"{what} than {row['pos']}s usually get ({effect})")
        elif signal == "d_carries":
            lines.append(f"{row['opp']} faces {row[signal]:.0f} runs a game ({effect})")
        elif signal in ("d_pass_yards", "d_run_yards"):
            kind = "passing" if signal == "d_pass_yards" else "rushing"
            lines.append(f"{row['opp']} allows {row[signal]:.0f} {kind} yards a game ({effect})")
        elif signal == "cb_out":
            state = (f"{row[signal]:.0%} of {row['opp']}'s usual cornerback snaps are out"
                     if row[signal] >= .1 else f"{row['opp']}'s cornerbacks are healthy")
            lines.append(f"{state} ({effect})")
        elif signal == "front_out":
            state = (f"{row[signal]:.0%} of {row['opp']}'s usual front-seven snaps are out"
                     if row[signal] >= .05 else f"{row['opp']}'s front seven is healthy")
            lines.append(f"{state} ({effect})")
        elif signal == "ol_out":
            state = (f"{row[signal]:.0%} of his offensive line's usual snaps are out"
                     if row[signal] >= .05 else "His offensive line is healthy")
            lines.append(f"{state} ({effect})")
        elif signal == "coverage_edge":
            lines.append(f"{row['opp']} plays man {row['d_man']:.0%} of the time; he draws a target on "
                         f"{row['earn_man']:.0%} of man routes and {row['earn_zone']:.0%} of zone ({effect})")
        elif signal == "wind" and row[signal] >= 10:
            lines.append(f"Wind around {row[signal]:.0f} mph ({effect})")
        elif signal == "rain" and row[signal] > 0:
            lines.append(f"Rain ({effect})")
        elif signal == "easy_win" and row[signal] > 0:
            lines.append(f"Favored by {row['favoured_by']:g}, and big favorites throw less "
                         f"once they lead ({effect})")
    return lines


def role(row):
    """Recent share of the work, and what it becomes with who's out."""
    lines = []
    for share, now, least, what in (("tgt_share", "tgt_share_now", .05, "the team's targets"),
                                    ("car_share", "car_share_now", .10, "the carries")):
        if row["pos"] == "QB" or (share == "car_share" and row["pos"] != "RB"):
            continue
        recent, usual, expected = row[f"{share}_2"], row[f"{share}_8"], row[now]
        if expected < least:
            continue
        text = f"Lately gets about {recent:.0%} of {what}"
        if abs(recent - usual) >= .05:
            text += f" ({'up' if recent > usual else 'down'} from {usual:.0%})"
        if expected - recent >= .03:
            text += f", {expected:.0%} with who's out"
        lines.append(text)
    return lines


def published_man_rates(season):
    path = os.path.join(os.path.dirname(__file__), "man_rates.json")
    saved = read(path) if os.path.exists(path) else {}
    return saved.get("rates") if saved.get("season") == season else None


def assemble(folder, extra_out=(), weather_by_game=None):
    """Every table the predictions need."""
    now = data.now_eastern()
    season = now.year if now.month >= 8 else now.year - 1
    raw = data.load(folder, season)
    ahead = data.next_games(raw["games"], now)
    known_weather = forecasts(ahead) if weather_by_game is None else weather_by_game
    view = data.team_view(raw["games"], raw["pbp"], known_weather)
    plays = data.prepare_plays(raw)
    teams = data.team_games(plays, view)
    snaps = data.snap_table(raw)
    history = data.player_games(plays, teams, view, raw, snaps)
    week_of = {**ahead.set_index("home_team").week, **ahead.set_index("away_team").week}
    out, team_of, status = data.availability(raw, week_of, extra_out)
    people = raw["players"].drop_duplicates("gsis_id").set_index("gsis_id")
    following = {(t, season): g.game_id for g in ahead.itertuples()
                 for t in (g.home_team, g.away_team)}
    questionable = {pid for pid, value in status.items() if value == "Questionable"}

    def table_without(absent):
        coming = data.upcoming_players(history, ahead, view, absent, team_of, raw["depth"])
        coming["questionable"] = coming.pid.isin(questionable).astype(int)
        coming["ahead"] = 1
        gone = set(people[people.index.isin(absent)].pfr_id.dropna())
        missing = data.missing_starters(snaps, view, gone, following)
        return features.build(pd.concat([history, coming], ignore_index=True), teams, missing,
                              published_man_rates(season))

    # Main predictions, then a second set for each team if a questionable regular sits.
    table = table_without(out).assign(without="")
    ahead_rows = table[table.ahead == 1]
    doubts = ahead_rows[(ahead_rows.questionable == 1) & (ahead_rows.offense_pct_8 >= REGULAR)]
    doubts = doubts.sort_values("offense_pct_8", ascending=False)
    order = doubts.groupby("team").cumcount()
    extra = []
    for turn in range(min(order.max() + 1, MOST_DOUBTS) if len(doubts) else 0):
        sitting = doubts[order == turn].set_index("team").pid
        other = table_without(out | set(sitting))
        other = other[(other.ahead == 1) & other.team.isin(sitting.index)]
        extra.append(other.assign(without=other.team.map(sitting)))
    table = pd.concat([table, *extra], ignore_index=True)
    return {"now": now, "season": season, "ahead": ahead, "table": table, "history": history,
            "names": people.display_name, "status": status, "out": out, "team_of": team_of,
            "schedule": data.schedule(raw["games"], season), "weather": known_weather, "rosters": raw["rosters"],
            "plays": data.play_chances(raw, status, week_of)}


def outlook(market, row, means, results):
    """A prediction as the app reads it: mean, and the chance of each mark."""
    def chances(points):
        return {str(point): round(predict.chance(means, results, row["mean"], point), 3)
                for point in points}

    if market == "dk":
        near = np.argsort(np.abs(means - row["mean"]))[:700]
        return {"mean": round(float(row["mean"]), 1),
                "sd": round(float((results[near] - means[near]).std()), 1)}
    item = {"mean": round(float(row["mean"]), 2), "chance": chances(predict.MARKETS[market]["steps"])}
    if market in CURVES:                             # for lines between the marks
        item["curve"] = chances(p for p in CURVES[market] if p <= 3.2 * row["mean"] + 20)
    return item


def usual(tested, market, row, steps):
    """The chance of each mark going by the player's season average alone."""
    average = f"{market}_season"
    if market not in value.ENOUGH or not row[average] > 0 or row.season_games < SETTLED:
        return None
    past = tested[(tested[average] > 0) & (tested.season_games >= SETTLED)]
    return {str(step): round(predict.chance(past[average].values, past[market].values,
                                            row[average], step), 3) for step in steps}


def add_changes(players, alternatives):
    """Attach the numbers that change when a questionable teammate sits."""
    for (sitter, pid), other in alternatives.items():
        player = players[pid]
        changed = {}
        for market, item in other.items():
            now = player.get("dk") if market == "dk" else player["markets"].get(market)
            if now is None or abs(item["mean"] / max(now["mean"], .1) - 1) >= CHANGED:
                changed[market] = item
        if changed:
            player.setdefault("without", {})[sitter] = changed


def build(world):
    table, names, ahead = world["table"], world["names"], world["ahead"]
    players, alternatives, checks, records = {}, {}, [], Records(table)
    for market in predict.MARKETS:
        tested = predict.walk_forward(table, market)
        coming, effects = predict.predict(table, market, tested)
        means, results = predict.past_results(tested, market)
        for index, row in coming.iterrows():
            entry = players.setdefault(row.pid, {
                "id": row.pid, "name": names.get(row.pid, row.pid), "pos": row.pos,
                "team": row.team, "opp": row.opp, "game": row.game_id,
                "status": world["status"].get(row.pid, ""), "role": role(row), "markets": {}})
            item = outlook(market, row, means, results)
            if row.without:
                alternatives.setdefault((row.without, row.pid), {})[market] = item
            elif market == "dk":
                entry["dk"] = item
            else:
                average = usual(tested, market, row, predict.MARKETS[market]["steps"])
                record = records(row, market) if market in WORK else None
                entry["markets"][market] = {**item, "why": reasons(row, market, effects.loc[index]),
                                            **({"usual": average} if average else {}),
                                            **({"record": record} if record else {})}
            if row.pid in world["plays"]:
                entry["plays"] = .40 if row.pos == "QB" else world["plays"][row.pid]
        if market != "dk":
            checks.append(calibration(tested, market, world["season"]))
    add_changes(players, alternatives)
    skill = (world["rosters"].dropna(subset=["gsis_id"]).sort_values("week")
             .drop_duplicates("gsis_id", keep="last"))
    skill = skill[skill.position.isin(data.POSITIONS)].set_index("gsis_id")
    playing = set(ahead.home_team) | set(ahead.away_team)
    unavailable = [
        {"name": names.get(pid, pid), "team": world["team_of"][pid],
         "why": world["status"][pid] if world["status"].get(pid) in data.OUT else
                {"DEV": "Practice squad", "RES": "Injured reserve"}.get(
                    skill.status.get(pid), "Not on the roster")}
        for pid in world["out"] if pid in skill.index and world["team_of"].get(pid) in playing]
    return {
        "made": world["now"].strftime("%Y-%m-%d %H:%M"), "season": int(world["season"]),
        "games": [{"id": g.game_id, "week": int(g.week), "away": g.away_team, "home": g.home_team,
                   "kickoff": g.kickoff.strftime("%Y-%m-%d %H:%M"),
                   "total": None if pd.isna(g.total_line) else float(g.total_line),
                   "home_favoured_by": None if pd.isna(g.spread_line) else float(g.spread_line),
                   "weather": world["weather"].get(g.game_id)} for g in ahead.itertuples()],
        "players": sorted(players.values(), key=lambda p: (p["game"], -p.get("dk", {}).get("mean", 0))),
        "unavailable": sorted(unavailable, key=lambda p: (p["team"], p["name"])),
        "backtest": bucketed(pd.concat(checks)),
    }


def calibration(tested, market, season, sample=600):
    """Stated chance against what happened, this season, using earlier seasons only."""
    past, now = tested[tested.season < season], tested[tested.season == season]
    means, results = predict.past_results(past, market)
    now = now.sample(min(len(now), sample), random_state=1)
    rows = [(predict.chance(means, results, mean, step), result >= step)
            for mean, result in zip(now["mean"], now[market])
            for step in predict.MARKETS[market]["steps"]]
    return pd.DataFrame(rows, columns=["said", "hit"])


def bucketed(checks):
    out = []
    for low, high in zip(BUCKETS, BUCKETS[1:]):
        part = checks[(checks.said >= low) & (checks.said < high)]
        if len(part):
            out.append({"from": low, "said": round(float(part.said.mean()), 3),
                        "hit": round(float(part.hit.mean()), 3), "n": int(len(part))})
    return out


def slim(player):
    """What grading needs, without the text and the detailed curves."""
    markets = {m: {"mean": item["mean"], "chance": item["chance"]}
               for m, item in player["markets"].items()}
    return {k: v for k, v in player.items() if k not in ("role", "without")} | {"markets": markets}


def saved_prices(folder, latest):
    """Games whose prices are already saved."""
    found = set()
    for week in {g["week"] for g in latest["games"]}:
        path = os.path.join(folder, "history", f'{latest["season"]}_{week:02d}.json')
        if os.path.exists(path):
            found |= {k for k, game in read(path)["games"].items() if "prices" in game}
    return found


def saved_parlays(latest, game):
    """The parlays the app would suggest for one game, to be graded later."""
    return [{"chance": round(found["chance"], 3),
             "legs": [{"id": leg["id"], "name": leg["player"], "market": leg["market"],
                       "bet": leg["bet"], "step": float(leg["step"])} for leg in found["legs"]]}
            for size in PARLAY_SIZES for found in value.ideas(latest, [game], size, limit=1)]


def grade_parlays(done):
    """How often saved parlays hit, by size, and the latest ones leg by leg."""
    sizes = [{"legs": size, "n": len(part), "hit": sum(all(p["hits"]) for p in part),
              "expected": round(sum(p["chance"] for p in part), 1)}
             for size in PARLAY_SIZES if (part := [p for p in done if len(p["hits"]) == size])]
    latest = [{"game": p["game"], "chance": p["chance"],
               "legs": [{"name": leg["name"], "bet": leg["bet"], "hit": hit}
                        for leg, hit in zip(p["legs"], p["hits"])]}
              for p in done[-12:] if len(p["legs"]) == max(PARLAY_SIZES)]
    return {"sizes": sizes, "latest": latest}


def save_history(folder, latest, market_prices=None):
    """Keep the newest prediction for each game, and freeze it at kickoff."""
    os.makedirs(os.path.join(folder, "history"), exist_ok=True)
    for week in sorted({g["week"] for g in latest["games"]}):
        path = os.path.join(folder, "history", f'{latest["season"]}_{week:02d}.json')
        saved = read(path) if os.path.exists(path) else {"games": {}}
        for game in latest["games"]:
            if game["week"] == week:             # next_games only lists unplayed games
                old = saved["games"].get(game["id"], {})
                new = saved["games"][game["id"]] = {
                    "made": latest["made"],
                    "players": [slim(p) for p in latest["players"]
                                if p["game"] == game["id"] and (p["markets"] or "dk" in p)],
                    "parlays": saved_parlays(latest, game["id"])}
                price = (market_prices or {}).get(game["id"]) or old.get("prices")
                if price:
                    new["prices"] = price
        write(path, saved, separators=(",", ":"))


def grade(folder, history):
    """Score every saved prediction whose game has been played."""
    actual = history.set_index(["game_id", "pid"])
    finished = set(history.game_id)
    points, picks, absent, lines, bets, parlays = [], [], 0, [], [], []
    where = os.path.join(folder, "history")
    for name in sorted(os.listdir(where)) if os.path.isdir(where) else []:
        for game_id, saved in read(os.path.join(where, name))["games"].items():
            if game_id not in finished:
                continue
            priced = saved.get("prices", {"lines": [], "picks": []})
            for group, target in ((priced["lines"], lines), (priced["picks"], bets)):
                for item in group:              # a player who sat out is refunded
                    if (game_id, item["id"]) in actual.index:
                        hit = bool(actual.loc[(game_id, item["id"]), item["market"]]
                                   > (item["line"] or 0))
                        target.append((item["market"], item["books"], item["model"], hit)
                                      if target is lines else (item["odds"], item["chance"], hit))
            for parlay in saved.get("parlays", []):  # one with a player who sat out is void
                if all((game_id, leg["id"]) in actual.index for leg in parlay["legs"]):
                    parlays.append({**parlay, "game": game_id, "hits": [
                        bool(actual.loc[(game_id, leg["id"]), leg["market"]] >= leg["step"])
                        for leg in parlay["legs"]]})
            for player in saved["players"]:
                key = (game_id, player["id"])
                if key not in actual.index:
                    absent += 1
                    continue
                result = actual.loc[key]
                if "dk" in player:
                    points.append({"game": game_id, "id": player["id"], "name": player["name"],
                                   "pos": player["pos"], "team": player["team"],
                                   "said": player["dk"]["mean"], "got": round(float(result.dk), 1)})
                for market, item in player["markets"].items():
                    for step, said in item["chance"].items():
                        picks.append((said, float(result[market]) >= float(step)))
    out = {"graded_games": len({p["game"] for p in points}), "did_not_play": absent,
           "positions": [], "players": [], "chances": [], "biggest_misses": []}
    if points:
        table = pd.DataFrame(points)
        table["miss"] = table.got - table.said
        worth = table[table.said >= 5]
        for pos, part in worth.groupby("pos"):
            out["positions"].append({"pos": pos, "n": int(len(part)),
                                     "said": round(part.said.mean(), 1), "got": round(part.got.mean(), 1),
                                     "typical_miss": round(part.miss.abs().mean(), 1)})
        by = worth.groupby(["id", "name", "pos"]).agg(
            n=("miss", "size"), said=("said", "mean"), got=("got", "mean"), miss=("miss", "mean"))
        by = by[by.n >= 3].reset_index().sort_values("miss", key=abs, ascending=False).head(25)
        out["players"] = by.drop(columns="id").round(1).to_dict("records")
        last = table[table.game.isin(sorted(set(table.game))[-16:])]
        out["biggest_misses"] = (last.sort_values("miss", key=abs, ascending=False).head(15)
                                 [["name", "pos", "team", "said", "got"]].to_dict("records"))
        out["chances"] = bucketed(pd.DataFrame(picks, columns=["said", "hit"]))
    if parlays:
        out["parlays"] = grade_parlays(parlays)
    if lines or bets:
        out["prices"] = prices.grade(lines, bets)
    write(os.path.join(folder, "results.json"), out, indent=1)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--cache", default=".model-cache")
    options = parser.parse_args()
    os.makedirs(options.folder, exist_ok=True)
    world = assemble(options.cache)
    grade(options.folder, world["history"])
    if world["ahead"].empty:
        print("No games in the next eight days.")
        return
    latest = build(world)
    write(os.path.join(options.folder, "latest.json"), latest, separators=(",", ":"))
    market_prices = {}
    if os.environ.get("ODDS_API_KEY"):
        try:
            market_prices = prices.collect(latest, world["now"],
                                           saved_prices(options.folder, latest))
        except Exception as error:                   # predictions don't depend on prices
            print("Prices not saved:", error if isinstance(error, RuntimeError)
                  else type(error).__name__)
    save_history(options.folder, latest, market_prices)
    print(f'{len(latest["players"])} players in {len(latest["games"])} games')


if __name__ == "__main__":
    main()
