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

from model import data, features, predict

LABELS = {"rec": "Receptions", "ry": "Receiving yards", "car": "Carries",
          "ruy": "Rushing yards", "py": "Passing yards", "td": "Touchdowns"}
UNITS = {"rec": "catches", "ry": "receiving yards", "ruy": "rushing yards",
         "car": "carries", "py": "passing yards", "dk": "fantasy points"}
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
    return lines


def role(row):
    lines = []
    if row["pos"] in ("WR", "TE", "RB") and row["share_of_targets"] >= .05:
        usual, now = row["tgt_share_8"], row["share_of_targets"]
        text = f"Gets about {usual:.0%} of the team's targets"
        lines.append(text + (f", {now:.0%} with who's out" if now - usual >= .015 else ""))
    if row["pos"] == "RB" and row["share_of_carries"] >= .1:
        usual, now = row["car_share_8"], row["share_of_carries"]
        text = f"Gets about {usual:.0%} of the carries"
        lines.append(text + (f", {now:.0%} with who's out" if now - usual >= .03 else ""))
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
    coming = data.upcoming_players(history, ahead, view, out, team_of)
    people = raw["players"].drop_duplicates("gsis_id").set_index("gsis_id")
    gone = set(people[people.index.isin(out)].pfr_id.dropna())
    following = {(t, season): g.game_id for g in ahead.itertuples()
                 for t in (g.home_team, g.away_team)}
    missing = data.missing_starters(snaps, view, gone, following)
    table = features.build(pd.concat([history, coming], ignore_index=True), teams, missing,
                           published_man_rates(season))
    return {"now": now, "season": season, "ahead": ahead, "table": table, "history": history,
            "names": people.display_name, "status": status, "out": out, "team_of": team_of,
            "weather": known_weather, "rosters": raw["rosters"]}


def build(world):
    table, names, ahead = world["table"], world["names"], world["ahead"]
    players, checks = {}, []
    for market, spec in predict.MARKETS.items():
        tested = predict.walk_forward(table, market)
        coming, effects = predict.predict(table, market, tested)
        means, results = tested["mean"].values, tested[market].values
        for index, row in coming.iterrows():
            entry = players.setdefault(row.pid, {
                "id": row.pid, "name": names.get(row.pid, row.pid), "pos": row.pos,
                "team": row.team, "opp": row.opp, "game": row.game_id,
                "status": world["status"].get(row.pid, ""), "role": role(row), "markets": {}})
            if market == "dk":
                near = np.argsort(np.abs(means - row["mean"]))[:700]
                entry["dk"] = {"mean": round(float(row["mean"]), 1),
                               "sd": round(float((results[near] - means[near]).std()), 1)}
                continue
            chances = {str(step): round(predict.chance(means, results, row["mean"], step), 3)
                       for step in spec["steps"]}
            entry["markets"][market] = {
                "mean": round(float(row["mean"]), 2), "chance": chances,
                "why": reasons(row, market, effects.loc[index])}
        if market != "dk":
            checks.append(calibration(tested, market, world["season"]))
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
    now = now.sample(min(len(now), sample), random_state=1)
    rows = [(predict.chance(past["mean"].values, past[market].values, mean, step), result >= step)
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


def save_history(folder, latest):
    """Keep the newest prediction for each game, and freeze it at kickoff."""
    os.makedirs(os.path.join(folder, "history"), exist_ok=True)
    for week in sorted({g["week"] for g in latest["games"]}):
        path = os.path.join(folder, "history", f'{latest["season"]}_{week:02d}.json')
        saved = read(path) if os.path.exists(path) else {"games": {}}
        for game in latest["games"]:
            if game["week"] == week:             # next_games only lists unplayed games
                saved["games"][game["id"]] = {
                    "made": latest["made"],
                    "players": [p for p in latest["players"] if p["game"] == game["id"]]}
        write(path, saved, separators=(",", ":"))


def grade(folder, history):
    """Score every saved prediction whose game has been played."""
    actual = history.set_index(["game_id", "pid"])
    finished = set(history.game_id)
    points, picks, absent = [], [], 0
    where = os.path.join(folder, "history")
    for name in sorted(os.listdir(where)) if os.path.isdir(where) else []:
        for game_id, saved in read(os.path.join(where, name))["games"].items():
            if game_id not in finished:
                continue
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
    save_history(options.folder, latest)
    print(f'{len(latest["players"])} players in {len(latest["games"])} games')


if __name__ == "__main__":
    main()
