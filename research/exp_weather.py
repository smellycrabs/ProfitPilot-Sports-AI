"""Do rain and wind matter beyond what the closing total already says?

    python research/exp_weather.py FOLDER

FOLDER holds nflverse files for 2014-2026: player_YEAR.csv and team_YEAR.csv
(stats_player_week / stats_team_week), pbp_YEAR.parquet and nfldata games.csv.

Each player is projected from earlier games that season plus his team's implied
total, fitted on 2014-24. The effect is the change in actual / projected points
in rain and in 15+ mph wind. Weather is what was recorded at the game, so a
forecast is a noisier signal than this test uses.

Results on outdoor games (standard errors in brackets):

    position   rain            15+ mph wind
    QB         -14% (3)        -9% (3)
    WR         -14% (3)        -6% (2)
    TE         -13% (5)        -6% (4)
    RB          -3% (4)        -3% (3)      not reliable, not used
    K          -0.5 pts (0.3)  -0.7 pts (0.2)

    Rain games against the closing total: -4.4 points, 65% under (n = 160).
    2014-22: 64% under. 2023-26: 67% under. Wind alone: 53% under.

The kicker row compares kicker points with KICKER_FIT in dfs.py; this script
doesn't reproduce it.

Also tested (script not included) on 784 games from 2023-26, with approximated salaries: rules such
as "never use both defences" or "never captain a quarterback" changed the
average Showdown score by less than a point, so none were added.
"""

import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
YEARS = range(2014, 2027)
WET = r"rain|shower|drizzle|storm"
NOT_WET = r"chance|possible|\d%|no rain|slight|threat|after|ended|earlier"


def load(folder):
    games = pd.read_csv(f"{folder}/games.csv", low_memory=False)
    games = games[games.season.isin(YEARS) & (games.game_type == "REG")
                  & games.home_score.notna()]
    text = pd.concat([
        pd.read_parquet(f"{folder}/pbp_{y}.parquet", columns=["game_id", "weather"])
        .drop_duplicates("game_id") for y in YEARS])
    sky = text.weather.fillna("").str.split("Temp:").str[0]
    text["rain"] = (sky.str.contains(WET, case=False)
                    & ~sky.str.contains(NOT_WET, case=False)).astype(float)
    text["mph"] = text.weather.fillna("").str.extract(r"Wind:.*?(\d+)\s*mph")[0].astype(float)
    games = games.merge(text[["game_id", "rain", "mph"]], on="game_id")
    games = games[~games.roof.isin(["dome", "closed"])]
    games["windy"] = (games.mph.fillna(games.wind).fillna(0) >= 15).astype(float)
    return games


def players(folder, games):
    p = pd.concat([pd.read_csv(f"{folder}/player_{y}.csv", low_memory=False) for y in YEARS])
    p = p[(p.season_type == "REG") & p.position.isin(["QB", "RB", "WR", "TE"])]
    numbers = p.select_dtypes("number").columns
    p[numbers] = p[numbers].fillna(0)
    p = p[(p.attempts + p.carries + p.targets) > 0].sort_values(["season", "week"])
    p["points"] = (
        p.passing_yards * .04 + 4 * p.passing_tds - p.passing_interceptions
        + 3 * (p.passing_yards >= 300) + .1 * (p.rushing_yards + p.receiving_yards)
        + 3 * (p.rushing_yards >= 100) + 3 * (p.receiving_yards >= 100) + p.receptions
        + 6 * (p.rushing_tds + p.receiving_tds) - p.rushing_fumbles_lost
        - p.receiving_fumbles_lost - p.sack_fumbles_lost)
    p["work"] = p.attempts * .5 + p.carries + 1.5 * p.targets
    by = p.groupby(["player_id", "season"])
    p["average"] = by.points.transform(lambda s: s.shift().expanding().mean())
    p["recent"] = by.points.transform(lambda s: s.shift().rolling(3, min_periods=1).mean())
    p["workload"] = by.work.transform(lambda s: s.shift().rolling(4, min_periods=1).mean())
    p = p[by.cumcount() >= 3]
    sides = []
    for side, sign in (("home", 1), ("away", -1)):
        part = games[["season", "week", "rain", "windy"]].copy()
        part["team"] = games[f"{side}_team"]
        part["implied"] = (games.total_line + sign * games.spread_line) / 2
        sides.append(part)
    return p.merge(pd.concat(sides), on=["season", "week", "team"])


def effect(frame, target):
    x = np.c_[np.ones(len(frame)), frame.rain, frame.windy]
    beta = np.linalg.lstsq(x, target, rcond=None)[0]
    errors = np.sqrt(np.diag(np.linalg.inv(x.T @ x)) * (target - x @ beta).var())
    return beta / beta[0], errors / beta[0]


if __name__ == "__main__":
    folder = sys.argv[1].rstrip("/")
    games = load(folder)
    miss = games.home_score + games.away_score - games.total_line
    for label, years in (("2014-22", games.season <= 2022), ("2023-26", games.season > 2022)):
        for name in ("rain", "windy"):
            chosen = miss[years & (games[name] == 1)]
            print(f"{label} {name:5} n={len(chosen):3} vs total {chosen.mean():+.1f} "
                  f"under {(chosen < 0).mean():.0%}")
    frame = players(folder, games)
    for position in ("QB", "RB", "WR", "TE"):
        rows = frame[frame.position == position]
        x = np.c_[np.ones(len(rows)), rows.average, rows.recent, rows.workload, rows.implied]
        early = (rows.season <= 2024).values
        beta = np.linalg.lstsq(x[early], rows.points[early], rcond=None)[0]
        projected = x @ beta
        keep = projected >= 6
        (_, rain, wind), (_, rain_se, wind_se) = effect(
            rows[keep], (rows.points / projected)[keep].values)
        print(f"{position} n={keep.sum():5} rain {rain:+.1%} ({rain_se:.1%}) "
              f"wind {wind:+.1%} ({wind_se:.1%})")
