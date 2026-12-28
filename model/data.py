"""Download nflverse data and turn it into one row per player per game.

Every column is what happened in that game; model/features.py makes sure a
prediction only ever sees earlier games.
"""

import os
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")
RELEASES = "https://github.com/nflverse/nflverse-data/releases/download"
GAMES = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
FIRST_SEASON = 2018
POSITIONS = {"QB": "QB", "RB": "RB", "FB": "RB", "HB": "RB", "WR": "WR", "TE": "TE"}
SAME_TEAM = {"LAR": "LA", "JAC": "JAX", "OAK": "LV", "SD": "LAC", "STL": "LA"}
OUT = {"Out", "Doubtful"}
# Regulars listed as questionable, 2021-26 (1,636 cases): how often they played,
# by their last practice. Quarterbacks played 40% of the time (188 cases).
PLAYS_IF_QUESTIONABLE = {"Full": .87, "Limited": .71, "Did Not": .45}
PBP = ["play_id", "game_id", "posteam", "defteam", "rush", "qb_dropback", "pass_attempt",
       "complete_pass", "sack", "air_yards", "epa", "pass_oe", "receiver_player_id",
       "rusher_player_id", "passer_player_id", "receiving_yards", "rushing_yards",
       "yardline_100", "qb_scramble", "two_point_attempt", "touchdown", "td_player_id",
       "play_type", "qb_kneel", "success", "weather"]
GROUPS = {                                   # starters whose absence is tested
    "ol_out": (["T", "G", "C", "OL", "OT", "OG"], "offense_pct"),
    "cb_out": (["CB", "DB"], "defense_pct"),
    "front_out": (["DT", "DE", "NT", "DL", "LB", "OLB", "ILB"], "defense_pct"),
}


def fetch(name, folder, fresh=False):
    path = os.path.join(folder, name.split("/")[-1])
    if fresh or not os.path.exists(path):
        response = requests.get(f"{RELEASES}/{name}", timeout=300)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        with open(path, "wb") as handle:
            handle.write(response.content)
    return path


def load(folder, season):
    """All raw tables. The current season is always downloaded again."""
    os.makedirs(folder, exist_ok=True)

    def table(pattern, columns=None, first=FIRST_SEASON, latest_only=False):
        frames = []
        for year in ([season] if latest_only else range(first, season + 1)):
            path = fetch(pattern.format(year), folder, fresh=year == season)
            if path:
                frames.append(pd.read_parquet(path, columns=columns).assign(season=year))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    games = pd.read_csv(GAMES, low_memory=False)
    games = games[games.season.between(FIRST_SEASON, season)].copy()
    return {
        "games": games,
        "pbp": table("pbp/play_by_play_{}.parquet", PBP),
        "coverage": table("pbp_participation/pbp_participation_{}.parquet",
                          ["nflverse_game_id", "play_id", "defense_man_zone_type",
                           "offense_players"]),
        "snaps": table("snap_counts/snap_counts_{}.parquet"),
        "stats": table("stats_player/stats_player_week_{}.parquet"),
        "injuries": table("injuries/injuries_{}.parquet", latest_only=True),
        "rosters": table("weekly_rosters/roster_weekly_{}.parquet", latest_only=True),
        "depth": table("depth_charts/depth_charts_{}.parquet",
                       ["dt", "team", "gsis_id", "pos_abb", "pos_rank"], latest_only=True),
        "players": pd.read_parquet(fetch("players/players.parquet", folder, fresh=True)),
    }


def team_view(games, pbp, forecasts=None):
    """Two rows per game: the betting line, weather and opponent per team."""
    frames = []
    for side, other, sign in (("home", "away", 1), ("away", "home", -1)):
        f = games[["game_id", "season", "week", "gameday", "gametime", "roof", "wind",
                   "total_line", "home_score"]].copy()
        f["team"], f["opp"] = games[f"{side}_team"], games[f"{other}_team"]
        f["favoured_by"] = sign * games.spread_line
        f["implied"] = (games.total_line + sign * games.spread_line) / 2
        f["home"] = int(side == "home")
        frames.append(f)
    view = pd.concat(frames, ignore_index=True)
    text = pbp.drop_duplicates("game_id").set_index("game_id").weather.fillna("")
    sky = text.str.split("Temp:").str[0]
    wet = (sky.str.contains(r"rain|shower|drizzle|storm", case=False)
           & ~sky.str.contains(r"chance|possible|\d%|no rain|slight|threat|after|ended|earlier",
                               case=False)).astype(float)
    mph = text.str.extract(r"Wind:.*?(\d+)\s*mph")[0].astype(float)
    view["rain"] = view.game_id.map(wet)
    view["wind"] = view.game_id.map(mph).fillna(view.wind)
    for game_id, weather in (forecasts or {}).items():
        view.loc[view.game_id == game_id, "rain"] = float(weather["rain"])
        view.loc[view.game_id == game_id, "wind"] = float(weather["wind"])
    # Retractable roofs are blank until game day; count them as closed.
    indoors = view.roof.isin(["dome", "closed"]) | view.roof.isna()
    view.loc[indoors, ["rain", "wind"]] = 0.0
    view["rain"] = view.rain.fillna(0.0)
    return view


def prepare_plays(raw):
    plays = raw["pbp"]
    plays = plays[plays.posteam.notna() & (plays.two_point_attempt != 1)].copy()
    plays["dropback"] = (plays.qb_dropback == 1).astype(int)
    plays["target"] = ((plays.pass_attempt == 1) & (plays.sack != 1)
                       & plays.receiver_player_id.notna()).astype(int)
    plays["carry"] = ((plays.rush == 1) | (plays.qb_scramble == 1)
                      | ((plays.play_type == "run") & (plays.qb_kneel != 1))).astype(int)
    coverage = raw["coverage"].rename(columns={"nflverse_game_id": "game_id"})
    plays = plays.merge(coverage[["game_id", "play_id", "defense_man_zone_type",
                                  "offense_players"]], on=["game_id", "play_id"], how="left")
    call = plays.defense_man_zone_type.replace("", np.nan)
    plays["man"] = (call == "MAN_COVERAGE").astype(float).where(call.notna())
    return plays


def team_games(plays, view):
    snaps = plays[(plays.dropback == 1) | (plays.carry == 1)]
    keys = ["game_id", "posteam", "defteam"]
    out = snaps.groupby(keys).agg(
        plays=("dropback", "size"), dropbacks=("dropback", "sum"), targets=("target", "sum"),
        carries=("carry", "sum"), pass_rate_oe=("pass_oe", "mean"),
        pass_yards=("receiving_yards", "sum"), sacks=("sack", "sum"), man=("man", "mean"))
    passes = snaps[snaps.dropback == 1].groupby(keys)
    runs = snaps[(snaps.carry == 1) & (snaps.dropback == 0)].groupby(keys)
    out["pass_epa"], out["depth"] = passes.epa.mean(), passes.air_yards.mean()
    out["run_epa"], out["run_success"] = runs.epa.mean(), runs.success.mean()
    out["run_yards"] = runs.rushing_yards.sum()
    out = out.reset_index().rename(columns={"posteam": "team", "defteam": "opp"})
    return out.merge(view[["game_id", "team", "gameday", "season"]], on=["game_id", "team"])


def dk_points(stats):
    s = stats.copy()
    numbers = s.select_dtypes("number").columns
    s[numbers] = s[numbers].fillna(0)
    return (s.passing_yards * .04 + 4 * s.passing_tds - s.passing_interceptions
            + 3 * (s.passing_yards >= 300) + .1 * (s.rushing_yards + s.receiving_yards)
            + 3 * (s.rushing_yards >= 100) + 3 * (s.receiving_yards >= 100) + s.receptions
            + 6 * (s.rushing_tds + s.receiving_tds + s.special_teams_tds)
            - s.rushing_fumbles_lost - s.receiving_fumbles_lost - s.sack_fumbles_lost
            + 2 * (s.passing_2pt_conversions + s.rushing_2pt_conversions
                   + s.receiving_2pt_conversions))


def snap_table(raw):
    snaps = raw["snaps"].copy()
    ids = raw["players"].dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id")
    snaps["pid"] = snaps.pfr_player_id.map(ids.set_index("pfr_id").gsis_id)
    snaps["team"] = snaps.team.replace(SAME_TEAM)
    return snaps


def player_games(plays, teams, view, raw, snaps):
    who = snaps[(snaps.offense_snaps > 0) & snaps.position.isin(POSITIONS) & snaps.pid.notna()]
    out = who[["game_id", "pid", "team", "position", "offense_pct"]].copy()
    out["pos"] = out.position.map(POSITIONS)
    out = out.drop(columns="position").drop_duplicates(["game_id", "pid"])
    thrown = plays[plays.target == 1]
    by = thrown.groupby(["game_id", "receiver_player_id"])
    catching = by.agg(tgt=("target", "sum"), rec=("complete_pass", "sum"),
                      ry=("receiving_yards", "sum"), air=("air_yards", "sum"))
    catching["rz_tgt"] = thrown[thrown.yardline_100 <= 20].groupby(
        ["game_id", "receiver_player_id"]).size()
    catching["ez_tgt"] = thrown[thrown.air_yards >= thrown.yardline_100].groupby(
        ["game_id", "receiver_player_id"]).size()
    run = plays[(plays.carry == 1) & plays.rusher_player_id.notna()]
    running = run.groupby(["game_id", "rusher_player_id"]).agg(
        car=("carry", "sum"), ruy=("rushing_yards", "sum"))
    running["gl_car"] = run[run.yardline_100 <= 10].groupby(
        ["game_id", "rusher_player_id"]).size()
    throws = plays[(plays.pass_attempt == 1) & (plays.sack != 1) & plays.passer_player_id.notna()]
    passing = throws.groupby(["game_id", "passer_player_id"]).agg(
        att=("pass_attempt", "sum"), cmp=("complete_pass", "sum"),
        py=("receiving_yards", "sum"), qb_epa=("epa", "mean"))
    scores = plays[(plays.touchdown == 1) & plays.td_player_id.notna()
                   & (plays.td_player_id == plays.receiver_player_id.fillna("")
                      ) | ((plays.touchdown == 1) & plays.td_player_id.notna()
                           & (plays.td_player_id == plays.rusher_player_id.fillna("")))]
    scoring = scores.groupby(["game_id", "td_player_id"]).size().rename("td").to_frame()
    for part in (catching, running, passing, scoring):
        part.index.names = ["game_id", "pid"]
        out = out.merge(part.reset_index(), on=["game_id", "pid"], how="left")
    counts = [c for c in out if c not in ("game_id", "pid", "team", "pos", "qb_epa")]
    out[counts] = out[counts].fillna(0)
    stats = raw["stats"]
    points = pd.DataFrame({"pid": stats.player_id, "season": stats.season,
                           "week": stats.week, "dk": dk_points(stats)})
    out = out.merge(view, on=["game_id", "team"])
    out = out.merge(points.drop_duplicates(["pid", "season", "week"]),
                    on=["pid", "season", "week"], how="left")
    out["dk"] = out.dk.fillna(0)
    team = teams[["game_id", "team", "targets", "carries"]]
    out = out.merge(team, on=["game_id", "team"])
    out["tgt_share"] = out.tgt / out.targets.clip(lower=1)
    out["car_share"] = out.car / out.carries.clip(lower=1)
    out["air_share"] = out.air / out.groupby(["game_id", "team"]).air.transform("sum").clip(lower=20)
    out = out.drop(columns=["targets", "carries"])
    # Routes against man and zone: dropbacks the player was on the field for.
    seen = plays[(plays.dropback == 1) & plays.man.notna() & plays.offense_players.notna()]
    seen = seen[["game_id", "man", "offense_players", "receiver_player_id", "target"]].copy()
    seen["pid"] = seen.offense_players.str.split(";")
    seen = seen.explode("pid")
    seen["thrown_to"] = ((seen.pid == seen.receiver_player_id) & (seen.target == 1)).astype(int)
    for name, flag in (("man", 1), ("zone", 0)):
        part = seen[seen.man == flag].groupby(["game_id", "pid"]).thrown_to.agg(["size", "sum"])
        part.columns = [f"routes_{name}", f"tgt_{name}"]
        out = out.merge(part.reset_index(), on=["game_id", "pid"], how="left")
    return out


def missing_starters(snaps, view, unavailable=None, upcoming=None):
    """Share of a unit's recent playing time that is absent, per team-game."""
    dates = view.drop_duplicates("game_id").set_index("game_id").gameday
    snaps = snaps.assign(gameday=snaps.game_id.map(dates)).dropna(subset=["gameday"])
    result = None
    for name, (positions, column) in GROUPS.items():
        rows = []
        unit = snaps[snaps.position.isin(positions)]
        for (team, season), games in unit.groupby(["team", "season"]):
            grid = games.pivot_table(index=["gameday", "game_id"], columns="pfr_player_id",
                                     values=column, aggfunc="sum").fillna(0).sort_index()
            recent = grid.rolling(5, min_periods=1).mean()
            usual = recent.shift()
            absent = (usual * (grid <= .05)).sum(axis=1) / usual.sum(axis=1).replace(0, np.nan)
            rows.append(pd.DataFrame({"game_id": grid.index.get_level_values(1), "team": team,
                                      name: absent.values}))
            following = (upcoming or {}).get((team, season))
            if following and len(recent):
                last = recent.iloc[-1]
                gone = last.index.isin(unavailable or set())
                rows.append(pd.DataFrame({"game_id": [following], "team": [team],
                                          name: [last[gone].sum() / max(last.sum(), 1e-9)]}))
        part = pd.concat(rows)
        result = part if result is None else result.merge(part, on=["game_id", "team"], how="outer")
    return result


def schedule(games, season):
    """This season's games with their kickoffs (Eastern)."""
    games = games[games.season == season]
    return games.assign(kickoff=pd.to_datetime(games.gameday + " " + games.gametime.fillna("13:00")))


def next_games(games, now, days=8):
    """Unplayed games in the coming days, at most one per team."""
    ahead = games[games.home_score.isna()].copy()
    ahead["kickoff"] = pd.to_datetime(ahead.gameday + " " + ahead.gametime.fillna("13:00"))
    ahead = ahead[(ahead.kickoff > now) & (ahead.kickoff < now + timedelta(days=days))]
    ahead = ahead.sort_values("kickoff")
    seen, keep = set(), []
    for row in ahead.itertuples():
        if row.home_team in seen or row.away_team in seen:
            continue
        seen |= {row.home_team, row.away_team}
        keep.append(row.Index)
    return ahead.loc[keep]


def availability(raw, week_of, extra_out=()):
    """(players ruled out, team per rostered player), from the latest reports.

    ``week_of`` maps a team to the week of its next game.
    """
    rosters, injuries = raw["rosters"], raw["injuries"]
    rosters = rosters.assign(team=rosters.team.replace(SAME_TEAM)).dropna(subset=["gsis_id"])
    latest = rosters.sort_values("week").drop_duplicates("gsis_id", keep="last")
    newest = rosters.groupby("team").week.max()
    latest = latest[latest.week == latest.team.map(newest)]
    team = latest.set_index("gsis_id").team.to_dict()
    # INA was inactive last game, which says nothing about the next one. DEV is
    # the practice squad: those players must be called up before they can play.
    unavailable = set(latest[~latest.status.isin(["ACT", "INA"])].gsis_id)
    status = {}
    if len(injuries):
        reports = injuries.assign(team=injuries.team.replace(SAME_TEAM))
        reports = reports[reports.week == reports.team.map(week_of)]
        status = reports.dropna(subset=["report_status"]).set_index("gsis_id").report_status.to_dict()
    unavailable |= {pid for pid, value in status.items() if value in OUT}
    names = raw["players"].drop_duplicates("gsis_id").set_index("gsis_id").display_name
    unavailable |= {pid for pid, name in names.items() if name in set(extra_out)}
    return unavailable, team, status


def play_chances(raw, status, week_of):
    """How often questionable players with the same final practice have played."""
    reports = raw["injuries"]
    if not len(reports):
        return {}
    reports = reports.assign(team=reports.team.replace(SAME_TEAM))
    reports = reports[reports.week == reports.team.map(week_of)]
    practice = reports.set_index("gsis_id").practice_status.fillna("").to_dict()
    return {pid: next((chance for start, chance in PLAYS_IF_QUESTIONABLE.items()
                       if practice.get(pid, "").startswith(start)), .70)
            for pid, value in status.items() if value == "Questionable"}


def named_starters(depth, unavailable):
    """{team: quarterback} from the newest depth charts, skipping anyone who is out."""
    if not len(depth):
        return {}
    charts = depth[depth.pos_abb == "QB"].assign(team=depth.team.replace(SAME_TEAM))
    charts = charts[charts["dt"] == charts.groupby("team")["dt"].transform("max")]
    charts = charts[charts.gsis_id.notna() & ~charts.gsis_id.isin(unavailable)]
    return charts.sort_values("pos_rank").drop_duplicates("team").set_index("team").gsis_id.to_dict()


def upcoming_players(history, ahead, view, unavailable, team_of, depth=None):
    """Blank rows for everyone who has recently played and is expected to be active."""
    season = view.season.max()
    recent = history[history.season == season].sort_values("gameday")
    last = recent.drop_duplicates("pid", keep="last").copy()
    last["team"] = last.pid.map(team_of)
    last = last[last.team.notna() & ~last.pid.isin(unavailable)]
    rows = view[view.game_id.isin(ahead.game_id)]
    out = last[["pid", "pos", "team"]].merge(rows, on="team")
    # One starter per team: the depth chart's first healthy quarterback. Without a
    # chart, the one with the most recent start. A named starter who hasn't played
    # this season gets no row, which is better than using the man he replaced.
    starts = recent[(recent.pos == "QB") & (recent.att >= 10)].drop_duplicates("pid", keep="last")
    start_date = out.pid.map(starts.set_index("pid").gameday).fillna("")
    order = out.assign(start=start_date)[out.pos == "QB"].sort_values("start")
    named = named_starters(depth, unavailable) if depth is not None else {}
    last_start = order.drop_duplicates("team", keep="last").set_index("team").pid.to_dict()
    starters = set({**last_start, **named}.values())
    return out[(out.pos != "QB") | out.pid.isin(starters)]


def now_eastern():
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York")).replace(tzinfo=None)
