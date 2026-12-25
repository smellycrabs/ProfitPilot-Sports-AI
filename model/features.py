"""Pre-game features. Everything is shifted, so a game never sees itself.

What was kept and dropped, and why, is in research/MATCHUPS.md.
"""

import numpy as np
import pandas as pd

FORM = ["tgt", "rec", "ry", "car", "ruy", "tgt_share", "car_share", "air_share", "air",
        "offense_pct", "rz_tgt", "ez_tgt", "gl_car", "td", "att", "cmp", "py", "dk"]
TEAM = ["plays", "dropbacks", "targets", "carries", "pass_rate_oe", "pass_epa", "depth",
        "run_epa", "run_success", "sacks"]
SEASON = ["tgt", "rec", "ry", "car", "ruy", "tgt_share", "car_share", "offense_pct",
          "py", "att", "dk"]
ROLE = ["rest", "tgt_trend", "car_trend", "snap_trend", "tgt_share_now", "car_share_now",
        "depth_rank", "lead_gap"]
DEFENCE = ["carries", "pass_yards", "run_yards"]
VERSUS = {"rec": 6, "ry": 60, "ruy": 50, "dk": 12, "td": 1}

CORE = ([f"{c}_{h}" for c in FORM for h in (2, 8)]
        + ["last_snaps", "yards_per_target", "catch_rate", "yards_per_carry", "target_depth",
           "yards_per_attempt", "completion_rate", "qb_epa_form", "position", "games_played",
           "implied", "total_line", "favoured_by", "home"]
        + [f"o_{c}" for c in TEAM]
        + ["share_of_targets", "share_of_carries", "open_targets", "open_carries",
           "qb_yards_per_attempt", "qb_completion_rate", "qb_epa_now", "qb_games"]
        + [f"{c}_season" for c in SEASON] + ["season_games"] + ROLE)


def _recent(frame, key, column, halflife):
    return frame.groupby(key)[column].transform(
        lambda s: s.ewm(halflife=halflife, min_periods=1, ignore_na=True).mean().shift())


def _rate(frame, top, bottom, halflife, weight):
    """A player's rate, pulled toward his position's average by ``weight``.

    The average is last season's, so nothing later than the game is used. The
    first season has no earlier one and uses its own; it is only trained on.
    """
    groups = frame.groupby("pid")

    def history(column):
        return groups[column].transform(
            lambda s: s.fillna(0).ewm(halflife=halflife, adjust=False).mean().shift())

    totals = frame.groupby(["pos", "season"])[[top, bottom]].sum()
    rates = (totals[top] / totals[bottom].replace(0, np.nan)).unstack("season")
    rates = rates.shift(axis=1).ffill(axis=1).bfill(axis=1)
    average = pd.Series([rates.at[p, s] for p, s in zip(frame.pos, frame.season)], frame.index)
    return (history(top) + weight * average) / (history(bottom) + weight)


def build(players, teams, missing, man_rates=None):
    """Features for every row of ``players``, including blank upcoming rows."""
    d = players.sort_values(["gameday", "game_id", "pid"]).reset_index(drop=True)
    d["games_played"] = d.groupby("pid").cumcount()
    d["position"] = d.pos.map({"QB": 0, "RB": 1, "WR": 2, "TE": 3})
    for column in FORM:
        for halflife in (2, 8):
            d[f"{column}_{halflife}"] = _recent(d, "pid", column, halflife)
    d["last_snaps"] = d.groupby("pid").offense_pct.shift()
    d["qb_epa_form"] = _recent(d, "pid", "qb_epa", 8)
    for name, top, bottom, halflife, weight in (
            ("yards_per_target", "ry", "tgt", 12, 2), ("catch_rate", "rec", "tgt", 12, 2),
            ("yards_per_carry", "ruy", "car", 10, 5), ("target_depth", "air", "tgt", 12, 1),
            ("yards_per_attempt", "py", "att", 10, 8), ("completion_rate", "cmp", "att", 10, 8)):
        d[name] = _rate(d, top, bottom, halflife, weight)
    # Passing rates mean nothing for anyone but quarterbacks.
    d.loc[d.pos != "QB", ["yards_per_attempt", "completion_rate", "qb_epa_form"]] = 0.0

    # This season on its own: longer averages reach back into last year.
    this_season = d.groupby(["pid", "season"])
    d["season_games"] = this_season.cumcount()
    for column in SEASON:
        d[f"{column}_season"] = this_season[column].transform(
            lambda s: s.expanding().mean().shift())

    # Team form. Blank rows are added so an upcoming game gets a value too.
    slots = d[["game_id", "gameday", "team", "opp"]].drop_duplicates(["game_id", "team"])
    t = slots.merge(teams.drop(columns=["gameday", "season", "opp"]),
                    on=["game_id", "team"], how="left").sort_values(["gameday", "game_id"])
    for column in TEAM:
        t[f"o_{column}"] = _recent(t, "team", column, 6)
    for column in DEFENCE:
        t[f"d_{column}"] = _recent(t, "opp", column, 8)
    t["d_man"] = _recent(t, "opp", "man", 8)
    if man_rates:                                # published rates for this season
        latest = t.game_id.isin(set(d[d.tgt.isna()].game_id))
        t.loc[latest, "d_man"] = t.opp.map(man_rates).where(latest).fillna(t.d_man)
    keep = [c for c in t if c.startswith(("o_", "d_"))]
    d = d.merge(t[["game_id", "team"] + keep], on=["game_id", "team"], how="left")
    by_season = teams.groupby("season").man.mean()
    league_man = d.season.map(by_season.shift().ffill().bfill())

    # Who is active: shares are re-scaled over the team-mates who will play.
    group = d.groupby(["game_id", "team"])
    for share, total, left in (("tgt_share", "share_of_targets", "open_targets"),
                               ("car_share", "share_of_carries", "open_carries")):
        claimed = group[f"{share}_8"].transform("sum")
        d[total] = d[f"{share}_8"] / claimed.clip(lower=.4)
        d[left] = 1 - claimed
    # His role right now, against team-mates who will also play.
    dates = pd.to_datetime(d.gameday)
    d["rest"] = (dates - dates.groupby(d.pid).shift()).dt.days.clip(0, 60)
    for name, column in (("tgt_trend", "tgt_share"), ("car_trend", "car_share"),
                         ("snap_trend", "offense_pct")):
        d[name] = d[f"{column}_2"] - d[f"{column}_8"]
    for name, column in (("tgt_share_now", "tgt_share_2"), ("car_share_now", "car_share_2")):
        d[name] = d[column] / group[column].transform("sum").clip(lower=.4)
    unit = d.groupby(["game_id", "team", "pos"])
    d["depth_rank"] = unit.offense_pct_2.rank(ascending=False, method="first")
    d["lead_gap"] = unit.car_share_2.transform("max") - d.car_share_2
    passers = d[d.pos == "QB"].assign(order=lambda x: x.att.fillna(1e6))
    passers = passers.sort_values("order", ascending=False).drop_duplicates(["game_id", "team"])
    passers = passers[["game_id", "team", "yards_per_attempt", "completion_rate",
                       "qb_epa_form", "games_played"]]
    passers.columns = ["game_id", "team", "qb_yards_per_attempt", "qb_completion_rate",
                       "qb_epa_now", "qb_games"]
    d = d.merge(passers, on=["game_id", "team"], how="left")

    # What this defence gives up, relative to what those players usually do.
    for column, weight in VERSUS.items():
        z = (d.groupby(["opp", "game_id", "gameday", "pos"])[[column, f"{column}_8"]]
             .sum(min_count=1).reset_index().sort_values(["gameday", "game_id"]))
        z.loc[z[column].isna(), f"{column}_8"] = np.nan
        by = z.groupby(["opp", "pos"])

        def history(name):
            return by[name].transform(
                lambda s: s.ewm(halflife=8, min_periods=1, ignore_na=True).mean().shift())

        z[f"vs_{column}"] = (history(column) + weight) / (history(f"{column}_8") + weight)
        d = d.merge(z[["opp", "game_id", "pos", f"vs_{column}"]],
                    on=["opp", "game_id", "pos"], how="left")

    # Man/zone: does he earn more targets against what this defence plays?
    for name in ("man", "zone"):
        d[f"earn_{name}"] = _rate(d, f"tgt_{name}", f"routes_{name}", 16, 6)
    d["coverage_edge"] = (d.d_man - league_man) * (d.earn_man - d.earn_zone)

    own = missing[["game_id", "team", "ol_out"]]
    theirs = missing[["game_id", "team", "cb_out", "front_out"]].rename(columns={"team": "opp"})
    return d.merge(own, on=["game_id", "team"], how="left").merge(
        theirs, on=["game_id", "opp"], how="left")
