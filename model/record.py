"""What a player has done lately, and what this defense has allowed to his spot.

A team's second receiver is compared with the second receivers this defense has
faced, not the first. Spots are set before the game, from each player's share of
the targets or carries among those available.

The model already weighs both. They are kept separately so that a bet can be
checked against them, and so the app can show them.
"""

import pandas as pd

WORK = {"rec": "tgt", "ry": "tgt", "ruy": "car", "py": "att", "td": "work"}
RECENT = 5
ENOUGH = 5               # games a defense needs before its record counts
LAST_SPOT = 4            # deeper players are compared with this one


def spots(table):
    """(game, player, "tgt" or "car") -> 1 for the top option at his position, and so on."""
    if "without" in table:                           # rows for "what if he sits"
        table = table[~table.without.fillna("").astype(bool)]
    team = table.groupby(["game_id", "team", "pos"])
    found = {}
    for work in ("tgt", "car"):
        rank = team[f"{work}_share_now"].rank(ascending=False, method="first").fillna(LAST_SPOT)
        found.update({(game, pid, work): int(min(place, LAST_SPOT))
                      for game, pid, place in zip(table.game_id, table.pid, rank)})
    return found


class Records:
    def __init__(self, table):
        played = table[table.rec.notna()].sort_values(["season", "week"]).copy()
        played["work"] = played.tgt.fillna(0) + played.car.fillna(0)
        self.players = {key: part for key, part in played.groupby(["season", "pid"])}
        self.spots, self.faced = spots(table), {}
        starter = played.groupby(["game_id", "team", "pos"]).att.transform("max") == played.att
        played = played[(played.pos != "QB") | starter]              # relief passers don't count
        for market in WORK:
            place = [self.spot(game, pid, pos, market)
                     for game, pid, pos in zip(played.game_id, played.pid, played.pos)]
            for key, part in played.assign(place=place).groupby(["season", "opp", "pos", "place"]):
                self.faced[(market, *key)] = part.week.values, part[market].values

    def spot(self, game, pid, pos, market):
        if pos == "QB":
            return 1
        runs = market == "ruy" or (market == "td" and pos == "RB")
        return self.spots.get((game, pid, "car" if runs else "tgt"), LAST_SPOT)

    def __call__(self, row, market):
        """Only games before this one, this season. None when there are too few."""
        mine = self.players.get((row.season, row.pid))
        place = self.spot(row.game_id, row.pid, row.pos, market)
        weeks, allowed = self.faced.get((market, row.season, row.opp, row.pos, place), ((), ()))
        mine = None if mine is None else mine[mine.week < row.week]
        allowed = [round(float(value)) for week, value in zip(weeks, allowed) if week < row.week]
        if mine is None or len(mine) < RECENT or len(allowed) < ENOUGH:
            return None
        work, snaps = mine[WORK[market]].fillna(0), row.get("last_snaps")
        return {"recent": [round(float(value)) for value in mine[market].fillna(0).tail(RECENT)],
                "trend": round(float(work.tail(3).mean() / max(work.mean(), .1)), 2),
                "allowed": allowed,
                "snaps": None if row.pos == "QB" or pd.isna(snaps) else round(float(snaps), 2)}
