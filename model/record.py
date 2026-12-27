"""What a player has done lately, and what this defense has allowed.

The model already weighs both. They are kept separately so that a bet can be
checked against them, and so the app can show them.
"""

WORK = {"rec": "tgt", "ry": "tgt", "ruy": "car", "py": "att", "td": "work"}
RECENT = 5
ENOUGH = 5               # games a defense needs before its record counts


class Records:
    def __init__(self, table):
        played = table[table.rec.notna()].sort_values(["season", "week"]).copy()
        played["work"] = played.tgt.fillna(0) + played.car.fillna(0)
        self.players = {key: part for key, part in played.groupby(["season", "pid"])}
        self.leaders = {}
        for market, work in WORK.items():
            lead = (played.sort_values(work, ascending=False)
                    .drop_duplicates(["game_id", "opp", "pos"]).sort_values("week"))
            for key, part in lead.groupby(["season", "opp", "pos"]):
                self.leaders[(market, *key)] = part.week.values, part[market].values

    def __call__(self, row, market):
        """Only games before this one, this season. None when there are too few."""
        mine = self.players.get((row.season, row.pid))
        weeks, allowed = self.leaders.get((market, row.season, row.opp, row.pos), ((), ()))
        mine = None if mine is None else mine[mine.week < row.week]
        allowed = [round(float(value)) for week, value in zip(weeks, allowed) if week < row.week]
        if mine is None or len(mine) < RECENT or len(allowed) < ENOUGH:
            return None
        work = mine[WORK[market]].fillna(0)
        return {"recent": [round(float(value)) for value in mine[market].fillna(0).tail(RECENT)],
                "trend": round(float(work.tail(3).mean() / max(work.mean(), .1)), 2),
                "allowed": allowed}
