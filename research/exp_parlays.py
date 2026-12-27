"""Replay the app's own parlay ideas over past seasons.

    python research/exp_parlays.py WALK_FORWARD.pkl WORLD.pkl

WALK_FORWARD.pkl holds {market: predict.walk_forward(table, market)} and
WORLD.pkl what run.assemble returns. Every
game from 2022 on gets the parlays value.ideas would have shown, using chances
that only know earlier seasons.
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import value                                                        # noqa: E402
from model import predict, run                                      # noqa: E402
from model.record import Records                                    # noqa: E402

MARKETS = ("rec", "ry", "ruy", "py", "td")


def replay(tables, history, first=2022):
    games, truth, records = {}, {}, Records(history)
    for market in MARKETS:
        table = tables[market]
        for season in range(first, int(table.season.max()) + 1):
            past = table[table.season < season]
            means, results = predict.past_results(past, market)
            for row in table[table.season == season].itertuples(index=False):
                row = pd.Series(row._asdict())
                if row["mean"] < value.ENOUGH.get(market, .2):
                    continue
                steps = [1] if market == "td" else predict.MARKETS[market]["steps"]
                item = {"mean": row["mean"], "chance": {
                    str(s): predict.chance(means, results, row["mean"], s) for s in steps}}
                likely = [s for s in steps
                          if value.LIKELY[0] <= item["chance"][str(s)] <= value.LIKELY[1]]
                if market != "td":
                    item["usual"] = likely and run.usual(past, market, row, likely)
                item["record"] = records(row, market)
                player = games.setdefault((season, row.game_id), {}).setdefault(row.pid, {
                    "id": row.pid, "name": row.pid, "pos": row.pos, "team": row.team,
                    "game": row.game_id, "markets": {}})
                if row.get("questionable") == 1:
                    player["plays"] = .7
                player["markets"][market] = item
                truth[row.game_id, row.pid, market] = row[market]
        print(market, "done", flush=True)
    parlays, legs = [], []
    for (season, game), players in games.items():
        latest = {"players": list(players.values())}
        for size in (2, 3, 4):
            for touchdown in (True, False):
                for rank, found in enumerate(value.ideas(latest, [game], size, touchdown)):
                    hits = [truth[game, leg["id"], leg["market"]] >= float(leg["step"])
                            for leg in found["legs"]]
                    parlays.append((season, size, touchdown, rank, found["chance"], all(hits), sum(hits)))
                    if size == 4 and touchdown:
                        legs += [(leg["market"], leg["chance"], leg["usual"], hit)
                                 for leg, hit in zip(found["legs"], hits)]
    return (pd.DataFrame(parlays, columns=["season", "legs", "td", "rank", "said", "hit", "won"]),
            pd.DataFrame(legs, columns=["market", "said", "usual", "hit"]))


if __name__ == "__main__":
    with open(sys.argv[1], "rb") as file:
        tables = pickle.load(file)
    with open(sys.argv[2], "rb") as file:
        parlays, legs = replay(tables, pickle.load(file)["table"])
    show = dict(n=("hit", "size"), said=("said", "mean"), hit=("hit", "mean"))
    print(parlays.groupby(["td", "legs"]).agg(**show).round(3).to_string())
    print(parlays[parlays["rank"] == 0].groupby(["td", "legs"]).agg(**show).round(3).to_string())
    print(parlays[parlays.legs == 4].groupby("season").agg(**show).round(3).to_string())
    print("four legs with a touchdown, legs won:",
          parlays[(parlays.legs == 4) & parlays.td].won.value_counts(normalize=True).sort_index().round(3).to_dict())
    print(legs.assign(usual=legs.usual.astype(float)).groupby("market")
          .agg(n=("hit", "size"), said=("said", "mean"), average_alone=("usual", "mean"),
               hit=("hit", "mean")).round(3).to_string())
