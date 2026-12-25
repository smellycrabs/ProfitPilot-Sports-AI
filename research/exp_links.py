"""How two players' results in one game move together, and whether it matters.

    python -m research.exp_links [--cache FOLDER]

Each result is ranked against similar predictions, so the correlation is about
beating expectations, not about being good. The second half fits the links on
2021-24 and checks pairs of overs on 2025-26: said chance of both against how
often both happened.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import predict, run

NAMES = ("rec", "ry", "ruy", "py", "td")


def scores(tested):
    parts = []
    for market in NAMES:
        t = tested[market].copy()
        level = pd.qcut(t["mean"], 8, duplicates="drop")
        ratio = t[market] / t["mean"].clip(lower=.2)
        rank = ratio.groupby(level, observed=True).rank(pct=True, method="average")
        t["z"] = norm.ppf(rank.clip(.005, .995))
        t["kind"] = market + "_" + t.pos
        t["result"] = t[market]
        t["market"] = market
        parts.append(t[["season", "game_id", "team", "pid", "kind", "market", "z", "mean", "result"]])
    return pd.concat(parts)


def pairs(table):
    both = table.merge(table, on=["season", "game_id"])
    both = both[(both.pid_x != both.pid_y) & (both.kind_x <= both.kind_y)]
    both["side"] = np.where(both.team_x == both.team_y, "mate", "opp")
    return both


def links(both):
    out = both.groupby(["kind_x", "kind_y", "side"]).apply(
        lambda g: pd.Series({"r": g.z_x.corr(g.z_y), "n": len(g)}), include_groups=False)
    return out[out.n >= 400]


def check(tested, both, fitted, sample=2500):
    """Pairs on 2025-26, each leg set near the model's 55% mark."""
    rows = []
    history = {m: predict.past_results(t[t.season < 2025], m) for m, t in tested.items() if m in NAMES}
    marks = {}

    def mark(market, mean):
        key = (market, round(mean, 2))
        if key not in marks:
            steps = [1] if market == "td" else np.unique(np.ceil(np.linspace(.4, 1.3, 19) * mean))
            options = [(predict.chance(*history[market], mean, s), s) for s in steps if s >= 1]
            marks[key] = min(options, key=lambda o: abs(o[0] - .55)) if options else (np.nan, 1)
        return marks[key]

    late = both[both.season >= 2025]
    for key, r in fitted.r.items():
        if abs(r) < .1:
            continue
        g = late[(late.kind_x == key[0]) & (late.kind_y == key[1]) & (late.side == key[2])]
        for x in g.sample(min(len(g), sample), random_state=1).itertuples():
            (p, a), (q, b) = mark(x.market_x, x.mean_x), mark(x.market_y, x.mean_y)
            if not (.02 < p < .98 and .02 < q < .98):
                continue
            linked = multivariate_normal([0, 0], [[1, r], [r, 1]]).cdf(norm.ppf([p, q]))
            rows.append((" + ".join(key[:2]) + " " + key[2], r, p * q, linked,
                         x.result_x >= a and x.result_y >= b))
    t = pd.DataFrame(rows, columns=["pair", "link", "multiplied", "linked", "both"])
    print(t.groupby("pair").agg(n=("both", "size"), link=("link", "first"),
                                multiplied=("multiplied", "mean"), linked=("linked", "mean"),
                                both=("both", "mean")).round(3).to_string())
    for name in ("multiplied", "linked"):
        p = t[name].clip(.001, .999)
        print(name, "log loss", round(-(np.where(t.both, np.log(p), np.log(1 - p))).mean(), 5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=".model-cache")
    table = run.assemble(parser.parse_args().cache, weather_by_game={})["table"]
    tested = {m: predict.walk_forward(table, m) for m in NAMES}
    both = pairs(scores(tested))
    everything = links(both)
    print(everything[everything.r.abs() >= .04].sort_values("r", ascending=False).round(2).to_string())
    check(tested, both, links(both[both.season < 2025]))
