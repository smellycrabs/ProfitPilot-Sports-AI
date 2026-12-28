"""Would the model have beaten Kalshi this season?

    python -m model.kalshi_check OUTPUT_FOLDER [--older]

Every settled player market is matched to the prediction the model would have
made knowing only earlier seasons, and to Kalshi's bid and ask half an hour
before kickoff. Only totals are saved (kalshi.json), never Kalshi's prices.

Kalshi keeps the last month or so on its normal endpoints, 100 markets to a
request. Older ones take a request each, so --older is slow and is limited to
the marks closest to a coin flip.
"""

import argparse
import os
import time
from datetime import timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import kalshi
import value
from model import predict
from model.record import Records
from model.run import assemble, write

BEFORE = timedelta(minutes=30)
FAIR = (.15, .85)                # prices outside this are close to settled
WEIGHTS = np.arange(0, 1.01, .05)
ENOUGH_GAMES = 40                # before the measured weight replaces the default
PAUSE = .12                      # seconds between single-market requests


def predictions(table, season):
    """{market: (rows for the season, past means, past results)}, learned from earlier seasons."""
    out = {}
    for market in sorted(set(kalshi.SERIES.values())):
        tested = predict.walk_forward(table, market)
        past = tested[tested.season < season]
        out[market] = (tested[tested.season == season].set_index(["game_id", "pid"]),
                       *predict.past_results(past, market))
    return out


def settled(get, older=False):
    """Every finished market with a yes or no result."""
    for series in kalshi.SERIES:
        listings = [("/markets", {"status": "settled"})] + ([("/historical/markets", {})] if older else [])
        for path, params in listings:
            for raw in kalshi.pages(path, get, series_ticker=series, **params):
                market = kalshi.read_market(raw)
                if market and market["result"] in ("yes", "no"):
                    yield {**market, "old": path != "/markets"}


def _close(side):
    return kalshi._number(side.get("close_dollars", side.get("close")))


def before_kickoff(candles, moment):
    """The last (bid, ask) at or before ``moment`` (Unix seconds)."""
    past = [c for c in candles if c["end_period_ts"] <= moment]
    if not past:
        return None
    last = max(past, key=lambda c: c["end_period_ts"])
    bid, ask = _close(last["yes_bid"]), _close(last["yes_ask"])
    return (bid, ask) if bid and ask and 0 < ask - bid <= kalshi.WIDEST else None


def add_prices(rows, get):
    """Fill in "bid" and "ask" from the price history. ``rows`` have "kickoff" in Unix seconds."""
    priced = []
    for (kickoff, old), group in pd.DataFrame(rows).groupby(["kickoff", "old"]):
        moment = int(kickoff - BEFORE.total_seconds())
        when = {"start_ts": moment - 6 * 3600, "end_ts": moment, "period_interval": 60}
        group = group.to_dict("records")
        if old:
            for row in group:
                answer = get(f'/historical/markets/{row["ticker"]}/candlesticks', **when)
                row["price"] = before_kickoff(answer.get("candlesticks", []), moment)
                time.sleep(PAUSE)
        else:
            for start in range(0, len(group), 100):
                part = group[start:start + 100]
                answer = get("/markets/candlesticks", include_latest_before_start="true", **when,
                             market_tickers=",".join(row["ticker"] for row in part))
                found = {m["market_ticker"]: m["candlesticks"] for m in answer.get("markets", [])}
                for row in part:
                    row["price"] = before_kickoff(found.get(row["ticker"], []), moment)
        priced += [{**row, "bid": row["price"][0], "ask": row["price"][1]}
                   for row in group if row["price"]]
    return priced


def matched(world, get, older=False):
    """One row per settled market that the model also had a prediction for."""
    table, season = world["table"], world["season"]
    said, records = predictions(table, season), Records(table)
    played = table[(table.season == season) & table.rec.notna()].drop_duplicates(["game_id", "pid"])
    games, eastern = {}, ZoneInfo("America/New_York")
    for g in world["schedule"].itertuples():
        moment = g.kickoff.to_pydatetime().replace(tzinfo=eastern)
        games[g.game_id] = (kalshi.game_key(g.kickoff.strftime("%Y-%m-%d"), g.away_team, g.home_team),
                            moment.timestamp())
    names = world["names"]
    find = kalshi.finder((games[g][0], pid, names.get(pid) or "") for g, pid
                         in zip(played.game_id, played.pid) if g in games)
    of_key = {key: (game, start) for game, (key, start) in games.items()}
    rows = []
    for market in settled(get, older):
        game, kickoff = of_key.get(market["game"], (None, None))
        pid = game and find(market["game"], market["player"])
        rows_for, means, results = said[market["market"]]
        if not pid or (game, pid) not in rows_for.index:
            continue
        row = rows_for.loc[(game, pid)]
        rows.append({"ticker": market["ticker"], "old": market["old"], "game": game, "pid": pid,
                     "kickoff": kickoff, "market": market["market"], "step": market["step"],
                     "model": predict.chance(means, results, row["mean"], market["step"]),
                     "hit": market["result"] == "yes",
                     "ours": bool(row[market["market"]] >= market["step"])})
    if older:                                        # one request each, so keep the useful ones
        rows.sort(key=lambda r: abs(r["model"] - .55))
        seen, kept = {}, []
        for row in rows:
            key = row["game"], row["pid"], row["market"]
            if not row["old"] or seen.setdefault(key, 0) < 2:
                kept.append(row)
                seen[key] = seen.get(key, 0) + 1
        rows = kept
    out = add_prices(rows, get) if rows else []
    for row in out:
        base = said[row["market"]][0].loc[(row["game"], row["pid"])].copy()
        base["game_id"], base["pid"] = row["game"], row["pid"]
        seen = records(base, row["market"])
        row["clean"] = bool(seen) and not value.warnings({"record": seen}, row["step"])
    return pd.DataFrame(out)


def _logit(p):
    p = np.clip(p, .01, .99)
    return np.log(p / (1 - p))


def _loss(chance, hit):
    return -np.where(hit, np.log(chance), np.log(1 - chance))


def _by_game(values, games):
    """Mean and standard error, treating each game as one observation."""
    values, codes = np.asarray(values, float), pd.factorize(np.asarray(games))[0]
    mean, count = values.mean(), codes.max() + 1
    if count < 2:
        return round(float(mean), 4), None
    totals = np.bincount(codes, weights=values - mean)
    return round(float(mean), 4), round(float(np.sqrt((totals ** 2).sum() * count / (count - 1)) / len(values)), 4)


def score(rows):
    """Who was closer, how much of the model to use, and what buying would have returned."""
    rows = rows.assign(middle=(rows.bid + rows.ask) / 2)
    rows = rows[rows.middle.between(*FAIR)].reset_index(drop=True)
    if rows.empty:
        return {"marks": 0, "games": 0}
    hit, middle, model = rows.hit.values, _logit(rows.middle.values), _logit(rows.model.values)
    gap = np.clip(model - middle, -value.MAX_GAP, value.MAX_GAP)
    blend = lambda w: 1 / (1 + np.exp(-(middle + w * gap)))
    losses = {round(float(w), 2): _loss(blend(w), hit) for w in WEIGHTS}
    best = min(losses, key=lambda w: losses[w].mean())
    better, error = _by_game(losses[0.0] - losses[best], rows.game)
    out = {"marks": len(rows), "games": int(rows.game.nunique()), "players": int(rows.pid.nunique()),
           "same_result": round(float((rows.hit == rows.ours).mean()), 4),
           "error": {"kalshi": round(float(losses[0.0].mean()), 4),
                     "model": round(float(_loss(np.clip(rows.model, .01, .99), hit).mean()), 4),
                     "blend": round(float(losses[best].mean()), 4)},
           "measured_weight": best, "better_by": better, "better_by_error": error, "weight": None,
           "bands": [], "bets": []}
    if out["games"] >= ENOUGH_GAMES:
        # Without clear proof that the model adds anything, lean on Kalshi's price.
        out["weight"] = best if error and better > 2 * error else min(best, value.MODEL_WEIGHT)
    for low in np.arange(.15, .85, .1):
        part = rows[(rows.middle >= low) & (rows.middle < low + .1)]
        if len(part):
            out["bands"].append({"from": round(float(low), 2), "n": len(part),
                                 "kalshi": round(float(part.middle.mean()), 3),
                                 "model": round(float(part.model.mean()), 3),
                                 "hit": round(float(part.hit.mean()), 3)})
    for market in ("all", *sorted(rows.market.unique())):
        for least in (.0, .05, .10):
            for clean in (False, True):
                part = rows[(rows.model - rows.ask >= least) & (rows.clean | ~pd.Series(clean, rows.index))
                            & ((rows.market == market) | (market == "all"))]
                # One bet per player and stat: his marks win and lose together.
                part = (part.assign(edge=part.model - part.ask).sort_values("edge", ascending=False)
                        .drop_duplicates(["game", "pid", "market"]))
                if len(part) < 10 or (market != "all" and (least or clean)):
                    continue
                paid = kalshi.cost(part.ask)
                gain, gain_error = _by_game(part.hit / paid - 1, part.game)
                out["bets"].append({"market": market, "model_above_by": least, "screened": clean,
                                    "n": len(part), "price": round(float(part.ask.mean()), 3),
                                    "model": round(float(part.model.mean()), 3),
                                    "hit": round(float(part.hit.mean()), 3),
                                    "return": gain, "return_error": gain_error})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--cache", default=".model-cache")
    parser.add_argument("--older", action="store_true")
    options = parser.parse_args()
    world = assemble(options.cache)
    rows = matched(world, kalshi.fetch, options.older)
    result = {"made": world["now"].strftime("%Y-%m-%d %H:%M"), "season": world["season"],
              **(score(rows) if len(rows) else {"marks": 0, "games": 0})}
    os.makedirs(options.folder, exist_ok=True)
    write(os.path.join(options.folder, "kalshi.json"), result, indent=1)
    print({k: v for k, v in result.items() if k not in ("bands", "bets")})
    for row in result.get("bets", []):
        print(row)


if __name__ == "__main__":
    main()
