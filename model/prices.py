"""Save the last prices before kickoff, then measure who was right.

Runs only when the ODDS_API_KEY secret is set on GitHub. Each game costs 5 Odds
API credits once, and it stops while RESERVE credits are left for the app.

The Odds API doesn't allow its data to be republished as a data product, so the
public branch gets our own averaged chance per line, not the sportsbooks'
prices. The exception is the few bets we would have picked, which need a price
to be graded.
"""

import os
from datetime import datetime, timedelta

import numpy as np
import requests

import value
from betting import decimal_odds
from dfs import event_game, team_code

API = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"
WINDOW = timedelta(hours=7)
RESERVE = 200
PICKS_PER_GAME = 5
ENOUGH = 1000                    # graded lines before the measured weight is used


def _get(path, **params):
    response = requests.get(API + path, timeout=30,
                            params={"apiKey": os.environ["ODDS_API_KEY"], **params})
    if response.status_code != 200:              # never print the URL: it holds the key
        raise RuntimeError(f"Odds API answered {response.status_code}")
    return response.json(), float(response.headers.get("x-requests-remaining", 0))


def collect(latest, now, done=(), get=_get):
    """{game id: {"lines": [...], "picks": [...]}} for games about to start."""
    soon = {f'{team_code(g["away"])}@{team_code(g["home"])}': g["id"] for g in latest["games"]
            if g["id"] not in done
            and timedelta(0) < datetime.strptime(g["kickoff"], "%Y-%m-%d %H:%M") - now < WINDOW}
    if not soon:
        return {}
    events, left = get("/events")                # costs nothing
    saved = {}
    for event in events:
        game = soon.get(event_game(event))
        if not game:
            continue
        if left - len(value.MARKETS) < RESERVE:
            print(f"Stopped saving prices: {left:.0f} credits left")
            break
        event, left = get(f'/events/{event["id"]}/odds', regions="us", oddsFormat="american",
                          markets=",".join(value.MARKETS))
        rows = value.picks([event], latest)
        lines = {}
        for row in rows:                         # the line most books agree on
            lines.setdefault((row["id"], row["market"]), []).append(row)
        saved[game] = {
            "lines": [{"id": pid, "market": market, "line": (row := max(
                group, key=lambda r: sum(o["line"] == r["line"] for o in group)))["line"],
                "books": round(row["books"], 3), "model": round(row["model"], 3)}
                for (pid, market), group in lines.items()],
            "picks": [{"id": r["id"], "player": r["player"], "bet": r["bet"], "market": r["market"],
                       "line": r["line"], "odds": r["odds"], "chance": round(r["chance"], 3)}
                      for r in value.best_per_bet(rows)
                      if r["value"] > 0 and not r["far_apart"]][:PICKS_PER_GAME]}
        print(f'{game}: {len(saved[game]["lines"])} lines, {len(saved[game]["picks"])} picks')
    return saved


def _loss(chance, hit):
    return float(-np.mean(np.where(hit, np.log(chance), np.log(1 - chance))))


def grade(graded_lines, graded_picks):
    """``graded_lines``: (market, books, model, hit). ``graded_picks``: (odds, chance, hit)."""
    out = {"lines": len(graded_lines), "picks": len(graded_picks), "weight": None}
    if graded_lines:
        market = np.array([row[0] for row in graded_lines])
        books, model = (np.clip([row[i] for row in graded_lines], .01, .99) for i in (1, 2))
        hit = np.array([row[3] for row in graded_lines], bool)
        logit = lambda p: np.log(p / (1 - p))
        gap = np.clip(logit(model) - logit(books), -value.MAX_GAP, value.MAX_GAP)
        weights = np.arange(0, 1.01, .05)
        losses = [_loss(1 / (1 + np.exp(-(logit(books) + w * gap))), hit) for w in weights]
        out["measured_weight"] = round(float(weights[int(np.argmin(losses))]), 2)
        if len(hit) >= ENOUGH:
            out["weight"] = out["measured_weight"]
        out["error"] = {"books": round(_loss(books, hit), 4), "model": round(_loss(model, hit), 4)}
        out["markets"] = [{"market": m, "n": int((market == m).sum()),
                           "books": round(float(books[market == m].mean()), 3),
                           "model": round(float(model[market == m].mean()), 3),
                           "hit": round(float(hit[market == m].mean()), 3)}
                          for m in sorted(set(market))]
    if graded_picks:
        out["won"] = int(sum(hit for _, _, hit in graded_picks))
        out["expected"] = round(sum(chance for _, chance, _ in graded_picks), 1)
        out["profit"] = round(sum(decimal_odds(odds) - 1 if hit else -1
                                  for odds, _, hit in graded_picks), 2)
    return out
