"""Kalshi's NFL player markets: live prices for the app, past ones for the test.

Market data is public and needs no key (docs.kalshi.com), but using it means
accepting Kalshi's developer agreement. Prices are read when they are needed
and never written to the public model-data branch.
"""

import re
import time
from datetime import datetime

import requests

from dfs import normalize_name, team_code

API = "https://external-api.kalshi.com/trade-api/v2"
SERIES = {"KXNFLPASSYDS": "py", "KXNFLRSHYDS": "ruy", "KXNFLRECYDS": "ry",
          "KXNFLREC": "rec", "KXNFLTD": "td"}
FEE = .07                # taker fee: .07 x price x (1 - price) per contract
WIDEST = .06             # a wider gap between bid and ask isn't a real price
TEAMS = {"ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU",
         "IND", "JAX", "KC", "LAC", "LAR", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI",
         "PIT", "SEA", "SF", "TB", "TEN", "WAS"}


def fetch(path, **params):
    for wait in (1, 3, 9, None):
        response = requests.get(API + path, params=params, timeout=30)
        if response.status_code not in (429, 500, 502, 503, 504) or wait is None:
            break
        time.sleep(wait)
    if response.status_code != 200:
        raise RuntimeError(f"Kalshi answered {response.status_code}")
    return response.json()


def pages(path, get=fetch, **params):
    """Every market of a listing, one page at a time."""
    seen, cursor = set(), ""
    while True:
        page = get(path, limit=1000, **params, **({"cursor": cursor} if cursor else {}))
        for market in page.get("markets", []):
            if market["ticker"] not in seen:
                seen.add(market["ticker"])
                yield market
        if not page.get("cursor") or page["cursor"] == cursor:
            return
        cursor = page["cursor"]


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def game_key(day, away, home):
    return day, team_code(away), team_code(home)


def read_market(market):
    """{"ticker", "game", "player", "market", "step", "bid", "ask", "result"} or None.

    KXNFLRECYDS-26DEC27JACDAL-JACJMEYERS3-40, "Jakobi Meyers: 40+ receiving yards".
    """
    ticker = re.fullmatch(r"(\w+?)-(\w+?)-.+-\d+", market["ticker"])
    kind = SERIES.get(ticker[1]) if ticker else None
    event = re.fullmatch(r"(\d{2}[A-Z]{3}\d{2})([A-Z]{4,6})", ticker[2]) if kind else None
    name = re.match(r"(.+?):\s*(\d+)\+", market.get("yes_sub_title") or market.get("title") or "")
    if not kind or not event or not name:
        return None
    both = event[2]
    split = [(team_code(both[:i]), team_code(both[i:])) for i in (2, 3)]
    split = [pair for pair in split if set(pair) <= TEAMS]
    if len(split) != 1:
        return None
    day = datetime.strptime(event[1].title(), "%y%b%d").strftime("%Y-%m-%d")
    return {"ticker": market["ticker"], "game": game_key(day, *split[0]), "player": name[1],
            "market": kind, "step": int(name[2]), "bid": _number(market.get("yes_bid_dollars")),
            "ask": _number(market.get("yes_ask_dollars")), "result": market.get("result")}


def finder(people):
    """``people``: (game key, id, name). Returns a lookup from a market to a player id."""
    full, short = {}, {}
    for game, pid, name in people:
        words = [w for w in name.replace(".", " ").split() if normalize_name(w)]
        full.setdefault((game, normalize_name(name)), set()).add(pid)
        if len(words) > 1:
            last = normalize_name(" ".join(words[1:]))
            short.setdefault((game, words[0][0].lower(), last), set()).add(pid)

    def find(game, name):
        words = [w for w in name.replace(".", " ").split() if normalize_name(w)]
        last = normalize_name(" ".join(words[1:]))
        for group in (full.get((game, normalize_name(name))),
                      short.get((game, words[0][0].lower(), last)) if words else None):
            if group and len(group) == 1:
                return next(iter(group))
        return None
    return find


def live(latest, get=fetch):
    """{(player id, market): {step: (bid, ask)}} for the games in ``latest``."""
    keys = {g["id"]: game_key(g["kickoff"][:10], g["away"], g["home"]) for g in latest["games"]}
    find = finder((keys[p["game"]], p["id"], p["name"]) for p in latest["players"])
    wanted, found = set(keys.values()), {}
    for series in SERIES:
        for raw in pages("/markets", get, series_ticker=series, status="open"):
            market = read_market(raw)
            if not market or market["game"] not in wanted or not market["bid"] or not market["ask"]:
                continue
            pid = find(market["game"], market["player"])
            if pid and 0 < market["ask"] - market["bid"] <= WIDEST:
                found.setdefault((pid, market["market"]), {})[market["step"]] = (
                    market["bid"], market["ask"])
    return found


def cost(price):
    """What a $1 contract costs with the fee."""
    return price + FEE * price * (1 - price)
