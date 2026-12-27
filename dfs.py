"""DraftKings NFL lineup builder (Classic and Showdown Captain Mode).

1. ``parse_salaries`` reads the salary CSV DraftKings exports from a contest.
2. ``project_players`` turns sportsbook player props and game lines into
   expected DraftKings points, falling back to DraftKings' own season average.
3. ``optimize`` picks the best lineups under the salary cap and roster rules.

Constants marked "2023-25" were measured on nflverse weekly stats by
research/exp_dfs.py.
"""

import csv
import io
import math
import re
import statistics
import unicodedata
from datetime import datetime

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import gamma, poisson

from betting import _event_quotes, decimal_odds

SALARY_CAP = 50000
CLASSIC_SLOTS = ("QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX", "DST")
SHOWDOWN_SLOTS = ("CPT", "FLEX", "FLEX", "FLEX", "FLEX", "FLEX")
CLASSIC_COUNTS = {"QB": (1, 1), "RB": (2, 3), "WR": (3, 4), "TE": (1, 2), "DST": (1, 1)}
MAX_FROM_TEAM = 8
CHEAP_CAPTAIN = 0.75

# Everything DraftKings scores that books post. One credit per market per game.
DFS_PROP_MARKETS = (
    "player_pass_yds", "player_pass_tds", "player_pass_interceptions",
    "player_rush_yds", "player_receptions", "player_reception_yds",
    "player_anytime_td",
)

# A missing player only counts as "No props" if these were scanned.
RUSH_REC = {"player_rush_yds", "player_reception_yds"}
CORE_MARKETS = {"QB": {"player_pass_yds"}}

TEAMS = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LAR", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}
TEAM_ALIASES = {"JAC": "JAX", "WSH": "WAS", "LA": "LAR", "GNB": "GB", "KAN": "KC",
                "LVR": "LV", "NWE": "NE", "NOR": "NO", "SFO": "SF", "TAM": "TB"}

# Game-to-game spread of a player's yards, as a share of his mean (2023-25).
YARDS_CV = {
    ("QB", "pass"): 0.29, ("QB", "rush"): 0.76, ("RB", "rush"): 0.59,
    ("RB", "rec"): 0.90, ("WR", "rec"): 0.67, ("TE", "rec"): 0.70,
}
DEFAULT_CV = 0.8
# Touchdowns per yard, for players without a touchdown price (2023-25).
PASS_TD_PER_YARD = 0.0063
RUSH_TD_PER_YARD = {"QB": 0.0107}
REC_TD_PER_YARD = {"RB": 0.0053, "TE": 0.0069}
YARDS_PER_CATCH = {"RB": 7.5, "TE": 10.5}
QB_INTERCEPTIONS = 0.7
QB_FUMBLES_LOST = 0.2
# Books rarely post "No" on anytime TDs, so their margin has to come from markets
# that trade both sides. On 2026-12-25 Kalshi's midpoint was 91-96% of the
# sportsbook's implied chance for three players: Corum 42.5 against +125,
# Smith-Njigba 48.5 against -105, Moore 35.5 against +155. Only three prices, so
# this is still rough. Results of saved lines will show whether it holds.
TD_MARGIN_FACTOR = 0.935
# DST / kicker points from the closing implied team total (2023-25, 1,632
# team-games). DST uses the opponent's total, kickers their own team's.
DST_FIT = (16.90, -0.483)
KICKER_FIT = (3.96, 0.200)
# Standard deviation of DraftKings points = a + b * projection (2023-25).
SD_FIT = {"QB": (6.63, 0.08), "RB": (3.46, 0.31), "WR": (3.09, 0.38),
          "TE": (1.81, 0.47), "DST": (5.6, 0.0), "K": (4.7, 0.0)}
# Correlation of points against expectation (2023-25), (same team, opponents).
CORRELATION = {
    frozenset(("QB", "WR")): (0.35, 0.07), frozenset(("QB", "TE")): (0.28, 0.09),
    frozenset(("QB", "RB")): (0.08, 0.06), frozenset(("QB", "DST")): (-0.11, -0.32),
    frozenset(("RB", "DST")): (0.07, -0.25), frozenset(("WR", "DST")): (-0.07, -0.15),
    frozenset(("TE", "DST")): (-0.08, -0.08), frozenset(("QB",)): (0.0, 0.17),
    frozenset(("RB",)): (0.0, -0.09), frozenset(("WR",)): (0.02, 0.06),
    frozenset(("TE",)): (0.0, 0.09),
}

# Kickers rise and fall with their own defence and against the other one.
CORRELATION.update({
    frozenset(("K", "DST")): (0.23, -0.33), frozenset(("QB", "K")): (0.08, -0.03),
    frozenset(("RB", "K")): (0.10, -0.05), frozenset(("WR", "K")): (0.06, 0.01),
    frozenset(("TE", "K")): (0.07, -0.05), frozenset(("K",)): (0.0, -0.13),
    frozenset(("DST",)): (0.0, -0.20),
})
# Weather, measured on 2014-26 outdoor games (research/exp_weather.py): change
# in points beyond what the closing game total already implied. Running backs
# and defences showed no reliable change.
WINDY_MPH = 15
RAIN_SHARE = {"QB": -0.14, "WR": -0.14, "TE": -0.13}
WIND_SHARE = {"QB": -0.09, "WR": -0.06, "TE": -0.06}
RAIN_KICKER, WIND_KICKER = -0.5, -0.7
# Prop lines already include some of the forecast. How much can't be measured
# without old prop lines, so half the change is applied. An assumption.
PROPS_WEATHER_SHARE = 0.5


# ---------------- SALARY FILE ----------------

def td_chance(odds):
    """Chance behind a one-sided anytime-touchdown price."""
    return TD_MARGIN_FACTOR / decimal_odds(odds)


def team_code(value):
    value = (value or "").strip().upper()
    return TEAM_ALIASES.get(value, value)


def normalize_name(name):
    text = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z ]", "", text.lower().replace("-", " "))
    words = [w for w in text.split() if w not in ("jr", "sr", "ii", "iii", "iv", "v")]
    return "".join(words)


def _kickoff(info):
    match = re.search(r"(\d{2}/\d{2}/\d{4}) (\d{1,2}:\d{2}[AP]M)", info)
    if not match:
        return None
    return datetime.strptime(" ".join(match.groups()), "%m/%d/%Y %I:%M%p")


def _number(value):
    try:
        return float(str(value).replace("$", "").replace(",", "").strip() or 0)
    except ValueError:
        return 0.0


def parse_salaries(content):
    """Return (mode, players) from a DraftKings salary or entries CSV.

    ``mode`` is "classic" or "showdown". Showdown files list each player once
    as CPT and once as FLEX; they become one player with both IDs.
    """
    if isinstance(content, bytes):
        content = content.decode("utf-8-sig", errors="replace")
    rows = list(csv.reader(io.StringIO(content)))
    header_at = columns = None
    for index, row in enumerate(rows):
        names = [cell.strip() for cell in row]
        if {"Name", "ID", "Salary", "Position"} <= set(names):
            header_at = index
            # In the entries template the player table starts part-way along.
            columns = {name: names.index(name) for name in names if name}
            break
    if header_at is None:
        raise ValueError(
            "This doesn't look like a DraftKings salary file. On the contest's "
            "draft screen, use 'Export to CSV' and upload that file unchanged."
        )

    def cell(row, name):
        position = columns.get(name)
        if position is None or position >= len(row):
            return ""
        return row[position].strip()

    mode = "classic"
    players = {}
    for row in rows[header_at + 1:]:
        name, dk_id = cell(row, "Name"), cell(row, "ID")
        if not name or not dk_id:
            continue
        position = cell(row, "Position").upper()
        position = {"D": "DST", "DEF": "DST", "PK": "K"}.get(position, position)
        slot = cell(row, "Roster Position").upper()
        team = team_code(cell(row, "TeamAbbrev"))
        info = cell(row, "Game Info")
        match = re.match(r"\s*([A-Za-z]+)\s*@\s*([A-Za-z]+)", info)
        game = tuple(team_code(t) for t in match.groups()) if match else ()
        opponent = next((t for t in game if t != team), "") if team in game else ""
        player = players.setdefault((name, team, position), {
            "name": name, "position": position, "team": team,
            "opponent": opponent, "game": "@".join(game), "info": info,
            "kickoff": _kickoff(info), "average": _number(cell(row, "AvgPointsPerGame")),
            "id": None, "salary": None, "cpt_id": None, "cpt_salary": None,
        })
        salary = int(_number(cell(row, "Salary")))
        if slot == "CPT":
            mode = "showdown"
            player["cpt_id"], player["cpt_salary"] = dk_id, salary
        else:
            player["id"], player["salary"] = dk_id, salary

    result = [p for p in players.values() if p["id"] and p["salary"]]
    if not result:
        raise ValueError("No players with salaries were found in this file.")
    known = {"QB", "RB", "WR", "TE", "DST", "K", "FB"}
    if sum(p["position"] in known for p in result) < len(result) * 0.9:
        raise ValueError("Only DraftKings NFL Classic and Showdown files are supported.")
    for player in result:
        if player["position"] == "FB":
            player["position"] = "RB"
        player["key"] = player["id"]
    if mode == "classic":
        missing = [p for p in CLASSIC_COUNTS if not any(q["position"] == p for q in result)]
        if missing:
            raise ValueError(f"The file has no {', '.join(missing)} players, "
                             "so a Classic lineup can't be built from it.")
    return mode, result


def slate_games(players):
    return sorted({p["game"] for p in players if p["game"]})


def event_game(event):
    """'AWAY@HOME' in DraftKings codes for an Odds API event."""
    return (f'{TEAMS.get(event.get("away_team"), "?")}@'
            f'{TEAMS.get(event.get("home_team"), "?")}')


# ---------------- PROJECTIONS ----------------

def _gamma_mean(line, p_over, cv):
    """Mean of a gamma with this CV whose chance of beating ``line`` is p_over."""
    shape = 1 / cv ** 2
    quantile = gamma.ppf(1 - min(max(p_over, 0.02), 0.98), shape)
    return shape * line / quantile


def _poisson_mean(line, p_over):
    """Poisson mean whose chance of finishing over ``line`` is p_over."""
    p_over = min(max(p_over, 0.02), 0.98)
    whole = float(line).is_integer()
    lo, hi = 0.01, 40.0
    for _ in range(50):
        mid = (lo + hi) / 2
        over = poisson.sf(math.floor(line), mid)
        if whole:                                  # a push is refunded
            over /= max(1 - poisson.pmf(int(line), mid), 1e-9)
        lo, hi = (mid, hi) if over < p_over else (lo, mid)
    return (lo + hi) / 2


def game_lines(event):
    """Median spread and total across books -> implied points per team code."""
    margins, totals = [], []
    home, away = event.get("home_team"), event.get("away_team")
    for book in event.get("bookmakers", []):
        for market in book.get("markets", []):
            for outcome in market.get("outcomes", []):
                point = outcome.get("point")
                if point is None:
                    continue
                if market.get("key") == "spreads" and outcome.get("name") == home:
                    margins.append(-float(point))
                elif market.get("key") == "totals" and outcome.get("name") == "Over":
                    totals.append(float(point))
    if not margins or not totals:
        return {}
    margin, total = statistics.median(margins), statistics.median(totals)
    return {TEAMS.get(home): (total + margin) / 2, TEAMS.get(away): (total - margin) / 2}


def event_props(event):
    """normalized player -> {market: [(line, no-vig P(over)) per book]}."""
    props = {}
    over_under = set(DFS_PROP_MARKETS) - {"player_anytime_td"}
    per_book, _, stale = _event_quotes(event, over_under, "additive", 60)
    for book, selections in per_book.items():
        # A book can post alternates; keep its most balanced line.
        best = {}
        for key, (outcome, probability) in selections.items():
            market = key[0]
            if (book, market) in stale or str(outcome.get("name", "")).lower() != "over":
                continue
            point = outcome.get("point")
            player = normalize_name(outcome.get("description"))
            if point is None or not player:
                continue
            quote = (abs(probability - 0.5), float(point), probability)
            slot = (player, market)
            if slot not in best or quote < best[slot]:
                best[slot] = quote
        for (player, market), (_, point, probability) in best.items():
            props.setdefault(player, {}).setdefault(market, []).append((point, probability))

    for book in event.get("bookmakers", []):
        for market in book.get("markets", []):
            if market.get("key") != "player_anytime_td":
                continue
            for outcome in market.get("outcomes", []):
                player = normalize_name(outcome.get("description"))
                if str(outcome.get("name", "")).lower() != "yes" or not player:
                    continue
                try:
                    chance = td_chance(outcome["price"])
                except (KeyError, TypeError, ValueError):
                    continue
                props.setdefault(player, {}).setdefault(
                    "player_anytime_td", []).append((None, chance))
    return props


def _yards(quotes, position, kind):
    if not quotes:
        return None
    cv = YARDS_CV.get((position, kind), DEFAULT_CV)
    return statistics.median(_gamma_mean(line, p, cv) for line, p in quotes if line > 0)


def _count(quotes):
    return statistics.median(_poisson_mean(line, p) for line, p in quotes) if quotes else None


def _bonus(mean, position, kind, threshold):
    if not mean:
        return 0.0
    cv = YARDS_CV.get((position, kind), DEFAULT_CV)
    shape = 1 / cv ** 2
    return 3 * float(gamma.sf(threshold, shape, scale=mean / shape))


def points_from_props(position, props):
    """Expected DraftKings points, or None without the player's core yardage."""
    pass_yards = _yards(props.get("player_pass_yds"), position, "pass")
    rush_yards = _yards(props.get("player_rush_yds"), position, "rush")
    rec_yards = _yards(props.get("player_reception_yds"), position, "rec")
    catches = _count(props.get("player_receptions"))
    per_catch = YARDS_PER_CATCH.get(position, 12.0)
    if rec_yards is None and catches is not None:
        rec_yards = catches * per_catch
    elif catches is None and rec_yards is not None:
        catches = rec_yards / per_catch

    if position == "QB":
        if pass_yards is None:
            return None
    elif rush_yards is None and rec_yards is None:
        return None

    points = 0.0
    if pass_yards is not None:
        touchdowns = _count(props.get("player_pass_tds"))
        if touchdowns is None:
            touchdowns = pass_yards * PASS_TD_PER_YARD
        interceptions = _count(props.get("player_pass_interceptions"))
        if interceptions is None:
            interceptions = QB_INTERCEPTIONS
        points += (pass_yards * 0.04 + touchdowns * 4 - interceptions - QB_FUMBLES_LOST
                   + _bonus(pass_yards, position, "pass", 300))
    rush_yards, rec_yards, catches = rush_yards or 0, rec_yards or 0, catches or 0
    points += rush_yards * 0.1 + _bonus(rush_yards, position, "rush", 100)
    points += rec_yards * 0.1 + catches + _bonus(rec_yards, position, "rec", 100)

    scores = props.get("player_anytime_td")
    if scores:
        chance = min(statistics.median(p for _, p in scores), 0.95)
        touchdowns = -math.log(1 - chance)          # allows for 2+ TD games
    else:
        touchdowns = (rush_yards * RUSH_TD_PER_YARD.get(position, 0.0072)
                      + rec_yards * REC_TD_PER_YARD.get(position, 0.0062))
    return points + 6 * touchdowns


def weather_adjusted(points, position, source, weather):
    """Lower a projection for rain or strong wind."""
    if not weather or points <= 0:
        return points
    rain, windy = bool(weather.get("rain")), (weather.get("wind") or 0) >= WINDY_MPH
    if position == "K":
        return max(points + RAIN_KICKER * rain + WIND_KICKER * windy, 0.0)
    share = RAIN_SHARE.get(position, 0) * rain + WIND_SHARE.get(position, 0) * windy
    if source == "Props":
        share *= PROPS_WEATHER_SHARE
    elif source == "Matchup model":              # it already includes the weather
        share = 0
    return points * (1 + share)


def model_players(latest):
    """Lookup tables from the matchup model's latest.json."""
    if not latest:
        return {}, {}
    projected = {(normalize_name(p["name"]), team_code(p["team"])): p["dk"]
                 for p in latest.get("players", []) if "dk" in p}
    out = {(normalize_name(p["name"]), team_code(p["team"])): p["why"]
           for p in latest.get("unavailable", [])}
    return projected, out


def project_players(players, events, weather=None, latest=None):
    """Add projection, source and sd to every player (new list).

    ``weather`` maps a game ("AWAY@HOME") to {"rain": bool, "wind": mph}.
    ``latest`` is the matchup model's output. It fills in for players without
    props, and anyone it lists as unavailable is projected at zero.

    Sources: "Props", "Game line" (DST, K), "Season average", and "No props":
    the player's game was scanned but no book posted a line for him, which
    usually means he is out or barely plays, so he is projected at zero.
    """
    implied, props, posted = {}, {}, {}
    modelled, ruled_out = model_players(latest)
    for event in events:
        game = event_game(event)
        implied[game] = game_lines(event)
        props[game] = event_props(event)
        posted[game] = {market for m in props[game].values() for market in m}

    result = []
    for player in players:
        position, game = player["position"], player["game"]
        totals = implied.get(game, {})
        points, source = None, None
        if position == "DST" and totals.get(player["opponent"]) is not None:
            points = DST_FIT[0] + DST_FIT[1] * totals[player["opponent"]]
            source = "Game line"
        elif position == "K" and totals.get(player["team"]) is not None:
            points = KICKER_FIT[0] + KICKER_FIT[1] * totals[player["team"]]
            source = "Game line"
            if player["average"] <= 0:
                points, source = 0.0, "No props"
        elif position not in ("DST", "K"):
            quotes = props.get(game, {}).get(normalize_name(player["name"]))
            if quotes:
                points = points_from_props(position, quotes)
                source = "Props"
            elif posted.get(game, set()) >= CORE_MARKETS.get(position, RUSH_REC):
                points, source = 0.0, "No props"
        who = (normalize_name(player["name"]), player["team"])
        spread = None
        if position not in ("DST", "K") and who in ruled_out:
            points, source = 0.0, ruled_out[who]
        elif points is None and who in modelled:
            points, source = modelled[who]["mean"], "Matchup model"
            spread = modelled[who]["sd"]
        if points is None:
            points, source = player["average"], "Season average"
        points = weather_adjusted(max(points, 0.0), position, source,
                                  (weather or {}).get(game))
        a, b = SD_FIT.get(position, (4.0, 0.3))
        result.append({**player, "projection": round(points, 2), "source": source,
                       "sd": (spread or round(a + b * points, 2)) if points else 0.0})
    return result


# ---------------- LINEUPS ----------------

def lineup_spread(picks):
    """Standard deviation of a lineup; picks are (player, multiplier)."""
    variance = 0.0
    for i, (a, ma) in enumerate(picks):
        variance += (ma * a["sd"]) ** 2
        for b, mb in picks[i + 1:]:
            same, versus = CORRELATION.get(frozenset((a["position"], b["position"])), (0, 0))
            rho = (same if a["team"] == b["team"]
                   else versus if a["game"] and a["game"] == b["game"] else 0)
            variance += 2 * rho * ma * a["sd"] * mb * b["sd"]
    return math.sqrt(max(variance, 0.0))


def _slot_classic(chosen):
    """Order players into DraftKings slots; the latest kickoff goes in FLEX."""
    latest = lambda p: (p["kickoff"] or datetime.min, -p["salary"])
    groups = {pos: sorted((p for p in chosen if p["position"] == pos), key=latest)
              for pos in CLASSIC_COUNTS}
    extra = next(pos for pos in ("RB", "WR", "TE")
                 if len(groups[pos]) > CLASSIC_COUNTS[pos][0])
    flex = groups[extra].pop()
    order = (groups["QB"] + groups["RB"] + groups["WR"] + groups["TE"] + [flex] + groups["DST"])
    return list(zip(CLASSIC_SLOTS, order))


def optimize(players, mode="classic", count=1, stack=0, bring_back=0,
             randomness=0.0, max_exposure=1.0, min_unique=1, locks=(),
             excludes=(), avoid_own_dst=True, rank_by="projection", seed=7,
             cheap_captain=False):
    """Best lineups under DraftKings rules, as a list of dicts.

    ``stack`` = WR/TE from the QB's team, ``bring_back`` = RB/WR/TE from the
    QB's opponent (Classic only). ``randomness`` (0-1) shakes projections by
    that share of each player's sd between lineups. ``rank_by`` is
    "projection" or "ceiling". ``cheap_captain`` makes sure a Showdown set of
    two or more includes a lineup whose captain costs at most CHEAP_CAPTAIN of
    the first lineup's captain. Fewer than ``count`` lineups come back when the
    settings leave no more; none when they are impossible.
    """
    locks, excludes = set(locks), set(excludes)
    pool = [p for p in players if p["key"] not in excludes
            and (p["projection"] > 0 or p["key"] in locks)]
    if mode == "classic":
        pool = [p for p in pool if p["position"] in CLASSIC_COUNTS]
        entries = [(p, 1.0) for p in pool]
        size = len(CLASSIC_SLOTS)
    else:
        entries = ([(p, 1.0) for p in pool]
                   + [(p, 1.5) for p in pool if p["cpt_id"] and p["cpt_salary"]])
        size = len(SHOWDOWN_SLOTS)
    if len(pool) < size:
        return []

    total = len(entries)
    rows, lows, highs = [], [], []

    def add(test, low, high):
        rows.append(np.array([float(test(p, m)) for p, m in entries]))
        lows.append(low)
        highs.append(high)

    add(lambda p, m: p["cpt_salary"] if m > 1 else p["salary"], 0, SALARY_CAP)
    add(lambda p, m: 1, size, size)
    teams = sorted({p["team"] for p in pool})
    if mode == "classic":
        for position, (low, high) in CLASSIC_COUNTS.items():
            add(lambda p, m: p["position"] == position, low, high)
        for team in teams:
            add(lambda p, m: p["team"] == team, 0, MAX_FROM_TEAM)
        for game in slate_games(pool):               # players from 2+ games
            add(lambda p, m: p["game"] == game, 0, size - 1)
        for team in teams:
            opponents = {p["opponent"] for p in pool if p["team"] == team}
            is_qb = lambda p: p["position"] == "QB" and p["team"] == team
            if stack:
                add(lambda p, m: (p["position"] in ("WR", "TE") and p["team"] == team)
                    - stack * is_qb(p), 0, np.inf)
            if bring_back:
                add(lambda p, m: (p["position"] in ("RB", "WR", "TE")
                                  and p["team"] in opponents)
                    - bring_back * is_qb(p), 0, np.inf)
            if avoid_own_dst:
                add(lambda p, m: size * (p["position"] == "DST" and p["team"] == team)
                    + (p["position"] != "DST" and p["team"] in opponents), 0, size)
    else:
        add(lambda p, m: m > 1, 1, 1)
        for player in pool:
            add(lambda p, m: p["key"] == player["key"], 0, 1)
        for team in teams:                           # at least one from each side
            add(lambda p, m: p["team"] == team, 0, size - 1)
    for key in locks:
        add(lambda p, m: p["key"] == key, 1, 1)

    rng = np.random.default_rng(seed)
    base = np.array([p["projection"] * m for p, m in entries])
    sds = np.array([p["sd"] for p, _ in entries])
    limit = max(1, math.floor(max_exposure * count + 1e-9))
    # Ranking by ceiling needs a wider set to choose from.
    target = count if rank_by == "projection" else min(count * 3, count + 30)
    limit_built = max(1, math.floor(max_exposure * target + 1e-9))
    keys = np.array([p["key"] for p, _ in entries])
    multipliers = np.array([m for _, m in entries])
    chosen_rows = []

    def build(usage, most, captain_most=None):
        """Solve for one more lineup that no player's exposure limit blocks."""
        objective = base
        if randomness:
            noise = {p["key"]: rng.standard_normal() for p in pool}
            objective = base + randomness * sds * multipliers * np.array(
                [noise[k] for k in keys])
        upper = np.array([float(k in locks or usage.get(k, 0) < most) for k in keys])
        if captain_most is not None:
            upper *= [m == 1 or p["cpt_salary"] <= captain_most for p, m in entries]
        solution = milp(
            -objective, integrality=np.ones(total), bounds=Bounds(0, upper),
            constraints=LinearConstraint(
                np.vstack(rows + chosen_rows),
                lows + [0] * len(chosen_rows),
                highs + [size - max(1, min_unique)] * len(chosen_rows)),
            options={"time_limit": 10},
        )
        if solution.x is None:
            return None
        chosen_rows.append((solution.x > 0.5).astype(float))
        picks = [entry for entry, x in zip(entries, solution.x) if x > 0.5]
        if mode == "classic":
            slots = _slot_classic([p for p, _ in picks])
        else:
            captain = next(p for p, m in picks if m > 1)
            others = sorted((p for p, m in picks if m == 1), key=lambda p: -p["salary"])
            slots = list(zip(SHOWDOWN_SLOTS, [captain] + others))
        mean = sum(p["projection"] * m for p, m in picks)
        return {
            "slots": slots,
            "salary": sum(p["cpt_salary"] if m > 1 else p["salary"] for p, m in picks),
            "projection": mean,
            "ceiling": mean + 1.28 * lineup_spread(picks),   # about a 1-in-10 game
            "keys": {p["key"] for p, _ in picks},
        }

    def count_use(usage, lineup):
        for key in lineup["keys"]:
            usage[key] = usage.get(key, 0) + 1

    built, used = [], {}
    while len(built) < target:
        lineup = build(used, limit_built)
        if lineup is None:
            break
        built.append(lineup)
        count_use(used, lineup)

    built.sort(key=lambda lineup: -lineup[rank_by])
    final, final_used = [], {}
    for lineup in built:
        if len(final) < count and all(
                final_used.get(k, 0) < limit for k in lineup["keys"] - locks):
            final.append(lineup)
            count_use(final_used, lineup)
    while len(final) < count:                        # top up within the limits
        lineup = build(final_used, limit)
        if lineup is None:
            break
        final.append(lineup)
        count_use(final_used, lineup)
    final.sort(key=lambda lineup: -lineup[rank_by])
    if cheap_captain and mode == "showdown" and len(final) >= 2:
        def captain_cost(lineup):
            return lineup["slots"][0][1]["cpt_salary"]

        most = CHEAP_CAPTAIN * captain_cost(final[0])
        if min(captain_cost(lineup) for lineup in final) > most:
            others = {}
            for lineup in final[:-1]:
                count_use(others, lineup)
            swap = build(others, limit, most)
            if swap:
                final[-1] = swap                 # it takes the weakest one's place
    return final


def upload_csv(lineups):
    """CSV in the layout of DraftKings' lineup upload page."""
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([slot for slot, _ in lineups[0]["slots"]])
    for lineup in lineups:
        writer.writerow([
            f'{p["name"]} ({p["cpt_id"] if slot == "CPT" else p["id"]})'
            for slot, p in lineup["slots"]
        ])
    return out.getvalue()
