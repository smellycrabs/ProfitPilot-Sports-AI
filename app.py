
import sqlite3
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import json
import dfs_tab
import matchups_tab
import value_tab
from betting import (
    GAME_LINE_MARKETS,
    GAME_PROP_MARKETS,
    NFL_PLAYER_PROP_MARKETS,
    american_odds as american_from_decimal,
    DEVIG_METHODS,
    best_prices,
    closing_line_value,
    consensus_probability,
    has_started,
    market_group,
    market_label,
    merge_event_markets,
    screen_prices,
    suggest_parlays,
)

st.set_page_config(
    page_title="ProfitPilot Sports AI",
    page_icon="🏆",
    layout="wide"
)

API = "https://api.the-odds-api.com/v4"
DB = "profitpilot_sports.db"

SPORTS = {
    "NFL": "americanfootball_nfl",
    "College Football": "americanfootball_ncaaf",
    "NBA": "basketball_nba",
    "College Basketball": "basketball_ncaab",
    "MLB": "baseball_mlb",
    "NHL": "icehockey_nhl",
    "Premier League": "soccer_epl",
    "MLS": "soccer_usa_mls",
    "Champions League": "soccer_uefa_champs_league",
    "ATP Tennis": "tennis_atp",
    "WTA Tennis": "tennis_wta"
}

MARKETS = {
    "Moneyline": "h2h",
    "Spread": "spreads",
    "Over / Under": "totals"
}

PROPS = [
    "player_points",
    "player_rebounds",
    "player_assists",
    "player_threes",
    "player_blocks",
    "player_steals",
    "player_pass_yds",
    "player_pass_tds",
    "player_pass_completions",
    "player_pass_attempts",
    "player_pass_interceptions",
    "player_rush_yds",
    "player_rush_attempts",
    "player_rush_reception_yds",
    "player_receptions",
    "player_reception_yds",
    "player_anytime_td",
    "batter_hits",
    "batter_total_bases",
    "batter_home_runs",
    "pitcher_strikeouts",
    "player_shots_on_goal"
]

# ---------------- DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: radial-gradient(
        ellipse at 15% 0%,
        #16314b 0%,
        #091625 48%,
        #060d17 100%
    );
    color: #edf4fb;
}

[data-testid="stSidebar"] {
    background: #0b1726;
    border-right: 1px solid #294158;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.3rem;
}

h1, h2, h3 {
    color: #f4f8fc !important;
}

div[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #14283d,
        #0d1b2c
    );
    border: 1px solid #29435a;
    padding: 15px;
    border-radius: 15px;
}

div[data-testid="stMetricLabel"] {
    color: #a9bdd0;
}

div[data-testid="stMetricValue"] {
    color: #f4f8fc;
}

.stButton > button,
.stFormSubmitButton > button {
    background: #1c8067;
    color: white;
    border: 1px solid #3b987f;
    border-radius: 10px;
    font-weight: 700;
    min-height: 2.6rem;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #269a7c;
    color: white;
}

.pp-hero {
    background: linear-gradient(
        115deg,
        #17344c,
        #0c1e2f
    );
    border: 1px solid #2a4961;
    padding: 24px;
    border-radius: 18px;
    margin-bottom: 18px;
}

.pp-kicker {
    color: #62dfb4;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: .16em;
}

.pp-sub {
    color: #b7c8d8;
}

.pp-card {
    background: linear-gradient(
        145deg,
        #13263a,
        #0d1b2b
    );
    border: 1px solid #294158;
    border-radius: 15px;
    padding: 16px;
    margin: 8px 0;
}

.pp-muted {
    color: #9db0c5;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- DATABASE ----------------

def db_setup():
    with sqlite3.connect(DB) as c:
        c.execute("""
        CREATE TABLE IF NOT EXISTS paper_bets(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            sport TEXT,
            event TEXT,
            bet_type TEXT,
            selection TEXT,
            odds INTEGER,
            stake REAL,
            potential_profit REAL,
            status TEXT DEFAULT 'OPEN',
            result TEXT,
            actual_profit REAL
        )
        """)


    # Columns for closing-line value (CLV) tracking; added in place so
    # existing journals keep working.
    clv_columns = {
        "event_id": "TEXT",
        "market": "TEXT",
        "selection_key": "TEXT",
        "bookmaker_key": "TEXT",
        "commence_time": "TEXT",
        "fair_prob": "REAL",
        "close_fair_prob": "REAL",
        "close_captured_at": "TEXT",
    }
    with sqlite3.connect(DB) as c:
        existing = {
            row[1] for row in c.execute("PRAGMA table_info(paper_bets)")
        }
        for column, kind in clv_columns.items():
            if column not in existing:
                c.execute(
                    f"ALTER TABLE paper_bets ADD COLUMN {column} {kind}"
                )


db_setup()


# ---------------- ODDS CALCULATIONS ----------------

def dec(odds):
    odds = int(odds)

    if odds == 0:
        raise ValueError("American odds cannot be zero.")

    if odds > 0:
        return 1 + odds / 100

    return 1 + 100 / abs(odds)


def implied(odds):
    return 100 / dec(odds)


def profit(stake, odds):
    return float(stake) * (dec(odds) - 1)


# ---------------- API CONNECTION ----------------

def api_get(path, key, params=None):
    p = dict(params or {})
    p["apiKey"] = key

    r = requests.get(
        API + path,
        params=p,
        timeout=25
    )

    try:
        data = r.json()
    except Exception:
        data = {}

    if r.status_code != 200:
        raise RuntimeError(
            f"Odds API {r.status_code}: "
            f"{data.get('message', r.text)}"
        )

    return data, r.headers


def get_odds(key, sport, market):
    return api_get(
        f"/sports/{sport}/odds",
        key,
        {
            "regions": "us",
            "markets": market,
            "oddsFormat": "american",
            "dateFormat": "iso"
        }
    )


def get_scores(key, sport):
    return api_get(
        f"/sports/{sport}/scores",
        key,
        {"daysFrom": 1}
    )


def get_props(key, sport, event, market):
    return api_get(
        f"/sports/{sport}/events/{event}/odds",
        key,
        {
            "regions": "us",
            "markets": market,
            "oddsFormat": "american",
            "dateFormat": "iso"
        }
    )


def flatten(events):
    rows = []

    for e in events:
        for b in e.get("bookmakers", []):
            for m in b.get("markets", []):
                for o in m.get("outcomes", []):
                    rows.append({
                        "event_id": e.get("id"),
                        "event": (
                            f'{e.get("away_team", "Away")} @ '
                            f'{e.get("home_team", "Home")}'
                        ),
                        "bookmaker": b.get("title"),
                        "player": o.get("description"),
                        "selection": o.get("name"),
                        "line": o.get("point"),
                        "odds": o.get("price")
                    })

    return pd.DataFrame(rows)


def start_text(value):
    try:
        return datetime.fromisoformat(
            value.replace("Z", "+00:00")
        ).strftime("%a, %b %d • %I:%M %p UTC")
    except Exception:
        return "Start time unavailable"


# ---------------- PAPER TRACKER ----------------

def bets_df():
    with sqlite3.connect(DB) as c:
        return pd.read_sql_query(
            "SELECT * FROM paper_bets ORDER BY id DESC",
            c
        )


def add_bet(sport, event, kind, selection, odds, stake, meta=None):
    odds = int(odds)
    stake = float(stake)
    meta = meta or {}

    if odds == 0 or stake <= 0:
        raise ValueError(
            "Odds must not be zero and stake must be positive."
        )

    with sqlite3.connect(DB) as c:
        c.execute("""
        INSERT INTO paper_bets(
            created_at,
            sport,
            event,
            bet_type,
            selection,
            odds,
            stake,
            potential_profit,
            status,
            event_id,
            market,
            selection_key,
            bookmaker_key,
            commence_time,
            fair_prob
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now(timezone.utc).isoformat(),
            sport,
            event,
            kind,
            selection,
            odds,
            stake,
            profit(stake, odds),
            meta.get("event_id"),
            meta.get("market"),
            json.dumps(meta["selection_key"]) if meta.get("selection_key") else None,
            meta.get("bookmaker_key"),
            meta.get("commence_time"),
            meta.get("fair_prob"),
        ))


def record_closing_consensus(events, devig="additive", book_weights=None):
    """Store the latest pre-game consensus for open tracked picks.

    Each scan before kickoff overwrites the previous value, so the last scan
    before the game starts becomes the closing-line estimate used for CLV.
    """
    by_id = {
        event["id"]: event for event in events
        if event.get("id") and not has_started(event)
    }
    if not by_id:
        return 0
    updated = 0
    with sqlite3.connect(DB) as c:
        rows = c.execute(
            """
            SELECT id, event_id, selection_key
            FROM paper_bets
            WHERE status='OPEN' AND selection_key IS NOT NULL
            """
        ).fetchall()
        for bet_id, event_id, key_json in rows:
            event = by_id.get(event_id)
            if event is None:
                continue
            probability = consensus_probability(
                event, tuple(json.loads(key_json)),
                devig=devig, book_weights=book_weights,
            )
            if probability is None:
                continue
            c.execute(
                """
                UPDATE paper_bets
                SET close_fair_prob=?, close_captured_at=?
                WHERE id=?
                """,
                (probability, datetime.now(timezone.utc).isoformat(), bet_id),
            )
            updated += 1
    return updated


def settle(bet_id, result):
    with sqlite3.connect(DB) as c:
        row = c.execute(
            """
            SELECT stake, odds
            FROM paper_bets
            WHERE id=? AND status='OPEN'
            """,
            (int(bet_id),)
        ).fetchone()

        if row:
            stake, odds = row

            if result == "WIN":
                pnl = profit(stake, odds)
            elif result == "LOSS":
                pnl = -stake
            else:
                pnl = 0

            c.execute("""
            UPDATE paper_bets
            SET status='SETTLED',
                result=?,
                actual_profit=?
            WHERE id=?
            """, (result, pnl, int(bet_id)))


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 🏆 ProfitPilot")
    st.caption("SPORTS INTELLIGENCE TERMINAL")

    st.divider()

    saved_key = (
        st.secrets.get("ODDS_API_KEY", "")
        if hasattr(st, "secrets")
        else ""
    )

    api_key = st.text_input(
        "The Odds API key",
        value=saved_key,
        type="password",
        help="Recommended: Streamlit Settings → Secrets."
    )

    st.caption(
        "Live data is read-only. "
        "No sportsbook login is used."
    )

    st.divider()

    sport_name = st.selectbox(
        "Sport / league",
        list(SPORTS)
    )

    market_name = st.selectbox(
        "Odds market",
        list(MARKETS)
    )

    sport = SPORTS[sport_name]
    market = MARKETS[market_name]

    load = st.button(
        "↻  Load latest games",
        use_container_width=True
    )


# ---------------- HEADER ----------------

st.markdown("""
<div class="pp-hero">
<div class="pp-kicker">
SPORTS RESEARCH • PAPER TRACKING
</div>

<h1 style="margin:7px 0">
🏆 ProfitPilot Sports AI
</h1>

<div class="pp-sub">
Research matchups. Compare prices.
Track decisions — without placing real-money bets.
</div>
</div>
""", unsafe_allow_html=True)


# ---------------- LOAD LIVE DATA ----------------

cache = f"events::{sport}::{market}"

if load:

    if not api_key:
        st.warning("Add your API key in the sidebar.")

    else:

        with st.spinner("Loading current odds..."):

            try:
                data, headers = get_odds(
                    api_key,
                    sport,
                    market
                )

                st.session_state[cache] = data

                st.session_state[
                    f"quota::{sport}"
                ] = headers.get(
                    "x-requests-remaining",
                    "—"
                )

                st.success(
                    f"Loaded {len(data)} games."
                )

            except Exception as e:
                st.error(str(e))


events = st.session_state.get(cache, [])

df = (
    flatten(events)
    if events
    else pd.DataFrame()
)


# ---------------- DASHBOARD METRICS ----------------

a, b, c, d = st.columns(4)

a.metric("League", sport_name)
b.metric("Games loaded", len(events))
c.metric("Market", market_name)

d.metric(
    "API requests left",
    st.session_state.get(
        f"quota::{sport}",
        "—"
    )
)


# ---------------- NAVIGATION ----------------

games_tab, picks_tab, best_tab, matchup_tab, draft_tab, props_tab, analyzer_tab, parlay_tab, tracker_tab = st.tabs([
    "🏟️ Games & Odds",
    "🏈 NFL Picks",
    "💵 Best Bets",
    "🔬 Matchups",
    "🧢 DraftKings Lineups",
    "🎯 Player Props",
    "📊 Bet Analyzer",
    "➕ Parlay Lab",
    "📒 Paper Tracker"
])


# =====================================================
# GAMES AND ODDS
# =====================================================

with games_tab:

    st.subheader("Matchups")

    st.caption(
        "A single card per game. Expand it to compare "
        "the available sportsbook prices."
    )

    if not api_key:

        st.info(
            "Enter your API key in the sidebar "
            "to load live odds."
        )

    elif not events:

        st.info(
            "Tap Load latest games in the sidebar."
        )

    else:

        query = st.text_input(
            "Search teams",
            placeholder="Type a team name..."
        )

        filtered = [
            e for e in events
            if not query or query.lower() in (
                e.get("home_team", "") + " " +
                e.get("away_team", "")
            ).lower()
        ]

        if not filtered:
            st.warning(
                "No matchups match that search."
            )

        for e in filtered:

            matchup = (
                f'{e.get("away_team", "Away")} @ '
                f'{e.get("home_team", "Home")}'
            )

            part = df[
                df.event_id == e.get("id")
            ]

            x, y, z = st.columns([4, 2, 2])

            with x:

                st.markdown(
                    '<div class="pp-card">',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"**{e.get('away_team', 'Away')}**"
                )

                st.markdown(
                    "<span class='pp-muted'>AT</span>",
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"**{e.get('home_team', 'Home')}**"
                )

                st.caption(
                    start_text(
                        e.get("commence_time", "")
                    )
                )

                st.markdown(
                    "</div>",
                    unsafe_allow_html=True
                )

            y.metric(
                "Sportsbooks",
                part.bookmaker.nunique()
                if not part.empty else 0
            )

            z.metric(
                "Selections",
                part.selection.nunique()
                if not part.empty else 0
            )

            with st.expander(
                f"Compare prices • {matchup}"
            ):

                if part.empty:

                    st.info(
                        "No prices returned for this game."
                    )

                else:

                    view = part[
                        [
                            "bookmaker",
                            "selection",
                            "line",
                            "odds"
                        ]
                    ].rename(columns={
                        "bookmaker": "Sportsbook",
                        "selection": "Selection",
                        "line": "Line",
                        "odds": "American odds"
                    })

                    st.dataframe(
                        view,
                        use_container_width=True,
                        hide_index=True
                    )

    st.divider()

    st.markdown("#### Live and recent scores")

    if st.button("Load scores"):

        if not api_key:
            st.warning("Enter your API key first.")

        else:

            try:
                score_data, _ = get_scores(
                    api_key,
                    sport
                )

                st.session_state[
                    f"scores::{sport}"
                ] = score_data

            except Exception as e:
                st.error(str(e))

    scores = st.session_state.get(
        f"scores::{sport}",
        []
    )

    if scores:

        rows = []

        for e in scores:

            sc = {
                x.get("name"): x.get("score")
                for x in e.get("scores", [])
            }

            rows.append({
                "Matchup": (
                    f'{e.get("away_team")} @ '
                    f'{e.get("home_team")}'
                ),
                "Away": sc.get(
                    e.get("away_team"),
                    "—"
                ),
                "Home": sc.get(
                    e.get("home_team"),
                    "—"
                ),
                "Final": e.get(
                    "completed",
                    False
                )
            })

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.caption("Scores not loaded yet.")


# =====================================================
# NFL PICKS: GAME LINES, GAME PROPS, PLAYER PROPS
# =====================================================

NFL_KEY = "americanfootball_nfl"

# Odds API cost: each region, or each group of up to 10 named bookmakers,
# counts once per market. The presets with Pinnacle cost the same as one or
# two regions but add a sharp reference line.
SHARP_PLUS_US = (
    "pinnacle,draftkings,fanduel,betmgm,williamhill_us,"
    "betrivers,fanatics,bovada,lowvig,betonlineag"
)
SHARP_PLUS_US_WIDE = SHARP_PLUS_US + (
    ",circasports,betfair_ex_eu,espnbet,hardrockbet,ballybet,"
    "betparx,fliff,mybookieag,betus,novig"
)
REGION_OPTIONS = {
    "US books + Pinnacle sharp line (1× credits)": {
        "bookmakers": SHARP_PLUS_US, "units": 1,
    },
    "20 books incl. Pinnacle, Circa, Betfair (2× credits)": {
        "bookmakers": SHARP_PLUS_US_WIDE, "units": 2,
    },
    "US sportsbooks (1× credits)": {"regions": "us", "units": 1},
    "US + extra US sportsbooks (2× credits)": {"regions": "us,us2", "units": 2},
}


def nfl_event_label(event):
    return (
        f'{event.get("away_team", "Away")} @ '
        f'{event.get("home_team", "Home")} — '
        f'{start_text(event.get("commence_time", ""))}'
    )


def pick_id(pick):
    return f'{pick["event_id"]}|{pick["bookmaker_key"]}|{pick["selection_key"]}'


def parlay_id(parlay):
    return parlay["bookmaker"] + "||" + "||".join(
        pick_id(leg) for leg in parlay["legs"]
    )


def parlay_text(parlay):
    return " + ".join(
        f'{leg["selection"]} [{leg["event"]}]'
        for leg in parlay["legs"]
    )


with picks_tab:

    st.subheader("NFL picks: lines, game props & player props")
    st.caption(
        "Price-screening only: each price is compared with the no-vig "
        "consensus of other sportsbooks for the same player, team, side "
        "and line. This is not a game-prediction model or a guarantee "
        "of value."
    )

    flash = st.session_state.pop("nfl_picks_flash", None)
    if flash:
        st.success(flash)

    scan = st.session_state.setdefault(
        "nfl_scan",
        {"lines": [], "props": {}, "errors": [], "remaining": "—"},
    )

    if not api_key:
        st.info("Add your Odds API key in the sidebar to scan NFL markets.")

    else:
        region_name = st.radio(
            "Sportsbooks to compare",
            list(REGION_OPTIONS),
            horizontal=True,
            key="nfl_regions",
            help=(
                "Pinnacle's prices are the most accurate public reference for "
                "game lines, so the Pinnacle presets give the best consensus "
                "at no extra cost. Caesars, Circa and Fanatics need a paid "
                "Odds API plan; books you can't access are simply skipped."
            ),
        )
        book_params = {
            key: value for key, value in REGION_OPTIONS[region_name].items()
            if key != "units"
        }
        region_count = REGION_OPTIONS[region_name]["units"]

        # ---------- Step 1: games and main lines ----------
        st.markdown("##### 1 · Games & main lines")
        line_markets = st.multiselect(
            "Main markets",
            list(GAME_LINE_MARKETS),
            default=list(GAME_LINE_MARKETS),
            format_func=market_label,
            key="nfl_line_markets",
        )
        line_cost = max(len(line_markets), 1) * region_count
        if st.button(
            f"Load NFL games & lines (≈{line_cost} credits)",
            key="nfl_load_lines",
        ):
            try:
                with st.spinner("Loading NFL games..."):
                    data, headers = api_get(
                        f"/sports/{NFL_KEY}/odds",
                        api_key,
                        {
                            **book_params,
                            "markets": ",".join(line_markets or ["h2h"]),
                            "oddsFormat": "american",
                            "dateFormat": "iso",
                        },
                    )
                scan.update({
                    "lines": data if isinstance(data, list) else [],
                    "props": {},
                    "errors": [],
                    "remaining": headers.get("x-requests-remaining", "—"),
                })
                st.session_state["nfl_picks_flash"] = (
                    f'Loaded {len(scan["lines"])} NFL games.'
                )
                st.rerun()
            except Exception as error:
                st.error(str(error))

        upcoming = [
            event for event in scan["lines"]
            if event.get("id") and not has_started(event)
        ]
        live_count = len(scan["lines"]) - len(upcoming)

        # ---------- Step 2: props per game ----------
        if scan["lines"]:
            st.markdown("##### 2 · Props for selected games")
            if not upcoming:
                st.info("All loaded games have started; props are only scanned pre-game.")
            else:
                game_ids = [event["id"] for event in upcoming]
                game_labels = {event["id"]: nfl_event_label(event) for event in upcoming}
                chosen_games = st.multiselect(
                    "Games",
                    game_ids,
                    default=game_ids[:3],
                    format_func=lambda event_id: game_labels[event_id],
                    key="nfl_prop_games",
                )
                g1, g2 = st.columns(2)
                with g1:
                    player_markets = st.multiselect(
                        "Player props",
                        list(NFL_PLAYER_PROP_MARKETS),
                        default=[
                            "player_pass_yds",
                            "player_rush_yds",
                            "player_reception_yds",
                            "player_receptions",
                        ],
                        format_func=market_label,
                        key="nfl_player_markets",
                    )
                with g2:
                    game_markets = st.multiselect(
                        "Game props",
                        list(GAME_PROP_MARKETS),
                        default=["team_totals"],
                        format_func=market_label,
                        key="nfl_game_markets",
                    )

                prop_markets = player_markets + game_markets
                prop_cost = len(chosen_games) * len(prop_markets) * region_count
                st.caption(
                    f"Up to {prop_cost} credits "
                    f"({len(chosen_games)} games × {len(prop_markets)} markets × "
                    f"{region_count} book group{'s' if region_count > 1 else ''}). "
                    f"Credits left: {scan.get('remaining', '—')}."
                )

                if st.button(
                    "Scan props",
                    disabled=not (chosen_games and prop_markets),
                    key="nfl_scan_props",
                ):
                    errors = []
                    progress = st.progress(0.0, text="Scanning props...")
                    for number, event_id in enumerate(chosen_games, start=1):
                        try:
                            data, headers = api_get(
                                f"/sports/{NFL_KEY}/events/{event_id}/odds",
                                api_key,
                                {
                                    **book_params,
                                    "markets": ",".join(prop_markets),
                                    "oddsFormat": "american",
                                    "dateFormat": "iso",
                                },
                            )
                            if isinstance(data, dict):
                                scan["props"][event_id] = data
                            scan["remaining"] = headers.get(
                                "x-requests-remaining",
                                scan.get("remaining", "—"),
                            )
                        except Exception as error:
                            errors.append(f"{game_labels[event_id]}: {error}")
                        progress.progress(
                            number / len(chosen_games),
                            text=f"Scanned {number} of {len(chosen_games)} games",
                        )
                    scan["errors"] = errors
                    st.session_state["nfl_picks_flash"] = (
                        f"Scanned props for {len(chosen_games) - len(errors)} "
                        f"of {len(chosen_games)} games."
                    )
                    st.rerun()

            for error in scan.get("errors", []):
                st.warning(error)

        # ---------- Step 3: screen ----------
        all_events = merge_event_markets(
            scan["lines"] + list(scan["props"].values())
        )

        if all_events:
            st.markdown("##### 3 · Screen prices")
            available_markets = sorted(
                {
                    market.get("key")
                    for event in all_events
                    for book in event.get("bookmakers", [])
                    for market in book.get("markets", [])
                    if market.get("key")
                },
                key=lambda key: (market_group(key), market_label(key)),
            )

            f1, f2, f3 = st.columns([2, 1, 1])
            with f1:
                skipped_markets = st.multiselect(
                    "Leave out markets",
                    available_markets,
                    format_func=market_label,
                    key="nfl_skip_markets",
                )
                screen_markets = [
                    key for key in available_markets
                    if key not in skipped_markets
                ]
            with f2:
                minimum_edge = st.slider(
                    "Minimum estimated EV per $1",
                    min_value=0.0,
                    max_value=10.0,
                    value=3.0,
                    step=0.5,
                    format="%.1f%%",
                    key="minimum_pick_ev",
                )
            with f3:
                reference_books = st.number_input(
                    "Minimum other books in consensus",
                    min_value=2,
                    max_value=10,
                    value=3,
                    step=1,
                    key="pick_reference_books",
                )

            with st.expander("Advanced accuracy settings"):
                a1, a2 = st.columns(2)
                with a1:
                    devig_method = st.selectbox(
                        "Remove the bookmaker margin with",
                        DEVIG_METHODS,
                        format_func={
                            "additive": "Additive / Shin (best on NFL data)",
                            "multiplicative": "Multiplicative (old default)",
                            "power": "Power",
                            "conservative": "Most conservative of all three",
                        }.get,
                        key="nfl_devig",
                    )
                    sharp_weighting = st.toggle(
                        "Weight sharp books (Pinnacle, Circa, Betfair) more on game lines",
                        value=True,
                        key="nfl_sharp_weights",
                    )
                with a2:
                    convert_spreads = st.toggle(
                        "Use nearby spread/total lines via NFL key numbers",
                        value=True,
                        key="nfl_convert_lines",
                    )
                    stale_minutes = st.number_input(
                        "Ignore quotes older than the freshest by (minutes)",
                        min_value=5,
                        max_value=240,
                        value=30,
                        step=5,
                        key="nfl_stale_minutes",
                    )
                st.caption(
                    "Defaults come from tests on 5,487 NFL closing lines and a "
                    "market simulation; see research/FINDINGS.md in the repo."
                )
            weights = None if sharp_weighting else {}

            candidates = [] if not screen_markets else screen_prices(
                all_events,
                markets=screen_markets,
                min_ev=minimum_edge / 100,
                min_reference_books=int(reference_books),
                devig=devig_method,
                book_weights=weights,
                stale_minutes=int(stale_minutes),
                convert_lines=convert_spreads,
            )
            captured = record_closing_consensus(
                all_events, devig=devig_method, book_weights=weights
            )
            if captured:
                st.caption(
                    f"Updated the pre-game consensus for {captured} tracked "
                    "pick(s); the last scan before kickoff becomes the closing "
                    "line in the paper tracker."
                )
            recommendations = best_prices(candidates)
            parlays = suggest_parlays(candidates)

            if live_count:
                st.caption(
                    f"{live_count} game(s) already in progress were left out; "
                    "live prices update unevenly across books."
                )

            if not recommendations:
                st.info(
                    "No picks meet this threshold. A price needs enough other "
                    "books offering the same player, side and line to build a "
                    "consensus; the scan will not invent picks."
                )
            else:
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Game": pick["event"],
                            "Kickoff": start_text(pick.get("commence_time") or ""),
                            "Type": pick["bet_type"],
                            "Pick": pick["selection"],
                            "Best book": pick["bookmaker"],
                            "Odds": f'{pick["odds"]:+d}',
                            "Consensus win estimate": (
                                f'{pick["fair_probability"] * 100:.1f}%'
                            ),
                            "Books in consensus": (
                                f'{pick["reference_books"]}'
                                + (
                                    f' ({pick["converted_references"]} at nearby line)'
                                    if pick["converted_references"] else ""
                                )
                            ),
                            "Confidence": pick["confidence"],
                            "Push chance": (
                                f'{pick["push_probability"] * 100:.1f}%'
                                if pick["push_probability"] else "—"
                            ),
                            "Estimated EV / $1": (
                                f'{pick["expected_value"] * 100:+.1f}%'
                            ),
                        }
                        for pick in recommendations
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "Confidence: High = a sharp book (Pinnacle, Circa, Betfair) "
                    "plus 2+ other books agree on the fair price; Medium = a "
                    "sharp book or 4+ books; Low = fewer, softer books. In "
                    "testing, Low-confidence edges were the most overstated. "
                    "Props with only one side posted can't be de-vigged and "
                    "are skipped. Historical performance is not established."
                )

                picks_by_id = {pick_id(pick): pick for pick in recommendations}
                s1, s2 = st.columns([3, 1])
                with s1:
                    chosen_pick = st.selectbox(
                        "Paper-track a straight pick",
                        list(picks_by_id),
                        format_func=lambda key: (
                            f'{picks_by_id[key]["selection"]} • '
                            f'{picks_by_id[key]["event"]} @ '
                            f'{picks_by_id[key]["odds"]:+d} '
                            f'({picks_by_id[key]["bookmaker"]})'
                        ),
                        key="straight_pick_to_track",
                    )
                with s2:
                    straight_stake = st.number_input(
                        "Paper stake ($)",
                        min_value=0.01,
                        value=5.0,
                        step=1.0,
                        key="straight_pick_stake",
                    )
                if st.button("Save straight pick to paper tracker"):
                    pick = picks_by_id[chosen_pick]
                    add_bet(
                        "NFL",
                        pick["event"],
                        pick["bet_type"],
                        f'{pick["selection"]} @ {pick["bookmaker"]}',
                        pick["odds"],
                        straight_stake,
                        meta={
                            "event_id": pick["event_id"],
                            "market": pick["market"],
                            "selection_key": list(pick["selection_key"]),
                            "bookmaker_key": pick["bookmaker_key"],
                            "commence_time": pick["commence_time"],
                            "fair_prob": pick["fair_probability"],
                        },
                    )
                    st.session_state["nfl_picks_flash"] = (
                        "Straight pick saved to the paper tracker."
                    )
                    st.rerun()

            st.markdown("#### Suggested parlays")
            if not parlays:
                st.info(
                    "No parlays meet the current screen. A parlay needs "
                    "Medium/High-confidence value legs from different games "
                    "at the same sportsbook."
                )
            else:
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Book": parlay["bookmaker"],
                            "Legs": parlay_text(parlay),
                            "Combined odds": f'{parlay["american_odds"]:+d}',
                            "Estimated hit chance": (
                                f'{parlay["fair_probability"] * 100:.1f}%'
                            ),
                            "Estimated EV / $1": (
                                f'{parlay["expected_value"] * 100:+.1f}%'
                            ),
                        }
                        for parlay in parlays
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "Every leg is priced at the listed book, one leg per game, "
                    "and only Medium/High-confidence legs are used. The hit "
                    "chance multiplies leg estimates as if independent, so "
                    "errors in each leg compound."
                )

                parlays_by_id = {parlay_id(parlay): parlay for parlay in parlays}
                p1, p2 = st.columns([3, 1])
                with p1:
                    chosen_parlay = st.selectbox(
                        "Paper-track a suggested parlay",
                        list(parlays_by_id),
                        format_func=lambda key: (
                            f'{parlays_by_id[key]["bookmaker"]}: '
                            f'{parlay_text(parlays_by_id[key])}'
                        ),
                        key="parlay_to_track",
                    )
                with p2:
                    parlay_stake = st.number_input(
                        "Paper stake ($)",
                        min_value=0.01,
                        value=2.0,
                        step=1.0,
                        key="suggested_parlay_stake",
                    )
                if st.button("Save parlay to paper tracker"):
                    parlay = parlays_by_id[chosen_parlay]
                    add_bet(
                        "NFL",
                        f'NFL parlay ({parlay["bookmaker"]})',
                        "Parlay",
                        parlay_text(parlay),
                        american_from_decimal(parlay["decimal_odds"]),
                        parlay_stake,
                    )
                    st.session_state["nfl_picks_flash"] = (
                        "Parlay saved to the paper tracker."
                    )
                    st.rerun()


# =====================================================
# BEST BETS
# =====================================================

with best_tab:
    value_tab.render(api_key, api_get, SHARP_PLUS_US, st.session_state["nfl_scan"])


# =====================================================
# MATCHUPS
# =====================================================

with matchup_tab:
    matchups_tab.render()


# =====================================================
# DRAFTKINGS LINEUPS
# =====================================================

with draft_tab:
    dfs_tab.render(api_key, api_get, SHARP_PLUS_US, st.session_state["nfl_scan"])


# =====================================================
# PLAYER PROPS
# =====================================================

with props_tab:

    st.subheader("Player prop research")

    st.write(
        "Choose a game from the games loaded above, "
        "then query a supported player market."
    )

    if not api_key:

        st.info(
            "Add your API key to search player props."
        )

    elif not events:

        st.info(
            "Load games first using the sidebar."
        )

    else:

        choices = {
            (
                f'{e.get("away_team")} @ '
                f'{e.get("home_team")} — '
                f'{start_text(e.get("commence_time", ""))}'
            ): e.get("id")
            for e in events
            if e.get("id")
        }

        if choices:

            chosen = st.selectbox(
                "Matchup",
                list(choices)
            )

            prop = st.selectbox(
                "Prop market",
                PROPS
            )

            if st.button("Search player props"):

                try:

                    pdata, _ = get_props(
                        api_key,
                        sport,
                        choices[chosen],
                        prop
                    )

                    pdf = (
                        flatten([pdata])
                        if isinstance(pdata, dict)
                        else pd.DataFrame()
                    )

                    if pdf.empty:

                        st.info(
                            "No prop odds returned. Availability "
                            "depends on sport, event, bookmaker "
                            "and API plan."
                        )

                    else:

                        st.dataframe(
                            pdf[
                                [
                                    "bookmaker",
                                    "player",
                                    "selection",
                                    "line",
                                    "odds"
                                ]
                            ].rename(columns={
                                "bookmaker": "Sportsbook",
                                "player": "Player",
                                "selection": "Selection",
                                "line": "Line",
                                "odds": "American odds"
                            }),
                            use_container_width=True,
                            hide_index=True
                        )

                except Exception as e:
                    st.error(str(e))

        else:

            st.warning(
                "No event IDs were returned."
            )

    st.caption(
        "A missing prop market is not a player projection."
    )


# =====================================================
# BET ANALYZER
# =====================================================

with analyzer_tab:

    st.subheader("Bet price analyzer")

    st.write(
        "Compare the market's implied probability "
        "with an estimate you enter from your own research."
    )

    x, y = st.columns(2)

    with x:

        odds = st.number_input(
            "American odds",
            min_value=-10000,
            max_value=10000,
            value=110,
            step=5,
            key="an_odds"
        )

        stake = st.number_input(
            "Hypothetical stake ($)",
            min_value=.01,
            value=10.,
            step=1.,
            key="an_stake"
        )

    with y:

        estimate = st.slider(
            "Your estimated chance of winning",
            1,
            99,
            52,
            format="%d%%"
        )

        if odds:
            st.metric(
                "Odds-implied probability",
                f"{implied(odds):.1f}%"
            )

        else:
            st.error("Odds cannot be zero.")

    if odds:

        p = profit(stake, odds)

        ev = (
            estimate / 100 * p
            - (1 - estimate / 100) * stake
        )

        x, y, z = st.columns(3)

        x.metric(
            "Decimal odds",
            f"{dec(odds):.3f}"
        )

        y.metric(
            "Potential profit",
            f"${p:.2f}"
        )

        z.metric(
            "Estimated value",
            f"${ev:+.2f}"
        )

        st.progress(estimate / 100)

        if estimate > implied(odds):

            st.success(
                "Your estimate is above the break-even "
                "probability. The outcome is still uncertain."
            )

        else:

            st.warning(
                "Your estimate is at or below "
                "the odds-implied probability."
            )

    st.caption(
        "The app does not generate predictions. "
        "Expected value depends entirely on your estimate."
    )


# =====================================================
# PARLAY CALCULATOR
# =====================================================

with parlay_tab:

    st.subheader("Parlay calculator")

    st.caption(
        "Math-only tool. It does not create or submit "
        "a sportsbook bet."
    )

    count = st.number_input(
        "Number of legs",
        2,
        10,
        3,
        1
    )

    cols = st.columns(2)

    legs = []

    for i in range(int(count)):

        with cols[i % 2]:

            legs.append(
                st.number_input(
                    f"Leg {i+1} odds",
                    min_value=-10000,
                    max_value=10000,
                    value=-110,
                    step=5,
                    key=f"leg{i}"
                )
            )

    stake = st.number_input(
        "Hypothetical stake ($)",
        min_value=.01,
        value=5.,
        step=1.,
        key="parlay_stake"
    )

    if st.button("Calculate parlay", type="primary"):

        if any(v == 0 for v in legs):

            st.error(
                "Each leg needs non-zero odds."
            )

        else:

            combined = 1.

            for v in legs:
                combined *= dec(v)

            payout = stake * combined

            x, y, z = st.columns(3)

            x.metric(
                "Combined decimal odds",
                f"{combined:.3f}"
            )

            y.metric(
                "Potential payout",
                f"${payout:.2f}"
            )

            z.metric(
                "Potential profit",
                f"${payout-stake:.2f}"
            )

            st.caption(
                "Assumes independent legs. Correlated selections "
                "can change actual sportsbook pricing."
            )


# =====================================================
# PAPER TRACKER
# =====================================================

with tracker_tab:

    st.subheader("Paper betting journal")

    st.caption(
        "Hypothetical entries only. No funds are deposited, "
        "transferred, or wagered."
    )

    with st.expander(
        "＋ Add a paper bet",
        expanded=True
    ):

        with st.form(
            "new_bet",
            clear_on_submit=True
        ):

            c1, c2 = st.columns(2)

            with c1:

                s = st.selectbox(
                    "Sport",
                    list(SPORTS),
                    key="track_sport"
                )

                event = st.text_input(
                    "Game / event",
                    placeholder="Team A @ Team B"
                )

                kind = st.selectbox(
                    "Bet type",
                    [
                        "Moneyline",
                        "Player prop",
                        "Over / Under",
                        "Parlay",
                        "Spread"
                    ]
                )

            with c2:

                selection = st.text_input(
                    "Your selection",
                    placeholder="Team A moneyline"
                )

                price = st.number_input(
                    "American odds",
                    min_value=-10000,
                    max_value=10000,
                    value=-110,
                    step=5,
                    key="track_price"
                )

                amount = st.number_input(
                    "Paper stake ($)",
                    min_value=.01,
                    value=5.,
                    step=1.,
                    key="track_amount"
                )

            submitted = st.form_submit_button(
                "Save paper bet",
                use_container_width=True
            )

            if submitted:

                if not event.strip() or not selection.strip():

                    st.error(
                        "Enter the event and selection."
                    )

                elif price == 0:

                    st.error(
                        "Odds cannot be zero."
                    )

                else:

                    add_bet(
                        s,
                        event,
                        kind,
                        selection,
                        price,
                        amount
                    )

                    st.success(
                        "Paper entry saved."
                    )

                    st.rerun()

    bets = bets_df()

    if bets.empty:

        st.info(
            "No entries yet. Add a paper bet above."
        )

    else:

        settled = bets[
            bets.status == "SETTLED"
        ]

        opened = bets[
            bets.status == "OPEN"
        ]

        wins = int(
            (settled.result == "WIN").sum()
        )

        losses = int(
            (settled.result == "LOSS").sum()
        )

        net = (
            settled.actual_profit.fillna(0).sum()
            if not settled.empty
            else 0
        )

        clv = bets.apply(
            lambda row: closing_line_value(row.odds, row.close_fair_prob)
            if pd.notna(row.get("close_fair_prob")) else None,
            axis=1,
        ) if "close_fair_prob" in bets else pd.Series(dtype=float)
        bets["clv"] = clv
        tracked = bets["clv"].dropna()

        x, y, z, w, v = st.columns(5)

        v.metric(
            "Avg closing line value",
            f"{tracked.mean() * 100:+.1f}%" if len(tracked) else "—",
            help=(
                "How much better your price was than the last pre-game "
                "consensus. Across large samples it is the best early sign "
                "of a real edge; win/loss records need thousands of bets."
            ),
        )
        x.metric("Open entries", len(opened))
        y.metric("Wins", wins)

        z.metric(
            "Win rate",
            f"{wins/(wins+losses)*100:.1f}%"
            if wins + losses
            else "—"
        )

        w.metric(
            "Paper net P/L",
            f"${net:+.2f}"
        )

        if not opened.empty:

            labels = {
                (
                    f'#{int(r.id)} • {r.sport} • '
                    f'{r.event} • {r.selection}'
                ): int(r.id)
                for r in opened.itertuples()
            }

            chosen = st.selectbox(
                "Choose open entry",
                list(labels)
            )

            result = st.radio(
                "Result",
                ["WIN", "LOSS", "PUSH"],
                horizontal=True
            )

            if st.button("Settle selected entry"):

                settle(
                    labels[chosen],
                    result
                )

                st.success("Entry settled.")

                st.rerun()

        st.markdown("#### Bet history")

        hist = bets.copy()

        hist["created_at"] = pd.to_datetime(
            hist.created_at,
            errors="coerce"
        ).dt.strftime("%b %d, %Y")

        st.dataframe(
            hist[
                [
                    "id",
                    "created_at",
                    "sport",
                    "event",
                    "bet_type",
                    "selection",
                    "odds",
                    "stake",
                    "status",
                    "result",
                    "actual_profit",
                    "clv",
                ]
            ].assign(
                clv=lambda frame: frame.clv.map(
                    lambda value: f"{value * 100:+.1f}%" if pd.notna(value) else "—"
                )
            ).rename(columns={
                "id": "ID",
                "created_at": "Date",
                "sport": "Sport",
                "event": "Event",
                "bet_type": "Bet type",
                "selection": "Selection",
                "odds": "Odds",
                "stake": "Paper stake",
                "status": "Status",
                "result": "Result",
                "actual_profit": "Paper P/L",
                "clv": "CLV",
            }),
            use_container_width=True,
            hide_index=True
        )

        if len(tracked):
            st.caption(
                f"CLV is measured on {len(tracked)} pick(s) saved from the NFL "
                "Picks tab. Scan again shortly before kickoff to capture a "
                "closing line. Positive average CLV over a few hundred picks "
                "is a much faster signal than profit."
            )

        if not settled.empty:

            chart = settled.sort_values("id").copy()

            chart["Cumulative P/L"] = (
                chart.actual_profit.fillna(0).cumsum()
            )

            fig = px.area(
                chart,
                x="id",
                y="Cumulative P/L",
                markers=True,
                title="Cumulative paper performance"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#dce8f3",
                height=310,
                margin=dict(
                    l=10,
                    r=10,
                    t=55,
                    b=10
                ),
                xaxis_title="Settled entry",
                yaxis_title="Paper P/L ($)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "PROFITPILOT SPORTS AI • RESEARCH & PAPER TRACKING ONLY "
    "• No sportsbook connections • No automated real-money bets "
    "• No guaranteed outcomes"
)
