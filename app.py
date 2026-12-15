
import sqlite3
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from betting import (
    american_odds as american_from_decimal,
    recommend_moneyline_bets,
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
    "player_rush_yds",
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


def add_bet(sport, event, kind, selection, odds, stake):
    odds = int(odds)
    stake = float(stake)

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
            status
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
        """, (
            datetime.now(timezone.utc).isoformat(),
            sport,
            event,
            kind,
            selection,
            odds,
            stake,
            profit(stake, odds)
        ))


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

games_tab, picks_tab, props_tab, analyzer_tab, parlay_tab, tracker_tab = st.tabs([
    "🏟️ Games & Odds",
    "🏈 NFL Picks",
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
# NFL MONEYLINE RECOMMENDATIONS
# =====================================================

with picks_tab:

        st.subheader("NFL straight picks & parlays")
        st.caption(
            "Price-screening only: picks compare the best available NFL "
            "moneyline price with a no-vig consensus from other books. "
            "This is not a game-prediction model or a guarantee of value."
        )

        minimum_edge = st.slider(
            "Minimum estimated expected return per $1 staked",
            min_value=0.0,
            max_value=10.0,
            value=2.0,
            step=0.5,
            format="%.1f%%",
            key="minimum_pick_ev",
        )
        reference_books = st.number_input(
            "Minimum other books in the consensus",
            min_value=2,
            max_value=10,
            value=2,
            step=1,
            key="pick_reference_books",
        )

        if sport != "americanfootball_nfl":
            st.info("Select NFL in the sidebar to see NFL recommendations.")
        elif market != "h2h":
            st.info("Select Moneyline in the sidebar to scan NFL straight picks.")
        elif not events:
            st.info("Load NFL moneyline odds in the sidebar to scan for picks.")
        else:
            recommendations = recommend_moneyline_bets(
                events,
                min_ev=minimum_edge / 100,
                min_reference_books=int(reference_books),
            )
            parlays = suggest_parlays(recommendations)

            if not recommendations:
                st.info(
                    "No picks meet this threshold. The scan needs enough "
                    "bookmakers to build a consensus; it will not invent picks."
                )
            else:
                pick_rows = [
                    {
                        "Game": pick["event"],
                        "Pick": pick["selection"],
                        "Best book": pick["bookmaker"],
                        "Odds": f'{pick["odds"]:+d}',
                        "Consensus win estimate": (
                            f'{pick["fair_probability"] * 100:.1f}%'
                        ),
                        "Estimated EV / $1": (
                            f'{pick["expected_value"] * 100:+.1f}%'
                        ),
                    }
                    for pick in recommendations
                ]
                st.dataframe(
                    pd.DataFrame(pick_rows),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "Consensus is the average no-vig probability from the "
                    "other listed books; the book offering the best price is "
                    "left out. Historical performance is not established."
                )

                pick_labels = [
                    f'{pick["selection"]} • {pick["event"]} '
                    f'@ {pick["odds"]:+d} ({pick["bookmaker"]})'
                    for pick in recommendations
                ]
                selected_pick_index = st.selectbox(
                    "Paper-track a straight pick",
                    range(len(recommendations)),
                    format_func=lambda index: pick_labels[index],
                    key="straight_pick_to_track",
                )
                straight_stake = st.number_input(
                    "Paper stake for straight pick ($)",
                    min_value=0.01,
                    value=5.0,
                    step=1.0,
                    key="straight_pick_stake",
                )
                if st.button("Save straight pick to paper tracker"):
                    pick = recommendations[selected_pick_index]
                    add_bet(
                        "NFL",
                        pick["event"],
                        "Moneyline",
                        pick["selection"],
                        pick["odds"],
                        straight_stake,
                    )
                    st.success("Straight pick saved to the paper tracker.")
                    st.rerun()

            st.markdown("#### Suggested parlays")
            if not parlays:
                st.info(
                    "No parlays meet the current screen. Parlays combine "
                    "market estimates and assume legs from different games "
                    "are independent."
                )
            else:
                parlay_rows = []
                for parlay in parlays:
                    leg_text = " + ".join(
                        f'{leg["selection"]} ({leg["event"]})'
                        for leg in parlay["legs"]
                    )
                    parlay_rows.append({
                        "Legs": leg_text,
                        "Combined odds": f'{parlay["american_odds"]:+d}',
                        "Estimated hit chance": (
                            f'{parlay["fair_probability"] * 100:.1f}%'
                        ),
                        "Estimated EV / $1": (
                            f'{parlay["expected_value"] * 100:+.1f}%'
                        ),
                    })
                st.dataframe(
                    pd.DataFrame(parlay_rows),
                    use_container_width=True,
                    hide_index=True,
                )

                parlay_labels = [
                    " + ".join(
                        f'{leg["selection"]} ({leg["event"]})'
                        for leg in parlay["legs"]
                    )
                    for parlay in parlays
                ]
                selected_parlay_index = st.selectbox(
                    "Paper-track a suggested parlay",
                    range(len(parlays)),
                    format_func=lambda index: parlay_labels[index],
                    key="parlay_to_track",
                )
                parlay_stake = st.number_input(
                    "Paper stake for parlay ($)",
                    min_value=0.01,
                    value=2.0,
                    step=1.0,
                    key="suggested_parlay_stake",
                )
                if st.button("Save parlay to paper tracker"):
                    parlay = parlays[selected_parlay_index]
                    selection = " + ".join(
                        f'{leg["selection"]} ({leg["event"]})'
                        for leg in parlay["legs"]
                    )
                    add_bet(
                        "NFL",
                        "NFL parlay",
                        "Parlay",
                        selection,
                        american_from_decimal(parlay["decimal_odds"]),
                        parlay_stake,
                    )
                    st.success("Parlay saved to the paper tracker.")
                    st.rerun()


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
                                    "selection",
                                    "line",
                                    "odds"
                                ]
                            ].rename(columns={
                                "bookmaker": "Sportsbook",
                                "selection": "Player / selection",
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

        x, y, z, w = st.columns(4)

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
                    "actual_profit"
                ]
            ].rename(columns={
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
                "actual_profit": "Paper P/L"
            }),
            use_container_width=True,
            hide_index=True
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
