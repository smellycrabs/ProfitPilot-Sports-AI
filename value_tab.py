"""Streamlit tab that finds good prices and builds parlays (logic in value.py)."""

from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st

import dfs
import dfs_tab
import kalshi
import matchups_tab
import value
from betting import american_odds, decimal_odds

PLAYABLE = ("DraftKings", "FanDuel", "BetMGM", "Caesars", "BetRivers", "Fanatics",
            "ESPN BET", "Hard Rock Bet", "Bally Bet")
# How often value.ideas hit on past games, and how many (research/exp_parlays.py).
REPLAY = {True: {2: (.300, 2689), 3: (.246, 1844), 4: (.205, 1139)},
          False: {2: (.513, 2256), 3: (.381, 1427), 4: (.296, 950)}}
PAYOUTS = (200, 300, 400, 500, 750, 1000, 1500, 2000, 3000)


def _game(game):
    return f'{dfs.team_code(game["away"])}@{dfs.team_code(game["home"])}'


def _upcoming(games):
    now = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M")
    return [g for g in games if g["kickoff"] > now]


def _odds(price):
    return f"{price:+d}"


def _money(per_dollar):
    return f'{"+" if per_dollar >= 0 else "−"}\\${abs(10 * per_dollar):.2f}'


def _bet(row):
    st.markdown(
        f'**{row["player"]}** ({row["team"]}) · {row["bet"]}  \n'
        f'**{_odds(row["odds"])}** at {row["book"]} · {row["chance"]:.0%} chance, '
        f'fair price {_odds(american_odds(1 / row["chance"]))}  \n'
        f'Other books say {row["books"]:.0%}, the model says {row["model"]:.0%} · '
        f'average return on \\$10: **{_money(row["value"])}**')
    if row["far_apart"]:
        st.caption("⚠️ The model and the books are far apart. Check for news before betting.")


def _parlay(parlay, number):
    st.markdown(f'**{number}. {_odds(parlay["odds"])} at {parlay["book"]}** · '
                f'\\$10 pays \\${10 * parlay["decimal"]:.0f}')
    for leg in parlay["legs"]:
        st.markdown(f'- {leg["player"]} ({leg["team"]}) · {leg["bet"]} · '
                    f'{_odds(leg["odds"])} · {leg["chance"]:.0%}')
    chance = f'Hits about 1 time in {1 / parlay["chance"]:.0f} ({parlay["chance"]:.0%}). '
    if parlay["same_game"]:
        st.caption(chance + "It has legs from the same game, so the sportsbook sets its own price, "
                   f'often lower. Only take it at {_odds(parlay["fair"])} or better.')
    else:
        st.caption(chance + f'Average return on \\$10: {_money(parlay["value"])}.')


def _seen(leg):
    """His last few games and this defense's season, in one line."""
    seen = leg["record"]
    if not seen:
        return ""
    trend = "up" if seen["trend"] >= 1.1 else "down" if seen["trend"] <= .9 else "steady"
    return (f'  \n  Did it in {seen["hits"]} of his last {seen["games"]}, workload {trend}. '
            f'Players in his spot have done it in {seen["allowed"]} of {seen["faced"]} '
            'against this defense.')


def _idea(idea, number):
    st.markdown(f'**{number}. Hits about 1 time in {1 / idea["chance"]:.0f}** '
                f'({idea["chance"]:.0%}) · worth it if \\$10 pays \\${10 / idea["chance"]:.0f} or more')
    for leg in idea["legs"]:
        usual = f' (his average alone says {leg["usual"]:.0%})' if leg["usual"] is not None else ""
        why = f'  \n  {leg["why"]}' if leg["why"] else ""
        st.markdown(f'- {leg["player"]} ({leg["team"]}) · {leg["bet"]} · **{leg["chance"]:.0%}**{usual}'
                    f'{_seen(leg)}{why}')


@st.cache_data(ttl=120, show_spinner="Getting Kalshi's prices…")
def _kalshi_prices(made, _latest):
    return kalshi.live(_latest)


def _kalshi_test():
    """This season's comparison with Kalshi (model/kalshi_check.py), once it has run."""
    try:
        return matchups_tab._read("kalshi.json")
    except Exception:
        return {}


def verdict(test):
    """(proven, text): what buying at Kalshi's price has returned so far."""
    row = next((b for b in test.get("bets", []) if b["market"] == "all"
                and b["model_above_by"] == 0 and b["screened"]), None)
    if not row or row["return_error"] is None:
        return False, ("**Not proven yet.** These picks haven't been tested against enough past Kalshi "
                       "prices, so treat them as close calls, not free money.")
    text = (f'On {row["n"]:,} past bets like these in {test["games"]} games this season, '
            f'{row["hit"]:.0%} hit at an average price of {100 * row["price"]:.0f}¢. After fees that '
            f'{"made" if row["return"] >= 0 else "lost"} {abs(row["return"]):.0%} per dollar, '
            f'give or take {2 * row["return_error"]:.0%}.')
    if row["return"] > 2 * row["return_error"] and test["games"] >= 40:
        return True, "**Ahead so far.** " + text
    return False, "**No proven edge.** " + text


def _single(leg):
    st.markdown(
        f'**{leg["player"]}** ({leg["team"]}) · {leg["bet"]}  \n'
        f'**{100 * leg["price"]:.0f}¢** on Kalshi · {leg["chance"]:.0%} chance (model alone: '
        f'{leg["model"]:.0%}) · average return on \\$10 after fees: **{_money(leg["value"])}**'
        f'{_seen(leg)}')
    if leg["far_apart"]:
        st.caption("⚠️ The model and Kalshi are far apart. Check for news before betting.")


def _ticket(ticket, number):
    fair = 10 / ticket["chance"]
    st.markdown(f'**{number}. {ticket["chance"]:.0%} chance** · leg prices multiply to '
                f'\\${10 * ticket["pays"]:.0f} on \\$10 · worth it at \\${fair:.0f} or more')
    for leg in ticket["legs"]:
        st.markdown(f'- {leg["player"]} ({leg["team"]}) · {leg["bet"]} · '
                    f'**{100 * leg["price"]:.0f}¢**, {leg["chance"]:.0%}{_seen(leg)}')


def _combined(tickets):
    """What happens when tickets are joined, since every leg has to win."""
    if len(tickets) < 2:
        return
    one, two = tickets[0]["chance"], tickets[1]["chance"]
    both = value.joint_chance(tickets[0]["legs"] + tickets[1]["legs"])
    st.caption(f"Keep tickets separate. Tickets 1 and 2 as one ticket would hit {both:.0%} of the time. "
               f"Played apart, at least one hits about {one + two - both:.0%} of the time.")


def _ideas(latest, chosen):
    """Tickets at Kalshi's prices, or from the matchups alone when it can't be reached."""
    st.markdown("##### Kalshi picks")
    if not any("record" in item for p in latest["players"] for item in p["markets"].values()):
        st.info("Picks show up after the model's next run on GitHub.")
        return
    ids = [g["id"] for g in latest["games"] if _game(g) in chosen]
    legs = st.select_slider("Number of legs", (2, 3, 4), value=3, key="idea_legs")
    touchdown = st.toggle("Include a touchdown bet", value=False, key="idea_td")
    try:
        prices = _kalshi_prices(matchups_tab._newest()["made"], latest)
    except Exception:
        prices = None
    if prices:
        _at_kalshi_prices(latest, ids, prices, legs, touchdown)
    else:
        st.info("Kalshi's prices couldn't be loaded, so these come from the matchups alone."
                if prices is None else "Kalshi has no player prices for these games yet, so these come "
                "from the matchups alone.")
        _without_prices(latest, ids, legs, touchdown)


def _at_kalshi_prices(latest, ids, prices, legs, touchdown):
    test = _kalshi_test()
    proven, text = verdict(test)
    (st.success if proven else st.warning)(text)
    low, high = st.slider("Kalshi price per leg (¢)", 20, 85, (40, 60), step=5, key="kalshi_range")
    weight = test.get("weight")
    rows = value.kalshi_legs(latest, set(ids), prices, low / 100, high / 100,
                             value.MODEL_WEIGHT if weight is None else weight)
    if not rows:
        st.info("Nothing in this price range passes the checks. Try more games or a wider range, "
                "or skip these games.")
        return
    st.markdown("**Best single bets**")
    for leg in rows[:5]:
        _single(leg)
    if rows[0]["value"] <= 0:
        st.caption("None of these is priced to make money on average. Passing is the right call.")
    st.markdown("**Tickets**")
    found = value.kalshi_ideas(rows, legs, touchdown)
    if not found:
        st.info("There aren't enough picks for a ticket that size. Try fewer legs or more games.")
    for number, ticket in enumerate(found, start=1):
        _ticket(ticket, number)
    _combined(found)
    st.caption(
        "The chance starts from the middle of Kalshi's bid and ask and moves part of the way toward the "
        "model. Yardage and catch bets need the model on their side, and are left out if he hasn't done "
        "it in most of his last 5 games, his workload is falling, he played under 55% of the snaps last "
        "game, or players in his spot rarely do it against this defense. Kalshi sets its own price for a "
        "ticket, usually below what the legs multiply to. No player is in two tickets.")


def _without_prices(latest, ids, legs, touchdown):
    found = value.ideas(latest, ids, legs, touchdown)
    if not found:
        st.info("There aren't enough good matchup bets in these games. Try more games or fewer legs.")
        return
    for number, idea in enumerate(found, start=1):
        _idea(idea, number)
    _combined(found)
    said, count = REPLAY[touchdown][legs]
    st.caption(
        f'{legs}-leg ideas built this way hit {said:.0%} of the time in a replay of {count:,} '
        "single-game ideas from 2022 to 2026. All overs, no odds credits used. Compare the total "
        "payout with the one shown: if your app pays less, skip it.")


def _weight(graded):
    """Measured from graded lines once there are enough, otherwise the default."""
    measured = graded.get("weight")
    return value.MODEL_WEIGHT if measured is None else measured


def _graded():
    try:
        return matchups_tab._read("results.json").get("prices", {})
    except Exception:
        return {}


def render(api_key, api_get, bookmakers, scan):
    st.subheader("Best bets")
    st.caption(
        "Finds prices that pay more than they should. The starting point is what the other "
        "sportsbooks agree on, nudged by the matchup model.")
    latest = matchups_tab.latest()
    games = _upcoming(latest["games"]) if latest else []
    if not games:
        st.info("There are no upcoming games with predictions right now.")
        return

    first_day = games[0]["kickoff"][:10]
    labels = {_game(g): f'{g["away"]} at {g["home"]} · {g["kickoff"][5:]} ET' for g in games}
    chosen = st.multiselect(
        "Games", list(labels), format_func=labels.get, key="value_games",
        default=[_game(g) for g in games if g["kickoff"][:10] == first_day][:4])
    matchups_tab.out_picker("bets")
    if chosen:
        _ideas(latest, chosen)
    st.markdown("##### Compare sportsbook prices")
    events = [e for e in scan["props"].values() if dfs.event_game(e) in chosen]
    loaded = {dfs.event_game(e) for e in events if dfs_tab._has_props(e)}
    if api_key:
        refresh = st.checkbox("Refresh prices already loaded", key="value_refresh")
        load = chosen if refresh else [g for g in chosen if g not in loaded]
        cost = 2 + len(load) * len(dfs.DFS_PROP_MARKETS)
        label = f"Load prices (up to {cost} credits)" if load else "Prices loaded"
        if st.button(label, key="value_load", type="primary", disabled=not load):
            try:
                st.session_state["value_errors"] = dfs_tab._load_odds(
                    api_key, api_get, bookmakers, scan, set(chosen), refresh)
                st.rerun()
            except Exception as error:
                st.error(str(error))
        st.caption(f"Credits left: {scan.get('remaining', '—')}. "
                   "The lineup builder uses the same prices.")
        for error in st.session_state.get("value_errors", []):
            st.warning(error)
    else:
        st.info("Add your Odds API key in the sidebar to load prices.")
    if not events:
        return

    unders = st.toggle("Include unders", key="value_unders")
    graded = _graded()
    rows = value.picks(events, latest, _weight(graded), unders)
    books = sorted({row["book"] for row in rows})
    if not books:
        st.info("No bets here have prices from at least three sportsbooks yet. "
                "Player props usually fill in a day or two before kickoff.")
        return
    usable = st.multiselect("Your sportsbooks", books, key="value_books",
                            default=[b for b in books if b in PLAYABLE] or books)
    rows = [row for row in rows if row["book"] in usable]

    st.markdown("##### Single bets")
    best = value.best_per_bet(rows)
    good = [row for row in best if row["value"] > 0]
    if good:
        for row in good[:8]:
            _bet(row)
    else:
        st.info("Nothing pays more than it should right now. That's common: passing is "
                "the right call when every price is short.")
        for row in best[:3]:
            _bet(row)
        if best:
            st.caption("These come closest, but lose money on average at these prices.")

    st.markdown("##### Build a parlay")
    target = st.select_slider("Pays at least", PAYOUTS, value=500, key="value_payout",
                              format_func=lambda p: f"+{p}")
    legs = st.slider("Legs", 2, 5, (2, 4), key="value_legs")
    touchdown = st.toggle("Include a touchdown bet", key="value_td")
    same_game = st.toggle("Allow several legs from one game", key="value_same",
                          value=len(chosen) == 1)
    found = value.parlays(rows, decimal_odds(target), legs, touchdown, same_game)
    if not found:
        st.info("No parlay reaches that payout without using badly priced legs. Try more "
                "legs, a smaller payout, or legs from the same game.")
    for number, parlay in enumerate(found, start=1):
        _parlay(parlay, number)
    st.caption(
        "These are the likeliest parlays that reach your payout. Every added leg adds another "
        "sportsbook cut, so parlays usually return less than single bets. Touchdown "
        "prices are only quoted one way, so their cut is a rough estimate. "
        + ("" if graded.get("lines") else
           "None of these picks have been graded yet, so treat small edges as unproven."))
