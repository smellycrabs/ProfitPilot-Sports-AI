"""Streamlit tab for the matchup model (the model itself lives in model/).

The model runs on GitHub (.github/workflows/model.yml) and saves its output to
the repository's model-data branch. This tab only reads it.
"""

import pandas as pd
import requests
import streamlit as st

import value

SOURCE = "https://raw.githubusercontent.com/smellycrabs/ProfitPilot-Sports-AI/model-data"
MARKETS = {"rec": "catches", "ry": "receiving yards", "ruy": "rushing yards",
           "car": "carries", "py": "passing yards", "td": "touchdown"}


@st.cache_data(ttl=900, show_spinner=False)
def _read(name):
    response = requests.get(f"{SOURCE}/{name}", timeout=20)
    response.raise_for_status()
    return response.json()


def _newest():
    try:
        return _read("latest.json")
    except Exception:
        return None


def without(output, absent):
    """Predictions once these players (ids) are ruled out.

    The model saves a second set of numbers for the teammates of each
    questionable regular. This swaps them in and drops the absent player.
    """
    absent = set(absent)
    if not output or not absent:
        return output
    players, gone = [], []
    for player in output["players"]:
        if player["id"] in absent:
            gone.append({"name": player["name"], "team": player["team"], "why": "Ruled out"})
            continue
        player = {**player, "markets": dict(player["markets"])}
        moved = {}
        for sitter in absent & set(player.get("without", {})):
            for market, item in player["without"][sitter].items():
                now = player.get("dk") if market == "dk" else player["markets"].get(market)
                change = abs(item["mean"] - (now["mean"] if now else 0))
                if market not in moved or change > moved[market][0]:   # two out: biggest change
                    moved[market] = (change, item)
        for market, (_, item) in moved.items():
            if market == "dk":
                player["dk"] = item
            else:
                old = player["markets"].get(market, {})
                player["markets"][market] = {
                    **{k: old[k] for k in ("usual", "record") if k in old}, **item,
                    "why": ["Updated for the teammate who is out"] + old.get("why", [])}
        players.append(player)
    return {**output, "players": players, "unavailable": output["unavailable"] + gone}


def latest():
    """The newest predictions after any ruled-out players, or None when they can't be loaded."""
    return without(_newest(), st.session_state.get("ruled_out", []))


def _share(key):
    st.session_state["ruled_out"] = st.session_state[key]


def out_picker(place):
    """Ask who has been ruled out. The answer is shared by every tab."""
    output = _newest()
    doubts = {p["id"]: p for p in (output or {}).get("players", []) if p["status"] == "Questionable"
              and (p.get("dk", {}).get("mean", 0) >= 3 or p["pos"] == "QB")}
    if not doubts:
        return
    key = f"out_{place}"
    st.session_state[key] = [i for i in st.session_state.get("ruled_out", []) if i in doubts]
    st.multiselect(
        "Anyone ruled out?", list(doubts), key=key, on_change=_share, args=(key,),
        format_func=lambda i: f'{doubts[i]["name"]} ({doubts[i]["team"]})',
        help="Inactives come out about 90 minutes before kickoff. Pick anyone who is out and "
             "their teammates' numbers update everywhere in the app.")


def fair_odds(chance):
    """American odds at which a bet with this chance breaks even."""
    chance = min(max(chance, .01), .99)
    if chance >= .5:
        return f"{-100 * chance / (1 - chance):.0f}"
    return f"+{100 * (1 - chance) / chance:.0f}"


def _target(market, step):
    return "Scores a touchdown" if market == "td" else f"{step}+ {MARKETS[market]}"


def likely(players, least, markets):
    """The highest mark each player reaches with at least this chance."""
    rows = []
    for player in players:
        for market, item in player["markets"].items():
            if market not in markets:
                continue
            marks = [(float(step), step, chance) for step, chance in item["chance"].items()
                     if chance >= least and not (market == "td" and step != "1")]
            if not marks:
                continue
            _, step, chance = max(marks)
            rows.append({"Player": player["name"], "Team": player["team"],
                         "Result": _target(market, step), "Chance": round(chance * 100),
                         "Fair odds": fair_odds(chance), "Expected": round(item["mean"], 1)})
    return pd.DataFrame(rows)


def _record(item, step):
    """How often he has reached this mark lately, and how often this defense has allowed it."""
    seen = value.record(item, step)
    return seen and {"Last 5": f'{seen["hits"]} of {seen["games"]}',
                     "Allowed": f'{seen["allowed"]} of {seen["faced"]}'} or {}


def _player(player):
    st.markdown(f'**{player["name"]}** · {player["pos"]}, {player["team"]} vs {player["opp"]}'
                + (f' · {player["status"]}' if player["status"] else ""))
    if player.get("plays"):
        st.caption(f'Players listed as questionable after a similar week of practice have played '
                   f'{player["plays"]:.0%} of the time. His numbers assume he plays, and are '
                   'lowered because players in that spot usually do less.')
    if "dk" in player:
        st.caption(f'{player["dk"]["mean"]:.1f} DraftKings points expected')
    for line in player["role"]:
        st.markdown(f"- {line}")
    for market, item in player["markets"].items():
        if market == "td":
            chance = item["chance"]["1"]
            st.markdown(f"**Touchdown:** {chance:.0%} (fair odds {fair_odds(chance)})")
            continue
        st.markdown(f'**{MARKETS[market].capitalize()}:** {item["mean"]:.1f} expected')
        for line in item["why"]:
            st.markdown(f"- {line}")
        shown = [(step, chance) for step, chance in item["chance"].items() if .08 <= chance <= .97]
        if shown:
            st.dataframe(pd.DataFrame(
                [{"Mark": f"{step}+", "Chance": round(chance * 100), "Fair odds": fair_odds(chance),
                  **_record(item, step)} for step, chance in shown]), hide_index=True, use_container_width=True,
                column_config={"Chance": st.column_config.NumberColumn(format="%d%%")})


def _track_record(output):
    st.markdown("##### How the model is doing")
    tested = output.get("backtest", [])
    if tested:
        st.caption("Tested on this season's games using only earlier seasons to set the chances:")
        st.dataframe(pd.DataFrame([{
            "It said": f'{row["said"]:.0%}', "It happened": f'{row["hit"]:.0%}', "Checks": row["n"],
        } for row in tested]), hide_index=True, use_container_width=True)
    try:
        results = _read("results.json")
    except Exception:
        results = {}
    if not results.get("graded_games"):
        st.info("Saved predictions are graded after each game. None have finished yet.")
        return
    st.markdown(f'**Saved predictions graded: {results["graded_games"]} games**')
    if results.get("chances"):
        st.dataframe(pd.DataFrame([{
            "It said": f'{row["said"]:.0%}', "It happened": f'{row["hit"]:.0%}', "Checks": row["n"],
        } for row in results["chances"]]), hide_index=True, use_container_width=True)
    parlays = results.get("parlays", {})
    if parlays.get("sizes"):
        st.caption("Parlay ideas saved before kickoff")
        st.dataframe(pd.DataFrame([{
            "Legs": row["legs"], "Parlays": row["n"], "Hit": row["hit"], "Expected": row["expected"],
        } for row in parlays["sizes"]]), hide_index=True, use_container_width=True)
    if parlays.get("latest"):
        with st.expander("Latest four-leg ideas, leg by leg"):
            for parlay in reversed(parlays["latest"]):
                st.markdown(f'**{" at ".join(parlay["game"].split("_")[2:])}** · ' + " · ".join(
                    f'{"✅" if leg["hit"] else "❌"} {leg["name"]} {leg["bet"][0].lower()}{leg["bet"][1:]}'
                    for leg in parlay["legs"]))
    priced = results.get("prices", {})
    if priced.get("picks"):
        st.markdown(f'**Best-priced picks:** {priced["won"]} of {priced["picks"]} won '
                    f'({priced["expected"]:.0f} expected), {priced["profit"]:+.1f} units at $1 a bet')
    if priced.get("lines"):
        better = "the model" if priced["error"]["model"] < priced["error"]["books"] else "the sportsbooks"
        st.caption(f'Across {priced["lines"]:,} lines, {better} came closer to what happened.')
    if results.get("positions"):
        st.caption("DraftKings points by position (players projected for 5 or more)")
        st.dataframe(pd.DataFrame([{
            "Position": row["pos"], "Players": row["n"], "Projected": row["said"],
            "Actual": row["got"], "Typical miss": row["typical_miss"],
        } for row in results["positions"]]), hide_index=True, use_container_width=True)
    if results.get("biggest_misses"):
        st.caption("Biggest recent misses")
        st.dataframe(pd.DataFrame([{
            "Player": row["name"], "Team": row["team"], "Projected": row["said"], "Actual": row["got"],
        } for row in results["biggest_misses"]]), hide_index=True, use_container_width=True)
    if results.get("players"):
        st.caption("Players it keeps getting wrong (3 or more graded games)")
        st.dataframe(pd.DataFrame([{
            "Player": row["name"], "Games": row["n"], "Projected": row["said"], "Actual": row["got"],
        } for row in results["players"]]), hide_index=True, use_container_width=True)


def render():
    st.subheader("NFL matchup model")
    output = latest()
    if not output:
        st.info("No predictions are available yet. They appear after the model's first run on GitHub.")
        return
    st.caption(
        f'Updated {output["made"]} ET. Built from play-by-play since 2018: each player\'s role, '
        "who is out, what the defense gives up to his position, coverage, and weather."
    )
    out_picker("matchups")
    games = output["games"]
    choice = st.selectbox("Game", range(len(games)), key="matchup_game", format_func=lambda i: (
        f'{games[i]["away"]} at {games[i]["home"]} · {games[i]["kickoff"][5:]} ET'))
    game = games[choice]
    players = [p for p in output["players"] if p["game"] == game["id"]]

    st.markdown("##### Most likely results")
    least = st.slider("Smallest chance to show", 55, 95, 75, 5, format="%d%%", key="matchup_least")
    names = {v.capitalize(): k for k, v in MARKETS.items()}
    chosen = st.multiselect("Stats", list(names), default=[
        "Catches", "Receiving yards", "Rushing yards", "Passing yards"], key="matchup_stats")
    table = likely(players, least / 100, {names[c] for c in chosen})
    if table.empty:
        st.info("Nothing in this game reaches that chance.")
    else:
        st.dataframe(table, hide_index=True, use_container_width=True, column_config={
            "Chance": st.column_config.NumberColumn(format="%d%%")})
    st.caption(
        "'Fair odds' is the break-even price. A sportsbook's price has to be better than "
        "that to be worth it, and for likely results it often isn't."
    )

    st.markdown("##### Why")
    if players:
        by_id = {p["id"]: p for p in players}
        picked = st.selectbox("Player", list(by_id), key=f'matchup_player_{game["id"]}',
                              format_func=lambda i: f'{by_id[i]["name"]} ({by_id[i]["team"]})')
        _player(by_id[picked])
    out = [p for p in output["unavailable"] if p["team"] in (game["away"], game["home"])]
    if out:
        with st.expander(f"Not expected to play ({len(out)})"):
            st.dataframe(pd.DataFrame([{"Player": p["name"], "Team": p["team"], "Why": p["why"]}
                                       for p in out]), hide_index=True, use_container_width=True)
            st.caption("A practice-squad player can still be called up, so check on game day.")
    _track_record(output)
