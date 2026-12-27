"""Streamlit tab for the DraftKings lineup builder (logic lives in dfs.py)."""

import pandas as pd
import streamlit as st

import dfs
import matchups_tab
import weather
from betting import has_started, merge_event_markets

NFL_KEY = "americanfootball_nfl"


def _load_odds(api_key, api_get, bookmakers, scan, games, refresh):
    """Fetch lines and props for the slate into the shared NFL scan."""
    common = {"bookmakers": bookmakers, "oddsFormat": "american", "dateFormat": "iso"}
    errors = []
    data, headers = api_get(f"/sports/{NFL_KEY}/odds", api_key,
                            {**common, "markets": "spreads,totals"})
    # Newest first: merging keeps the first copy of each market.
    scan["lines"] = merge_event_markets(data + scan["lines"])
    scan["remaining"] = headers.get("x-requests-remaining", "—")
    wanted = [e for e in scan["lines"]
              if dfs.event_game(e) in games and not has_started(e)
              and (refresh or not _has_props(scan["props"].get(e["id"])))]
    bar = st.progress(0.0, text="Loading player props...")
    for number, event in enumerate(wanted, start=1):
        try:
            data, headers = api_get(
                f"/sports/{NFL_KEY}/events/{event['id']}/odds", api_key,
                {**common, "markets": ",".join(dfs.DFS_PROP_MARKETS)})
            old = scan["props"].get(event["id"])
            scan["props"][event["id"]] = merge_event_markets(
                [data] + ([old] if old else []))[0]
            scan["remaining"] = headers.get("x-requests-remaining", scan["remaining"])
        except Exception as error:
            errors.append(f"{dfs.event_game(event)}: {error}")
        bar.progress(number / len(wanted), text=f"Loaded {number} of {len(wanted)} games")
    return errors


def _has_props(event):
    if not event:
        return False
    found = {m.get("key") for b in event.get("bookmakers", []) for m in b.get("markets", [])}
    return {"player_rush_yds", "player_reception_yds", "player_anytime_td"} <= found


@st.cache_data(ttl=1800, show_spinner=False)
def _forecast(home, kickoff):
    return weather.forecast(home, kickoff)


def _weather_inputs(players, games):
    """Forecast for every game, which the user can correct."""
    rows, failed = [], []
    for game in games:
        kickoff = next((p["kickoff"] for p in players if p["game"] == game), None)
        try:
            found = _forecast(game.split("@")[-1], kickoff)
        except Exception:
            found = None
        if found is None:
            failed.append(game)
            found = {"rain": False, "wind": 0}
        rows.append({"Game": game, "Rain": found["rain"], "Wind (mph)": found["wind"]})
    st.markdown("**Weather at kickoff**")
    if failed:
        st.warning(f"No forecast for {', '.join(failed)}. Enter it below if it's "
                   "wet or windy.")
    edited = st.data_editor(
        pd.DataFrame(rows), disabled=["Game"], hide_index=True, use_container_width=True,
        column_config={"Wind (mph)": st.column_config.NumberColumn(min_value=0, max_value=60)},
        key=f"dfs_weather_{hash(tuple(tuple(r.values()) for r in rows))}")
    st.caption(
        "Rain, or wind of 15+ mph, lowers quarterbacks, receivers, tight ends and "
        "kickers. Use sustained wind, not gusts. Domes and retractable roofs count "
        "as indoors.")
    wet = list(edited.loc[edited["Rain"], "Game"])
    if wet:
        st.info(f"Rain expected: {', '.join(wet)}. From 2014 to 2026, 65% of 160 rain "
                "games finished under the closing total.")
    return {r["Game"]: {"rain": r["Rain"], "wind": r["Wind (mph)"]}
            for r in edited.to_dict("records")}


def _lineup_table(lineup):
    return pd.DataFrame([{
        "Slot": slot,
        "Player": p["name"],
        "Team": p["team"],
        "Opp": p["opponent"],
        "Salary": f'${p["cpt_salary"] if slot == "CPT" else p["salary"]:,}',
        "Proj": round(p["projection"] * (1.5 if slot == "CPT" else 1), 1),
    } for slot, p in lineup["slots"]])


def render(api_key, api_get, bookmakers, scan):
    st.subheader("DraftKings NFL lineup builder")
    st.caption(
        "Builds Classic and Showdown lineups under the $50,000 cap. Projections "
        "come from sportsbook player props and game lines. You enter the "
        "lineup on DraftKings yourself."
    )

    st.markdown("##### 1 · Upload the salary file")
    upload = st.file_uploader(
        "DraftKings salary CSV", type="csv", key="dfs_file",
        help="On DraftKings, open the contest's draft screen and choose 'Export to CSV'.",
    )
    if upload is None:
        st.info(
            "On DraftKings, open the contest you want, choose **Export to CSV** on "
            "the draft screen, and upload that file here. It's easiest in a web browser."
        )
        return
    try:
        mode, players = dfs.parse_salaries(upload.getvalue())
    except ValueError as error:
        st.error(str(error))
        return
    games = dfs.slate_games(players)
    st.success(f"{mode.title()} slate: {len(players)} players, {len(games)} game(s).")

    st.markdown("##### 2 · Load projections")
    missing = [g for g in games if not any(
        dfs.event_game(e) == g and _has_props(e) for e in scan["props"].values())]
    if api_key:
        refresh = st.checkbox("Refresh games already loaded", key="dfs_refresh")
        load = games if refresh else missing
        cost = 2 + len(load) * len(dfs.DFS_PROP_MARKETS)
        if st.button(f"Load odds for this slate (up to {cost} credits)", key="dfs_load"):
            try:
                st.session_state["dfs_errors"] = _load_odds(
                    api_key, api_get, bookmakers, scan, set(games), refresh)
                st.rerun()
            except Exception as error:
                st.error(str(error))
        st.caption(f"Credits left: {scan.get('remaining', '—')}.")
        for error in st.session_state.get("dfs_errors", []):
            st.warning(error)
    else:
        st.info("Add your Odds API key in the sidebar to project players from live props.")
    if missing:
        st.warning(
            f"No props loaded for {', '.join(missing)}. Players there use the matchup "
            "model where it covers them, and their season average where it doesn't. "
            "Check who is inactive before you enter."
        )

    matchups_tab.out_picker("lineups")
    conditions = _weather_inputs(players, games)
    events = merge_event_markets(list(scan["props"].values()) + scan["lines"])
    projected = dfs.project_players(
        players, [e for e in events if dfs.event_game(e) in games and not has_started(e)],
        conditions, matchups_tab.latest())
    projected.sort(key=lambda p: -p["projection"])

    st.markdown("##### 3 · Adjust players")
    st.caption(
        "Change a projection, lock a player in, or leave him out. 'No props' means "
        "no book posted a line, so he is probably out or barely plays. Players listed "
        "as out, on injured reserve or on the practice squad start at zero."
    )
    edited = st.data_editor(
        pd.DataFrame([{
            "Lock": False, "Out": False, "Player": p["name"], "Pos": p["position"],
            "Team": p["team"], "Opp": p["opponent"], "Salary": p["salary"],
            "Projection": p["projection"],
            "Pts / $1K": round(p["projection"] / p["salary"] * 1000, 2),
            "Source": p["source"],
        } for p in projected], index=[p["key"] for p in projected]),
        disabled=["Player", "Pos", "Team", "Opp", "Salary", "Pts / $1K", "Source"],
        column_config={
            "Projection": st.column_config.NumberColumn(min_value=0.0, max_value=80.0, step=0.1),
            "Salary": st.column_config.NumberColumn(format="$%d"),
        },
        hide_index=True, use_container_width=True, height=360,
        # New projections start a fresh table, so old edits can't land on
        # the wrong player.
        key=f"dfs_table_{hash(tuple((p['key'], p['projection']) for p in projected))}",
    )
    for player in projected:
        value = edited.at[player["key"], "Projection"]
        value = 0.0 if pd.isna(value) else float(value)
        if value != player["projection"]:
            a, b = dfs.SD_FIT.get(player["position"], (4.0, 0.3))
            player.update(projection=value, sd=a + b * value if value else 0.0)

    st.markdown("##### 4 · Build")
    style = st.radio(
        "Contest type", ["Cash game (50/50, head-to-head)", "Tournament (GPP)"],
        horizontal=True, key="dfs_style",
        help="Cash goes for the highest projection. Tournament stacks your QB with "
             "his receivers and ranks lineups by upside.",
    )
    tournament = style.startswith("Tournament")
    count = st.slider("Lineups", 1, 20, 5 if tournament else 1, key=f"dfs_count_{tournament}")
    stack = bring_back = 0
    if tournament and mode == "classic":
        c1, c2 = st.columns(2)
        stack = c1.selectbox("Receivers stacked with the QB", [0, 1, 2, 3], index=2, key="dfs_stack")
        bring_back = c2.selectbox("Players from the opposing team", [0, 1, 2], index=1, key="dfs_back")
    exposure = 1.0
    if count > 1:
        exposure = st.slider("Most lineups one player can be in", 10, 100,
                             60 if tournament and mode == "classic" else 100, 10,
                             format="%d%%", key=f"dfs_exposure_{mode}_{tournament}") / 100

    cheap = False
    if tournament and mode == "showdown" and count > 1:
        cheap = st.checkbox(
            "Include a lineup with a cheaper captain", value=True, key="dfs_cheap",
            help="At least one lineup's captain costs 25% less than the first lineup's. "
                 "It adds variety; past games show no captain type scores more.")

    if st.button("Build lineups", type="primary", key="dfs_build"):
        with st.spinner("Building..."):
            st.session_state["dfs_lineups"] = dfs.optimize(
                projected, mode, count=count, stack=stack, bring_back=bring_back,
                randomness=0.35 if tournament else 0.0, max_exposure=exposure,
                min_unique=2 if tournament else 1,
                locks=edited.index[edited["Lock"]], excludes=edited.index[edited["Out"]],
                rank_by="ceiling" if tournament else "projection", cheap_captain=cheap)
            st.session_state["dfs_slate"] = (upload.name, len(players), games)
            st.session_state["dfs_wanted"] = count

    if st.session_state.get("dfs_slate") != (upload.name, len(players), games):
        return
    lineups = st.session_state["dfs_lineups"]
    if not lineups:
        st.error("No legal lineup fits these settings. Remove a lock or loosen the stack.")
        return
    if len(lineups) < st.session_state["dfs_wanted"]:
        st.warning(f"Only {len(lineups)} lineups fit these settings. Raise the "
                   "exposure limit to get more.")
    for number, lineup in enumerate(lineups, start=1):
        with st.expander(
            f'Lineup {number} • {lineup["projection"]:.1f} projected • '
            f'{lineup["ceiling"]:.0f} on a good day • ${lineup["salary"]:,}',
            expanded=number == 1,
        ):
            st.dataframe(_lineup_table(lineup), hide_index=True, use_container_width=True)
    st.download_button("Download for DraftKings upload", dfs.upload_csv(lineups),
                       "draftkings_lineups.csv", "text/csv", key="dfs_download")
    st.caption(
        "'On a good day' is roughly a 1-in-10 score. Projections are estimates and "
        "no contest results have been tracked yet. Check inactives about 90 minutes "
        "before kickoff."
    )
