# ProfitPilot Sports AI

A Streamlit sports-odds research dashboard with NFL straight-pick screening,
parlay estimates, and a local paper-bet tracker. It does not connect to
sportsbooks or place bets.

## NFL pick screening

The NFL Picks tab screens main lines, game props and player props using odds
from The Odds API:

1. **Games & main lines** - moneyline, spread and total for every NFL game
   (one request, about 3 credits per region).
2. **Props for selected games** - player props (pass/rush/receiving yards,
   receptions, attempts, completions, interceptions, anytime TD, and more) and
   game props (team totals, 1st-half and 1st-quarter lines). Props come from
   the per-game endpoint, so the cost is roughly games x markets x regions;
   the tab shows the estimate before you scan.
3. **Screen prices** - each price is compared with the no-vig probability
   that *other* bookmakers give the same selection: same market, same player
   or team, same side and same line.

How the fair price is estimated (details and tests in
[research/FINDINGS.md](research/FINDINGS.md)):

- **Additive (Shin) margin removal** by default; it was the best-calibrated
  method on 5,487 NFL closing moneylines.
- **Sharp books count more on game lines.** The default sportsbook preset adds
  Pinnacle at no extra credit cost (up to 10 named books cost the same as one
  region), and Pinnacle, Circa and Betfair are weighted 3-6x. Player props stay
  equal-weighted because no book is reliably sharp on props.
- **Nearby NFL lines are converted, not ignored.** A book at -6 is compared
  with one at -6.5 using 27 seasons of NFL final margins, so key numbers like
  3 and 7 keep their real weight. Whole-number lines include the push chance.
- **Stale quotes are dropped** when a book's market is much older than the
  freshest quote.
- Each pick gets a **confidence** label (High / Medium / Low), and suggested
  parlays only use Medium/High legs.

Other rules:

- Games that have already kicked off are left out, because live prices
  update unevenly across books.
- Props posted with only one side (for example Anytime TD "Yes" with no "No")
  cannot be de-vigged and are skipped.
- Suggested parlays use legs from **one sportsbook at its own prices**, with
  at most one leg per game, so the combined odds are ones you could actually
  get. The hit chance multiplies leg estimates as if they were independent.
- Straight picks and parlays can be saved to the local paper tracker. Saved
  straight picks track **closing line value (CLV)**: every scan before kickoff
  refreshes the consensus, and the last one becomes the closing line. Average
  CLV over a few hundred picks is the quickest honest read on whether the
  picks have an edge.

This is a market-comparison heuristic, **not an independent prediction model**.
The estimated edge can be wrong, bookmaker prices may move, and parlays can
have dependencies that the simple calculation does not capture. The app has
no established profitability record and does not guarantee outcomes.

## DraftKings lineups

The DraftKings Lineups tab builds NFL Classic and Showdown lineups:

1. On DraftKings, open a contest's draft screen, choose **Export to CSV** and
   upload the file.
2. **Load odds for this slate** turns player props into expected DraftKings
   points. It costs 2 credits plus 7 per game. DSTs and kickers are projected
   from implied team totals. Without props, players use DraftKings' season average.
3. Adjust projections, lock or remove players, and build. **Cash** maximizes the
   projection; **Tournament** stacks the QB with receivers and ranks by upside.
4. Download a CSV for DraftKings' lineup upload page.

The tab also fetches the kickoff forecast for each outdoor game (Open-Meteo, free
for non-commercial use) and you can correct it. Rain, or sustained wind of
15+ mph, lowers quarterbacks, receivers, tight ends and kickers by amounts
measured on 2014-26 games (`research/exp_weather.py`). Prop-based projections get
half the change, because prop lines already include some of the forecast; that
half is an assumption.

A player whose game was scanned but who has no posted line is projected at zero,
because he is usually out or barely playing. Calibration numbers come from
2023-25 nflverse stats (`research/exp_dfs.py`). The margin removed from
anytime-TD prices (6.5%) is a rough estimate from three prices that traded both ways on Kalshi. Lineups have no track record yet.

## Best Bets

The Best Bets tab compares every sportsbook's player prices with what the other books
agree on, nudged by the matchup model, and lists the ones that pay more than they
should. It also builds parlays: pick a payout and it finds the likeliest combinations
at one sportsbook that reach it. Legs from the same game are allowed for as described
in [research/MATCHUPS.md](research/MATCHUPS.md). Loading prices costs 2 credits plus
7 per game, shared with the lineup builder.

To have the picks graded automatically, add a repository secret named `ODDS_API_KEY`
(Settings, then Secrets and variables, then Actions). Without it nothing changes. Each
game then costs 5 credits once, on the last run before kickoff, and it stops while 200
credits are left. A full week is about 80 credits. The Odds API doesn't allow its data to
be republished as a data product, so the public `model-data` branch gets our averaged
chance for each line, and prices only for up to five picks a game.

**Kalshi picks** needs no odds key. It reads Kalshi's live prices for passing, rushing and
receiving yards, catches and touchdowns, and shows the bets the matchup model likes more
than the price does, inside the price range you choose. Each one shows its chance, its
average return after Kalshi's fee, and what a ticket has to pay to be worth it. If prices
can't be loaded, the picks come from the matchups alone.

Yardage and catch bets are left out with any warning sign: not done in most of his last 5
games, a falling workload, a part-time role last game, or players in his spot rarely doing
it against this defense. No player is in two tickets, so one bad game sinks one of them.

The **Kalshi check** job (`.github/workflows/kalshi.yml`, Tuesdays or by hand) compares the
model with Kalshi's prices from half an hour before every kickoff this season. The result
is shown above the picks, whether it's good or bad. Only totals are saved. Kalshi's data is
public, but using it means accepting its developer agreement.

One matchup-only idea of each size is saved per game before kickoff and graded afterwards
under "How the model is doing".

## Matchup model

The Matchups tab shows the chance of each player reaching a mark, and why. The
model is in `model/`; what it uses and how it was tested is in
[research/MATCHUPS.md](research/MATCHUPS.md).

It runs on GitHub three times a day during the season
(`.github/workflows/model.yml`) and saves to the `model-data` branch, so main
doesn't change and the app doesn't restart. Each run also grades saved
predictions whose games have finished. To run it by hand, open the Actions tab,
choose **Matchup model**, then **Run workflow**. To stop it, disable the workflow there.

**Anyone ruled out?** (Matchups, Best Bets and the lineup builder) lists everyone who is
questionable. Inactives come out about 90 minutes before kickoff: pick anyone who is
out, and his teammates' numbers update in all three tabs.

The lineup builder uses these projections for players without loaded props, and
starts anyone out, on injured reserve or on the practice squad at zero.

## Run locally

Requires Python 3.10 or newer and an API key from
[The Odds API](https://the-odds-api.com/).

```bash
git clone https://github.com/smellycrabs/ProfitPilot-Sports-AI.git
cd ProfitPilot-Sports-AI
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Enter the API key in the sidebar, open the **NFL Picks** tab and load the
latest games. To keep the key out of the UI, configure Streamlit secrets
with a `.streamlit/secrets.toml` file:

```toml
ODDS_API_KEY = "your-key"
```

Do not commit API keys or the local `profitpilot_sports.db` paper-tracking
database.

## Tests

```bash
python -m unittest discover -s tests -v
```

Research scripts that back the defaults live in `research/` (see
`research/FINDINGS.md` for how to rerun them). The NFL key-number tables in
`data/nfl_line_tables.json` are rebuilt with
`python scripts/build_nfl_line_tables.py`.

The odds feed and its availability, pricing, and terms are controlled by The
Odds API. Use paper tracking only, and follow local laws and provider terms.
