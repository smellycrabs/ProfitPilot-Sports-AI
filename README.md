# ProfitPilot Sports AI

A Streamlit sports-odds research dashboard with NFL straight-pick screening,
parlay estimates, and a local paper-bet tracker. It does not connect to
sportsbooks or place bets.

## NFL pick screening

The NFL Picks tab screens moneyline prices using odds from The Odds API:

- It estimates each side's probability by averaging the no-vig probabilities
  from other bookmakers, excluding the book offering the candidate price.
- It compares that estimate with the candidate odds and shows estimated
  expected value per dollar staked.
- Suggested parlays combine picks from distinct games and multiply the
  market-consensus probabilities, assuming the legs are independent.
- Straight picks and parlays can be saved to the local paper tracker.

This is a market-comparison heuristic, **not an independent prediction model**.
The estimated edge can be wrong, bookmaker prices may move, and parlays can
have dependencies that the simple calculation does not capture. The app has
no established profitability record and does not guarantee outcomes.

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

Enter the API key in the sidebar, select **NFL** and **Moneyline**, then load
the latest games. To keep the key out of the UI, configure Streamlit secrets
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

The odds feed and its availability, pricing, and terms are controlled by The
Odds API. Use paper tracking only, and follow local laws and provider terms.
