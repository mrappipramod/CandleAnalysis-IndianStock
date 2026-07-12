# ProTrader v2 — pro swing workflow + local database (NSE)

Everything from v1 (regime -> RS -> structure -> setup -> trigger -> risk -> room -> backtest evidence)
plus full local persistence in SQLite (protrader.db, created automatically):

- Dashboard: Nifty regime banner, live-analysed watchlist, portfolio with live P&L and R-multiples,
  journal stats, recent searches — all refreshed with latest Yahoo Finance data on every load (10-min cache)
- Watchlist: add/remove from anywhere; each stock is re-run through the full checklist on load
- Portfolio: log trades in one click from any detail page (pre-filled with the computed entry/stop/target/qty),
  update stops (trail), close positions
- Alerts: STOP HIT / TARGET HIT / "move stop to breakeven at +2R" computed on every refresh
- Journal: every closed trade auto-recorded with its R-multiple; win rate, avg R, total R

## Data source — Dhan (live) with Yahoo fallback
Copy dhan.env.example to dhan.env and paste your DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN
(Dhan Web -> Profile -> DhanHQ Trading APIs; needs the Data API subscription).
With creds present: daily candles come from Dhan's /v2/charts/historical and the
dashboard overlays real-time LTP on watchlist + portfolio via /v2/marketfeed/ltp
(one batch call, well within Dhan's rate limits). Symbol -> securityId mapping is
handled automatically via Dhan's scrip master (cached 24h as dhan_scrips.csv).
Without creds, everything silently falls back to Yahoo Finance. Never commit dhan.env.

## Run
pip install -r requirements.txt
python app.py   ->  http://127.0.0.1:5000

Educational tool, not SEBI-registered advice.

## Deploy on Replit
1. Push this folder to a GitHub repo (dhan.env is gitignored — never commit it).
2. replit.com -> Create Repl -> Import from GitHub (or create a Python Repl and upload files).
3. Shell: pip install -r requirements.txt
4. Secrets (padlock icon): add DHAN_CLIENT_ID, DHAN_ACCESS_TOKEN, and optionally
   APP_PASSWORD (sets a login page since the URL is public).
5. Press Run — the app binds to 0.0.0.0:$PORT automatically and Replit shows your URL.
6. For an always-on deployment use Reserved VM (deploymentTarget is preset to "vm");
   Autoscale wipes the disk and would erase protrader.db (portfolio/journal).
