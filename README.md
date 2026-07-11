# Indian Stock Analyzer — Streamlit

Multi-stock screener for NSE/BSE with swing (1d) and intraday (1h / 15m) modes,
ENTER / WAIT / AVOID verdicts, VWAP + Supertrend + pivots, trade plans and
position sizing. Light theme.

## Run locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud (free)
1. Push this repo to GitHub:
   ```bash
   git init
   git add streamlit_app.py analysis.py requirements.txt .streamlit/ README.md .gitignore
   git commit -m "Indian stock analyzer"
   git branch -M main
   git remote add origin https://github.com/<your-username>/indian-stock-analyzer.git
   git push -u origin main
   ```
2. Go to https://share.streamlit.io → New app → pick the repo.
3. Main file: `streamlit_app.py` → Deploy.
   You get a public https://<app>.streamlit.app URL.

Notes:
- Data is cached 5 min to stay friendly with Yahoo's rate limits.
- Free-tier apps sleep after ~7 days of no visits; anyone opening the link wakes it.
- yfinance intraday data is ~15 min delayed — use for analysis, not order execution.

Educational only — not investment advice.
