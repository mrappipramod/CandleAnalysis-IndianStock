"""
Nifty 500 Pro Screener — merged edition.

Keeps: full Nifty 500 universe (NSE CSV), industry tags, setup tabs,
CSV export, macro Nifty filter, chart viewer, TradingView dark theme.

Adds / fixes:
  • Batched downloads (chunks of ~75 tickers, ONE request per chunk,
    retry with backoff) instead of 500 threaded calls — rate-limit friendly.
  • Visible failure count — silent data loss is dangerous in a trading tool.
  • RSI NaN -> 50 (neutral), not 100 (fake overbought).
  • 20-day breakout uses the High column and the PRIOR bar's high.
  • Stop-loss capped with ATR so risk per trade stays sane.
  • Chart viewer reuses already-downloaded data (no extra Yahoo calls),
    adds volume pane + breakout level.

Run:  streamlit run streamlit_app.py
"""

import io
import time

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# 1. PAGE CONFIG & TRADINGVIEW DARK THEME
# ==========================================
st.set_page_config(page_title="Nifty 500 Pro Screener", layout="wide", page_icon="📈")

st.markdown("""
<style>
.stApp { background-color: #131722; color: #d1d4dc; }
h1,h2,h3,h4,h5,h6,p,div,span,label { color: #d1d4dc !important; }
[data-testid="stDataFrame"] { background-color: #1e222d; border-radius: 8px; }
[data-testid="stMetric"] { background-color: #1e222d; border-radius: 8px; padding: 10px; }
</style>
""", unsafe_allow_html=True)

st.title("📈 Nifty 500 Pro Screener")
st.caption("Full-universe scan • Batched data (rate-limit friendly) • Risk management • Auto-charting")
st.markdown("---")

# ==========================================
# 2. UNIVERSE: NIFTY 500 LIST FROM NSE
# ==========================================
@st.cache_data(ttl=86400, show_spinner=False)
def fetch_nifty500_tickers():
    url = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers, timeout=15)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df["Yahoo_Symbol"] = df["Symbol"].str.strip() + ".NS"
    return list(df["Yahoo_Symbol"]), dict(zip(df["Yahoo_Symbol"], df["Industry"]))

# ==========================================
# 3. BATCHED DATA LAYER (the big fix)
# ==========================================
CHUNK = 75          # tickers per request — 500 stocks ≈ 7 requests total
PERIOD = "6mo"

def _split_batch(raw: pd.DataFrame, tickers: list) -> dict:
    out, cols = {}, ["Open", "High", "Low", "Close", "Volume"]
    for t in tickers:
        try:
            d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            d = d[cols].dropna()
            if len(d) >= 30:
                out[t] = d
        except Exception:
            pass
    return out


@st.cache_data(ttl=900, show_spinner=False)   # 15-min shared cache
def fetch_universe(tickers: tuple) -> tuple:
    """Download the whole universe in chunked batch requests with retry.
    Returns (frames_dict, failed_list)."""
    tickers = list(tickers)
    frames, failed = {}, []
    chunks = [tickers[i:i + CHUNK] for i in range(0, len(tickers), CHUNK)]
    for chunk in chunks:
        got = {}
        for attempt in range(3):
            try:
                raw = yf.download(chunk, period=PERIOD, interval="1d",
                                  auto_adjust=False, progress=False,
                                  group_by="ticker", threads=False)
                if raw is not None and len(raw):
                    got = _split_batch(raw, chunk)
                if got:
                    break
            except Exception:
                pass
            time.sleep(6 * (attempt + 1))     # 6s, 12s backoff
        frames.update(got)
        failed += [t for t in chunk if t not in got]
        time.sleep(1.0)                        # be polite between chunks
    return frames, failed

# ==========================================
# 4. INDICATORS (fixed math)
# ==========================================
def compute_indicators(df: pd.DataFrame):
    close, high, low = df["Close"], df["High"], df["Low"]

    # Wilder RSI — NaN filled with 50 (neutral), NOT 100
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = (100 - 100 / (1 + rs)).fillna(50)

    ema20 = close.ewm(span=20, adjust=False).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()

    # 20-day high from HIGH column (not close)
    high20 = high.rolling(20).max()

    # ATR(14) for risk capping
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()

    return rsi, ema20, macd, signal, high20, atr

# ==========================================
# 5. SCAN LOGIC & RISK MANAGEMENT (fixed)
# ==========================================
def scan_frame(symbol: str, industry: str, df: pd.DataFrame):
    rsi, ema20, macd, signal, high20, atr = compute_indicators(df)

    price = float(df["Close"].iloc[-1])
    last_rsi = float(rsi.iloc[-1])
    curr_ema20 = float(ema20.iloc[-1])
    curr_atr = float(atr.iloc[-1])

    ema_trend = price > curr_ema20
    macd_ok = bool(macd.iloc[-1] > signal.iloc[-1])
    # breakout vs the PRIOR bar's 20-day high (today's own high can't confirm itself)
    prior_high20 = float(high20.iloc[-2])
    breakout = price >= prior_high20 * 0.98

    score = int(sum([last_rsi > 55, ema_trend, macd_ok, breakout]))
    if score < 2:
        return None

    setup = {4: "🔥 Aggressive Breakout", 3: "🚀 Trend Rider"}.get(score, "🎯 Early Reversal")

    # Stop: 1% below 20 EMA, but never risk more than 2×ATR (caps runaway risk
    # when price is stretched far above the EMA)
    stop = max(curr_ema20 * 0.99, price - 2 * curr_atr)
    if stop >= price:                          # reversal case: price below EMA
        stop = price - 1.5 * curr_atr
    stop = round(stop, 2)
    risk = price - stop
    risk_pct = risk / price * 100

    return {
        "Symbol": symbol.replace(".NS", ""),
        "Industry": industry,
        "Setup": setup,
        "Price": round(price, 2),
        "Stop Loss": stop,
        "Target (1:2)": round(price + 2 * risk, 2),
        "Risk %": round(risk_pct, 2),
        "RSI": round(last_rsi, 1),
        "Score": score,
    }

# ==========================================
# 6. MACRO MARKET FILTER (from batch, no extra call)
# ==========================================
def macro_banner(nifty_df):
    if nifty_df is None or nifty_df.empty:
        st.info("Market trend data currently unavailable.")
        return
    close = float(nifty_df["Close"].iloc[-1])
    ema20 = float(nifty_df["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
    if close > ema20:
        st.success(f"🟢 **MARKET MODE: BULLISH** — Nifty 50 ({close:,.2f}) above its 20-EMA. "
                   "Breakout setups have the wind behind them.")
    else:
        st.warning(f"🔴 **MARKET MODE: CAUTION** — Nifty 50 ({close:,.2f}) below its 20-EMA. "
                   "Breakouts fail more often here; be selective or hold cash.")

# ==========================================
# 7. APP EXECUTION
# ==========================================
try:
    tickers, sym_to_ind = fetch_nifty500_tickers()
    st.caption(f"Universe loaded: **{len(tickers)}** Nifty 500 symbols "
               "(list cached 24 h from NSE).")
except Exception as e:
    tickers, sym_to_ind = [], {}
    st.error(f"Failed to fetch the Nifty 500 list from NSE: {e}")

if st.button("🚀 LAUNCH NIFTY 500 SCAN", use_container_width=True, type="primary") and tickers:

    with st.spinner(f"Downloading {len(tickers)} stocks in "
                    f"{-(-len(tickers)//CHUNK)} batched requests… (~1–2 min, cached 15 min)"):
        frames, failed = fetch_universe(tuple(tickers + ["^NSEI"]))
    nifty_df = frames.pop("^NSEI", None)

    # ---- Visible data health (no silent losses) ----
    ok, bad = len(frames), len([f for f in failed if f != "^NSEI"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Stocks downloaded", ok)
    c2.metric("Failed / missing", bad)
    c3.metric("Coverage", f"{ok / max(len(tickers),1) * 100:.0f}%")
    if bad:
        with st.expander(f"⚠️ {bad} symbols had no data (rate-limited, renamed, or delisted)"):
            st.write(", ".join(s.replace(".NS", "") for s in failed if s != "^NSEI"))
        if bad > len(tickers) * 0.2:
            st.warning("More than 20% of the universe failed — results are NOT a full market "
                       "scan. Wait a few minutes and re-run before trusting the signal list.")

    st.subheader("🌐 Macro Market Trend (Nifty 50)")
    macro_banner(nifty_df)
    st.markdown("---")

    # ---- Scan ----
    results = []
    prog = st.progress(0.0, text="Analysing…")
    items = list(frames.items())
    for i, (sym, df) in enumerate(items):
        try:
            row = scan_frame(sym, sym_to_ind.get(sym, "—"), df)
            if row:
                results.append(row)
        except Exception:
            pass
        if i % 25 == 0 or i == len(items) - 1:
            prog.progress((i + 1) / len(items), text=f"Analysing… {i+1}/{len(items)}")
    prog.empty()

    if not results:
        st.warning("No stocks met the criteria today — that itself is information: "
                   "a thin signal list usually means a weak or choppy market.")
    else:
        df_res = pd.DataFrame(results).sort_values(["Score", "RSI"],
                                                   ascending=[False, False])
        st.session_state["scan_results"] = df_res
        st.session_state["scan_frames"] = frames

# ---- Render results (persists across chart-selector reruns) ----
if "scan_results" in st.session_state:
    df_res = st.session_state["scan_results"]
    frames = st.session_state["scan_frames"]

    st.subheader("🏆 Trading Opportunities")
    t1, t2, t3, t4 = st.tabs(["All Signals", "🔥 Breakouts (4)", "🚀 Trend Riders (3)",
                              "🎯 Early Reversals (2)"])
    with t1: st.dataframe(df_res, use_container_width=True, hide_index=True)
    with t2: st.dataframe(df_res[df_res["Score"] == 4], use_container_width=True, hide_index=True)
    with t3: st.dataframe(df_res[df_res["Score"] == 3], use_container_width=True, hide_index=True)
    with t4: st.dataframe(df_res[df_res["Score"] == 2], use_container_width=True, hide_index=True)

    st.download_button("📦 Download CSV Report",
                       df_res.to_csv(index=False).encode("utf-8"),
                       "Nifty500_Signals.csv", "text/csv")
    st.markdown("---")

    # ==========================================
    # 8. CHART VIEWER — reuses batch data, zero extra calls
    # ==========================================
    st.subheader("🔍 Chart Viewer")
    st.caption("Uses already-downloaded data — no extra Yahoo requests.")
    sel = st.selectbox("Select symbol:", df_res["Symbol"].tolist())

    if sel:
        cdf = frames.get(sel + ".NS")
        if cdf is not None:
            row = df_res[df_res["Symbol"] == sel].iloc[0]
            cdf = cdf.copy()
            cdf["EMA20"] = cdf["Close"].ewm(span=20, adjust=False).mean()
            prior_h20 = float(cdf["High"].rolling(20).max().iloc[-2])

            fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                row_heights=[0.78, 0.22], vertical_spacing=0.04)
            fig.add_trace(go.Candlestick(
                x=cdf.index, open=cdf["Open"], high=cdf["High"],
                low=cdf["Low"], close=cdf["Close"], name="Price",
                increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
                increasing_fillcolor="#26a69a", decreasing_fillcolor="#ef5350"),
                row=1, col=1)
            fig.add_trace(go.Scatter(x=cdf.index, y=cdf["EMA20"], name="20 EMA",
                                     line=dict(color="#ff9800", width=2)), row=1, col=1)
            for y, nm, clr in [(prior_h20, "20D high (breakout)", "#2962ff"),
                               (row["Stop Loss"], "Stop", "#ef5350"),
                               (row["Target (1:2)"], "Target 1:2", "#26a69a")]:
                fig.add_hline(y=y, line=dict(color=clr, width=1, dash="dash"),
                              annotation_text=nm, annotation_font_color=clr,
                              annotation_font_size=10, row=1, col=1)
            vol_c = ["#26a69a" if cdf["Close"].iloc[i] >= cdf["Open"].iloc[i]
                     else "#ef5350" for i in range(len(cdf))]
            fig.add_trace(go.Bar(x=cdf.index, y=cdf["Volume"], name="Volume",
                                 marker_color=vol_c, opacity=0.6), row=2, col=1)
            fig.update_layout(
                title=f"{sel} — {row['Setup']}  ·  Risk {row['Risk %']:.1f}%",
                height=620, template="plotly_dark",
                paper_bgcolor="#131722", plot_bgcolor="#131722",
                xaxis_rangeslider_visible=False,
                legend=dict(orientation="h", y=1.04, x=0),
                margin=dict(l=20, r=20, t=60, b=20))
            st.plotly_chart(fig, use_container_width=True)

st.caption("Educational analysis — not investment advice. "
           "Always verify signals against broader market context and manage risk.")
