"""
streamlit_app.py — Indian Stock Analyzer for Streamlit Community Cloud.

Multi-stock screener + drill-down detail view.
Timeframes: 1d (swing) / 1h / 15m (intraday with VWAP, Supertrend, pivots).
Reuses analysis.py unchanged.

Run locally:  streamlit run streamlit_app.py
"""

import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analysis import analyse_v2, ema, heikin_ashi

# ---------------------------------------------------------------- config ----
st.set_page_config(page_title="Indian Stock Analyzer", page_icon="📈",
                   layout="wide")

INK, MUTED, GRID = "#0F1729", "#5B6472", "#E7EBF2"
BULL, BEAR, INDIGO, AMBER = "#0B9E5B", "#E23D3D", "#3538CD", "#E08A00"
VCOL = {"enter": BULL, "wait": AMBER, "avoid": BEAR}

st.markdown("""
<style>
  .stApp { background:#EEF1F6; }
  h1,h2,h3 { letter-spacing:-.02em; }
  .badge { display:inline-block; color:#fff; font-weight:700; letter-spacing:.06em;
           padding:6px 16px; border-radius:999px; font-size:15px; }
  .kv { display:flex; justify-content:space-between; padding:6px 0;
        border-bottom:1px solid #F1F3F7; font-size:14px; }
  .kv b { font-family:monospace; }
  .note { color:#5B6472; font-size:12.5px; line-height:1.5; }
  .check { display:flex; gap:10px; padding:9px 0; border-bottom:1px solid #F1F3F7; }
  .dot { width:9px; height:9px; border-radius:50%; margin-top:5px; flex:0 0 auto; }
  .clabel { font-weight:600; font-size:13.5px; }
  .ctag { font-size:11px; font-weight:700; float:right; }
  .cnote { color:#5B6472; font-size:12.5px; }
</style>""", unsafe_allow_html=True)

TIMEFRAMES = {
    "1 day — swing":     ("1d",  "1y",  "swing"),
    "1 hour — intraday": ("60m", "3mo", "intraday"),
    "15 min — intraday": ("15m", "1mo", "intraday"),
}

# ------------------------------------------------------------- data layer ---
import time

def _split_batch(raw: pd.DataFrame, tickers: list[str]) -> dict:
    """Split a multi-ticker yf.download result into per-ticker OHLCV frames."""
    out = {}
    cols = ["Open", "High", "Low", "Close", "Volume"]
    for t in tickers:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                d = raw[t] if t in raw.columns.get_level_values(0) else raw.xs(
                    t, axis=1, level=1)
            else:                       # single-ticker result
                d = raw
            d = d[cols].dropna()
            if len(d):
                out[t] = d
        except Exception:
            pass
    return out


@st.cache_data(ttl=900, show_spinner=False)
def fetch_batch(tickers: tuple, interval: str, period: str) -> dict:
    """ONE request for the whole watchlist, with retry/backoff on rate limits.
    Cached 15 min so reruns / other viewers don't re-hit Yahoo."""
    tickers = list(tickers)
    last_err = None
    for attempt in range(3):
        try:
            raw = yf.download(tickers, period=period, interval=interval,
                              auto_adjust=False, progress=False,
                              group_by="ticker", threads=False)
            if raw is not None and len(raw):
                got = _split_batch(raw, tickers)
                if got:
                    return got
            last_err = "empty response"
        except Exception as e:
            last_err = str(e)
        time.sleep(8 * (attempt + 1))          # 8s, 16s backoff
    raise RuntimeError(f"Yahoo rate-limited all attempts: {last_err}")


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_daily_batch(tickers: tuple) -> dict:
    """Daily data for HTF/Nifty filters — one request, cached 30 min."""
    return fetch_batch(tickers, "1d", "1y")


def trend_bullish(df: pd.DataFrame | None):
    try:
        return bool(df["Close"].iloc[-1] > ema(df["Close"], 50).iloc[-1])
    except Exception:
        return None


# Renamed/delisted tickers (kept up to date manually)
REMAP = {
    "TATAMOTORS": ("TMPV", "Tata Motors demerged Oct 2025 — passenger business is TMPV, commercial is TMCV"),
    "TATAMOTORS.NS": ("TMPV.NS", "Tata Motors demerged Oct 2025 — passenger business is TMPV, commercial is TMCV"),
}

def resolve(sym: str) -> tuple[str, str | None]:
    s = sym.strip().upper()
    note = None
    if s in REMAP:
        s, note = REMAP[s]
    return (s if "." in s else s + ".NS"), note

# ------------------------------------------------------------------ chart ---
def make_fig(df, candle_mode, mode, extras):
    if candle_mode == "Heikin-Ashi":
        ha = heikin_ashi(df)
        o, h, l, c = ha["Open"], ha["High"], ha["Low"], ha["Close"]
    else:
        o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]

    fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                        row_heights=[0.52, 0.13, 0.17, 0.18], vertical_spacing=0.03,
                        subplot_titles=("", "Volume", "RSI (14)", "MACD (12,26,9)"))
    fig.add_trace(go.Scatter(x=df.index, y=df["BBup"], line=dict(width=0),
                             hoverinfo="skip", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["BBlow"], line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(53,56,205,0.10)",
                             hoverinfo="skip", name="Bollinger 20,2"), row=1, col=1)
    fig.add_trace(go.Candlestick(x=df.index, open=o, high=h, low=l, close=c,
                                 name="Price", increasing_line_color=BULL,
                                 decreasing_line_color=BEAR,
                                 increasing_fillcolor=BULL,
                                 decreasing_fillcolor=BEAR), row=1, col=1)
    for col, color, nm in [("EMA20", INDIGO, "EMA 20"), ("EMA50", AMBER, "EMA 50"),
                           ("EMA200", "#8A94A6", "EMA 200")]:
        fig.add_trace(go.Scatter(x=df.index, y=df[col],
                                 line=dict(color=color, width=1.4), name=nm),
                      row=1, col=1)
    if mode == "intraday":
        if "VWAP" in df:
            fig.add_trace(go.Scatter(x=df.index, y=df["VWAP"], name="VWAP",
                                     line=dict(color="#0F766E", width=1.8, dash="dot")),
                          row=1, col=1)
        if "ST" in df:
            fig.add_trace(go.Scatter(x=df.index, y=df["ST"].where(df["STdir"] == 1),
                                     line=dict(color=BULL, width=1.6), name="Supertrend"),
                          row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df["ST"].where(df["STdir"] == -1),
                                     line=dict(color=BEAR, width=1.6), showlegend=False),
                          row=1, col=1)
        if extras and extras.get("pivots"):
            for k, val in extras["pivots"].items():
                clr = BULL if k.startswith("S") else BEAR if k.startswith("R") else MUTED
                fig.add_hline(y=val, line=dict(color=clr, width=1, dash="dash"),
                              annotation_text=k, annotation_font_size=10,
                              annotation_font_color=clr, row=1, col=1)
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]),
                                      dict(bounds=[15.5, 9.25], pattern="hour")])
    vol_colors = [BULL if df["Close"].iloc[i] >= df["Open"].iloc[i] else BEAR
                  for i in range(len(df))]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vol_colors,
                         opacity=0.5, name="Volume"), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                             line=dict(color=INDIGO, width=1.3)), row=3, col=1)
    fig.add_hline(y=70, line=dict(color=BEAR, width=1, dash="dot"), row=3, col=1)
    fig.add_hline(y=30, line=dict(color=BULL, width=1, dash="dot"), row=3, col=1)
    fig.add_trace(go.Bar(x=df.index, y=df["MACDhist"], opacity=0.5, name="Hist",
                         marker_color=[BULL if v >= 0 else BEAR for v in df["MACDhist"]]),
                  row=4, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                             line=dict(color=INDIGO, width=1.2)), row=4, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACDsig"], name="Signal",
                             line=dict(color=AMBER, width=1.2)), row=4, col=1)
    fig.update_layout(template="plotly_white", height=740,
                      margin=dict(l=10, r=10, t=24, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
                      font=dict(color=INK, size=12),
                      xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.05, x=0, font=dict(size=11)),
                      hovermode="x unified", dragmode="pan")
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    return fig

# ---------------------------------------------------------------- sidebar ---
with st.sidebar:
    st.title("📈 Scan settings")
    symbols_txt = st.text_area("Watchlist (one symbol per line)",
                               "RELIANCE\nTCS\nHDFCBANK\nINFY\nTMPV\nICICIBANK",
                               height=170)
    tf_label = st.selectbox("Timeframe", list(TIMEFRAMES.keys()))
    candle_mode = st.radio("Candles", ["Standard", "Heikin-Ashi"], horizontal=True)
    capital = st.number_input("Capital (₹)", 10000, 100000000, 100000, step=10000)
    risk_pct = st.number_input("Risk per trade (%)", 0.25, 5.0, 1.0, step=0.25)
    run = st.button("Scan watchlist", type="primary", use_container_width=True)
    st.caption("NSE symbols — '.NS' added automatically. "
               "Educational analysis, not investment advice.")

interval, period, mode = TIMEFRAMES[tf_label]
# one symbol per line (commas also tolerated), de-duplicated, max 12
_raw = symbols_txt.replace(",", "\n").splitlines()
symbols, _seen = [], set()
for x in _raw:
    x = x.strip().upper()
    if x and x not in _seen:
        _seen.add(x); symbols.append(x)
symbols = symbols[:12]

# ------------------------------------------------------------------- scan ---
if run or "results" not in st.session_state or \
        st.session_state.get("scan_key") != (symbols_txt, tf_label, capital, risk_pct):
    results, errors = {}, []
    resolved, notes = [], []
    for sym in symbols:
        t, note = resolve(sym)
        if note:
            errors.append(f"{sym} → {t}: {note}")
        resolved.append(t)

    with st.spinner("Fetching data (single batched request)…"):
        # one daily batch: all tickers + Nifty (covers HTF filter + market filter)
        daily = {}
        try:
            daily = fetch_daily_batch(tuple(sorted(set(resolved + ["^NSEI"]))))
        except Exception as e:
            errors.append(f"Daily data: {e}")
        mkt = trend_bullish(daily.get("^NSEI"))

        # intraday needs a second batch at the chosen interval; swing reuses daily
        if mode == "intraday":
            try:
                frames = fetch_batch(tuple(sorted(set(resolved))), interval, period)
            except Exception as e:
                frames = {}
                errors.append(f"Intraday data: {e}")
        else:
            frames = daily

    prog = st.progress(0.0, text="Analysing…")
    for i, t in enumerate(resolved):
        try:
            df = frames.get(t)
            if df is None or len(df) < 60:
                raise ValueError("no data / not enough bars (rate-limited or bad symbol)")
            htf = trend_bullish(daily.get(t)) if mode == "intraday" else None
            r = analyse_v2(df, mode=mode, htf_bullish=htf, market_bullish=mkt,
                           capital=capital, risk_pct=risk_pct)
            r["prev_close"] = float(df["Close"].iloc[-2])
            results[t] = r
        except Exception as e:
            errors.append(f"{t}: {e}")
        prog.progress((i + 1) / max(len(resolved), 1),
                      text=f"Analysing {t} ({i+1}/{len(resolved)})")
    prog.empty()
    st.session_state.update(results=results, errors=errors, market=mkt,
                            scan_key=(symbols_txt, tf_label, capital, risk_pct))

results = st.session_state.get("results", {})
errors = st.session_state.get("errors", [])
mkt = st.session_state.get("market")

# ----------------------------------------------------------------- header ---
st.title("Indian Stock Analyzer")
st.caption(f"{tf_label} · {candle_mode} candles · "
           "Educational technical analysis — not investment advice.")
if mkt is True:
    st.success("Nifty 50 filter: **bullish** — index above its daily 50 EMA.", icon="🟢")
elif mkt is False:
    st.error("Nifty 50 filter: **bearish** — index below its daily 50 EMA. "
             "Be selective with longs.", icon="🔴")
for e in errors:
    st.warning(e if "\u2192" in e or "→" in e else f"Skipped {e}")

if not results:
    st.info("Enter a watchlist in the sidebar and press **Scan watchlist**.")
    st.stop()

# --------------------------------------------------------------- screener ---
rows = []
for t, r in sorted(results.items(), key=lambda kv: kv[1]["score"], reverse=True):
    chg = (r["price"] - r["prev_close"]) / r["prev_close"] * 100
    rows.append({"Symbol": t, "Price ₹": r["price"], "Change %": round(chg, 2),
                 "Verdict": r["verdict"], "Score": r["score"], "RSI": r["rsi"]})
tbl = pd.DataFrame(rows)

def _style(row):
    c = VCOL[{"ENTER": "enter", "WAIT": "wait", "AVOID": "avoid"}[row["Verdict"]]]
    return [f"color:{c}; font-weight:700" if col == "Verdict" else "" for col in row.index]

st.subheader("Watchlist scan")
st.dataframe(tbl.style.apply(_style, axis=1)
             .format({"Price ₹": "{:.2f}", "Change %": "{:+.2f}", "Score": "{:+d}"}),
             use_container_width=True, hide_index=True)

# ----------------------------------------------------------------- detail ---
sel = st.selectbox("Open detail view", list(tbl["Symbol"]))
r = results[sel]
p, v = r["plan"], r["vclass"]

left, right = st.columns([1, 2], gap="large")
with left:
    st.markdown(f'<span class="badge" style="background:{VCOL[v]}">● {r["verdict"]}</span>',
                unsafe_allow_html=True)
    st.markdown(f"**{r['headline']}**")
    st.progress(int((r["score"] + 100) / 2),
                text=f"Net score {r['score']:+d}  ·  bull {r['bull']:.1f} / bear {r['bear']:.1f}")

    st.markdown("##### Trade plan (if entering)")
    for label, val, cls in [("Entry (last close)", p["entry"], ""),
                            ("Stop-loss", p["stop"], BEAR),
                            ("Target 1 · 1:2 R", p["target1"], BULL),
                            ("Target 2 · 1:3 R", p["target2"], BULL),
                            ("Risk / share", p["risk_per_share"], ""),
                            ("ATR (14)", p["atr"], "")]:
        color = f"color:{cls}" if cls else ""
        st.markdown(f'<div class="kv"><span>{label}</span>'
                    f'<b style="{color}">₹{val:.2f}</b></div>', unsafe_allow_html=True)

    st.markdown(f"##### Position size (₹{capital:,.0f} · {risk_pct}% risk)")
    st.markdown(f'<div class="kv"><span>Max risk</span><b>₹{p["risk_amount"]:,.0f}</b></div>'
                f'<div class="kv"><span>Quantity</span><b>{p["qty"]} shares</b></div>'
                f'<div class="kv"><span>Capital deployed</span><b>₹{p["deploy"]:,.0f}</b></div>',
                unsafe_allow_html=True)

    piv = (r.get("extras") or {}).get("pivots")
    if piv:
        st.markdown("##### Daily pivots")
        st.markdown("".join(f'<div class="kv"><span>{k}</span><b>₹{val:.2f}</b></div>'
                            for k, val in piv.items()), unsafe_allow_html=True)

    st.markdown("##### Signal checklist")
    dot = {"bull": BULL, "bear": BEAR, "neutral": MUTED}
    tag = {"bull": "Bullish", "bear": "Bearish", "neutral": "Neutral"}
    for c in r["checks"]:
        st.markdown(
            f'<div class="check"><span class="dot" style="background:{dot[c["state"]]}"></span>'
            f'<div style="flex:1"><span class="clabel">{c["label"]}</span>'
            f'<span class="ctag" style="color:{dot[c["state"]]}">{tag[c["state"]]}</span>'
            f'<div class="cnote">{c["note"]}</div></div></div>',
            unsafe_allow_html=True)

with right:
    st.plotly_chart(make_fig(r["df"], candle_mode, r.get("mode", "swing"),
                             r.get("extras")),
                    use_container_width=True,
                    config={"scrollZoom": True, "displaylogo": False})
    st.markdown('<p class="note"><b>Reading it like a pro:</b> Standard candles for exact '
                'patterns and entries; Heikin-Ashi to hold the trend. Intraday mode adds '
                '<b>VWAP</b> (institutional fair-value line — longs are higher-probability '
                'above it), <b>Supertrend</b> (trailing stop) and <b>floor pivots</b> '
                '(S1/S2 supports, R1/R2 targets).</p>', unsafe_allow_html=True)
