"""
analysis.py — Technical analysis engine for Indian stocks.

Pure pandas/numpy. No external data source here so it can be reused by both
the live Flask app (which feeds it yfinance data) and the offline demo.

Everything returns plain Python / DataFrame values so the web layer can render.
"""

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
#  Indicator math
# --------------------------------------------------------------------------- #
def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(series: pd.Series, fast=12, slow=26, signal=9):
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def bollinger(series: pd.Series, period=20, mult=2):
    mid = series.rolling(period).mean()
    sd = series.rolling(period).std()
    return mid + mult * sd, mid, mid - mult * sd


def heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    """Heikin-Ashi candles — smooth noise, make the trend obvious."""
    ha = pd.DataFrame(index=df.index)
    ha["Close"] = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4
    ha_open = [(df["Open"].iloc[0] + df["Close"].iloc[0]) / 2]
    for i in range(1, len(df)):
        ha_open.append((ha_open[i - 1] + ha["Close"].iloc[i - 1]) / 2)
    ha["Open"] = ha_open
    ha["High"] = pd.concat([df["High"], ha["Open"], ha["Close"]], axis=1).max(axis=1)
    ha["Low"] = pd.concat([df["Low"], ha["Open"], ha["Close"]], axis=1).min(axis=1)
    return ha


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Attach every indicator column used by the signal engine + chart."""
    df = df.copy()
    df["EMA20"] = ema(df["Close"], 20)
    df["EMA50"] = ema(df["Close"], 50)
    df["EMA200"] = ema(df["Close"], 200)
    df["RSI"] = rsi(df["Close"], 14)
    df["MACD"], df["MACDsig"], df["MACDhist"] = macd(df["Close"])
    df["BBup"], df["BBmid"], df["BBlow"] = bollinger(df["Close"])
    df["ATR"] = atr(df, 14)
    df["VolAvg20"] = df["Volume"].rolling(20).mean()
    return df


# --------------------------------------------------------------------------- #
#  Signal engine  ->  ENTER / WAIT / AVOID
# --------------------------------------------------------------------------- #
def analyse(df: pd.DataFrame) -> dict:
    """
    Combine trend, momentum, volume and volatility into a single verdict.
    Returns a dict the frontend renders directly.
    """
    d = enrich(df)
    last = d.iloc[-1]
    prev = d.iloc[-2]

    price = float(last["Close"])
    checks = []          # (label, state, weight, note)  state: bull/bear/neutral

    def add(label, state, weight, note):
        checks.append({"label": label, "state": state, "weight": weight, "note": note})

    # 1. Long-term trend
    if price > last["EMA200"]:
        add("Long-term trend (200 EMA)", "bull", 2, "Price above 200 EMA — primary trend is up")
    else:
        add("Long-term trend (200 EMA)", "bear", 2, "Price below 200 EMA — primary trend is down")

    # 2. Medium trend (EMA alignment)
    if last["EMA20"] > last["EMA50"]:
        add("Trend alignment (20>50 EMA)", "bull", 1.5, "Short EMA above long EMA — momentum favours buyers")
    else:
        add("Trend alignment (20>50 EMA)", "bear", 1.5, "Short EMA below long EMA — buyers not in control")

    # 3. Price vs 20 EMA (immediate)
    if price > last["EMA20"]:
        add("Price vs 20 EMA", "bull", 1, "Trading above 20 EMA — near-term strength")
    else:
        add("Price vs 20 EMA", "bear", 1, "Trading below 20 EMA — near-term weakness")

    # 4. RSI
    rsi_v = float(last["RSI"])
    if rsi_v >= 70:
        add("RSI (14)", "bear", 1.5, f"RSI {rsi_v:.0f} — overbought, chasing here is risky")
    elif rsi_v <= 30:
        add("RSI (14)", "neutral", 1, f"RSI {rsi_v:.0f} — oversold, watch for a reversal, don't catch a falling knife")
    elif 45 <= rsi_v <= 65 and rsi_v > float(prev["RSI"]):
        add("RSI (14)", "bull", 1.5, f"RSI {rsi_v:.0f} rising in the healthy zone")
    else:
        add("RSI (14)", "neutral", 0.5, f"RSI {rsi_v:.0f} — no clear momentum edge")

    # 5. MACD
    if last["MACD"] > last["MACDsig"] and last["MACDhist"] > prev["MACDhist"]:
        add("MACD", "bull", 1.5, "MACD above signal and histogram expanding — momentum building")
    elif last["MACD"] < last["MACDsig"]:
        add("MACD", "bear", 1.5, "MACD below signal — momentum against you")
    else:
        add("MACD", "neutral", 0.5, "MACD flat — momentum undecided")

    # 6. Volume confirmation
    up_day = price > float(prev["Close"])
    vol_ratio = float(last["Volume"]) / float(last["VolAvg20"]) if last["VolAvg20"] else 1
    if up_day and vol_ratio >= 1.2:
        add("Volume", "bull", 1, f"Up day on {vol_ratio:.1f}x average volume — real buying interest")
    elif not up_day and vol_ratio >= 1.2:
        add("Volume", "bear", 1, f"Down day on {vol_ratio:.1f}x average volume — distribution")
    else:
        add("Volume", "neutral", 0.5, f"Volume {vol_ratio:.1f}x average — no strong conviction")

    # 7. Bollinger position (extension check)
    if price >= last["BBup"]:
        add("Bollinger position", "neutral", 1, "At upper band — extended, better to wait for a pullback")
    elif price <= last["BBlow"]:
        add("Bollinger position", "neutral", 1, "At lower band — stretched down, wait for stabilisation")
    else:
        add("Bollinger position", "bull", 0.5, "Inside bands — room to move")

    # ---- Score ----
    bull = sum(c["weight"] for c in checks if c["state"] == "bull")
    bear = sum(c["weight"] for c in checks if c["state"] == "bear")
    total = bull + bear if (bull + bear) else 1
    score = round((bull - bear) / total * 100)  # -100..+100

    overbought = rsi_v >= 70 or price >= last["BBup"]

    # ---- Verdict ----
    if score >= 35 and not overbought:
        verdict, vclass = "ENTER", "enter"
        headline = "Conditions favour a long entry."
    elif score >= 35 and overbought:
        verdict, vclass = "WAIT", "wait"
        headline = "Trend is up but the stock is extended — wait for a pullback to the 20 EMA."
    elif score <= -35:
        verdict, vclass = "AVOID", "avoid"
        headline = "Trend and momentum are against a long — avoid buying / consider staying out."
    else:
        verdict, vclass = "WAIT", "wait"
        headline = "Signals are mixed — no edge right now. Wait for confirmation."

    # ---- Trade plan (only meaningful for ENTER, shown as guidance otherwise) ----
    atr_v = float(last["ATR"])
    recent_low = float(d["Low"].tail(10).min())
    stop = round(min(recent_low, price - 1.5 * atr_v), 2)
    risk = max(price - stop, 0.01)
    plan = {
        "entry": round(price, 2),
        "stop": stop,
        "target1": round(price + 2 * risk, 2),   # 1:2 R:R
        "target2": round(price + 3 * risk, 2),   # 1:3 R:R
        "risk_per_share": round(risk, 2),
        "atr": round(atr_v, 2),
    }

    return {
        "verdict": verdict,
        "vclass": vclass,
        "headline": headline,
        "score": score,
        "bull": bull,
        "bear": bear,
        "price": round(price, 2),
        "rsi": round(rsi_v, 1),
        "checks": checks,
        "plan": plan,
        "df": d,
    }


# --------------------------------------------------------------------------- #
#  V2 additions: intraday tools, patterns, pivots, MTF, position sizing
# --------------------------------------------------------------------------- #
def vwap(df: pd.DataFrame) -> pd.Series:
    """Session-anchored VWAP (resets each day) — the intraday institution line."""
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    day = df.index.normalize() if hasattr(df.index, "normalize") else df.index.date
    pv = (tp * df["Volume"]).groupby(day).cumsum()
    vv = df["Volume"].groupby(day).cumsum()
    return pv / vv.replace(0, np.nan)


def supertrend(df: pd.DataFrame, period=10, mult=3.0):
    """Supertrend — very popular with Indian intraday traders. Returns (line, direction)."""
    a = atr(df, period)
    hl2 = (df["High"] + df["Low"]) / 2
    upper = hl2 + mult * a
    lower = hl2 - mult * a
    st = pd.Series(index=df.index, dtype=float)
    direction = pd.Series(index=df.index, dtype=int)
    st.iloc[0], direction.iloc[0] = lower.iloc[0], 1
    for i in range(1, len(df)):
        c, pc = df["Close"].iloc[i], st.iloc[i - 1]
        if direction.iloc[i - 1] == 1:
            lo = max(lower.iloc[i], pc)
            if c < lo:
                direction.iloc[i], st.iloc[i] = -1, min(upper.iloc[i], upper.iloc[i])
            else:
                direction.iloc[i], st.iloc[i] = 1, lo
        else:
            up = min(upper.iloc[i], pc)
            if c > up:
                direction.iloc[i], st.iloc[i] = 1, lower.iloc[i]
            else:
                direction.iloc[i], st.iloc[i] = -1, up
    return st, direction


def pivots_classic(prev_high, prev_low, prev_close):
    """Classic floor-trader pivots from the previous session."""
    p = (prev_high + prev_low + prev_close) / 3
    return {
        "P": p,
        "R1": 2 * p - prev_low, "S1": 2 * p - prev_high,
        "R2": p + (prev_high - prev_low), "S2": p - (prev_high - prev_low),
    }


def detect_patterns(df: pd.DataFrame, lookback=3) -> list:
    """Detect classic candle patterns on the last few bars (Standard candles)."""
    out = []
    d = df.tail(lookback + 1)
    for i in range(1, len(d)):
        o, h, l, c = d["Open"].iloc[i], d["High"].iloc[i], d["Low"].iloc[i], d["Close"].iloc[i]
        po, pc = d["Open"].iloc[i - 1], d["Close"].iloc[i - 1]
        body = abs(c - o); rng = max(h - l, 1e-9)
        up_wick = h - max(o, c); dn_wick = min(o, c) - l
        when = "latest bar" if i == len(d) - 1 else f"{len(d)-1-i} bar(s) ago"
        if body / rng < 0.12:
            out.append(("Doji", "neutral", f"Indecision ({when}) — wait for the next bar to pick a side"))
        elif dn_wick > 2 * body and up_wick < body and c > o:
            out.append(("Hammer", "bull", f"Long lower wick ({when}) — buyers defended the low"))
        elif up_wick > 2 * body and dn_wick < body and c < o:
            out.append(("Shooting star", "bear", f"Long upper wick ({when}) — sellers rejected the high"))
        elif c > o and pc < po and c > po and o < pc:
            out.append(("Bullish engulfing", "bull", f"Green body engulfed prior red ({when}) — reversal signal"))
        elif c < o and pc > po and c < po and o > pc:
            out.append(("Bearish engulfing", "bear", f"Red body engulfed prior green ({when}) — reversal signal"))
    return out[-3:]


def position_size(capital: float, risk_pct: float, entry: float, stop: float) -> dict:
    risk_amt = capital * risk_pct / 100
    per_share = max(entry - stop, 0.01)
    qty = int(risk_amt // per_share)
    return {"risk_amount": round(risk_amt, 2), "qty": qty,
            "deploy": round(qty * entry, 2)}


def analyse_v2(df: pd.DataFrame, mode: str = "swing",
               htf_bullish: bool | None = None,
               market_bullish: bool | None = None,
               capital: float = 100000, risk_pct: float = 1.0) -> dict:
    """
    Mode-aware verdict.
      swing:    daily bars — EMA/RSI/MACD/volume core (v1 engine) + patterns + MTF.
      intraday: 15m/1h bars — adds VWAP, Supertrend, pivots; tighter stops.
    htf_bullish: higher-timeframe trend filter (e.g. daily trend when trading 15m).
    market_bullish: Nifty 50 trend filter.
    """
    base = analyse(df)          # v1 engine does the core checks
    d = base["df"]
    last = d.iloc[-1]
    price = base["price"]
    checks = base["checks"]

    def add(label, state, weight, note):
        checks.append({"label": label, "state": state, "weight": weight, "note": note})

    extras = {}

    if mode == "intraday":
        d["VWAP"] = vwap(d)
        st_line, st_dir = supertrend(d)
        d["ST"], d["STdir"] = st_line, st_dir
        vw = float(d["VWAP"].iloc[-1])
        if price > vw:
            add("VWAP", "bull", 2, f"Above VWAP (₹{vw:.2f}) — intraday buyers in control")
        else:
            add("VWAP", "bear", 2, f"Below VWAP (₹{vw:.2f}) — institutions selling into strength")
        if int(st_dir.iloc[-1]) == 1:
            add("Supertrend (10,3)", "bull", 1.5, f"Supertrend green at ₹{float(st_line.iloc[-1]):.2f} — trailing support")
        else:
            add("Supertrend (10,3)", "bear", 1.5, f"Supertrend red at ₹{float(st_line.iloc[-1]):.2f} — overhead pressure")
        # pivots from previous session
        days = d.index.normalize().unique()
        if len(days) >= 2:
            prev = d[d.index.normalize() == days[-2]]
            piv = pivots_classic(float(prev["High"].max()), float(prev["Low"].min()),
                                 float(prev["Close"].iloc[-1]))
            extras["pivots"] = {k: round(v, 2) for k, v in piv.items()}
            if price > piv["P"]:
                add("Pivot bias", "bull", 0.5, f"Above daily pivot ₹{piv['P']:.2f}")
            else:
                add("Pivot bias", "bear", 0.5, f"Below daily pivot ₹{piv['P']:.2f}")

    # Multi-timeframe confluence
    if htf_bullish is True:
        add("Higher timeframe", "bull", 2, "Daily trend is up — trading with the bigger tide")
    elif htf_bullish is False:
        add("Higher timeframe", "bear", 2, "Daily trend is down — longs here are counter-trend")

    # Market (Nifty) filter
    if market_bullish is True:
        add("Nifty 50 filter", "bull", 1, "Index above its 50 EMA — market tailwind")
    elif market_bullish is False:
        add("Nifty 50 filter", "bear", 1, "Index below its 50 EMA — market headwind, longs need extra caution")

    # Patterns
    pats = detect_patterns(d)
    for name, state, note in pats:
        add(f"Pattern: {name}", state, 0.75, note)
    extras["patterns"] = pats

    # Rescore
    bull = sum(c["weight"] for c in checks if c["state"] == "bull")
    bear = sum(c["weight"] for c in checks if c["state"] == "bear")
    total = bull + bear if (bull + bear) else 1
    score = round((bull - bear) / total * 100)
    rsi_v = base["rsi"]
    overbought = rsi_v >= 70 or price >= float(last["BBup"])

    if score >= 35 and not overbought:
        verdict, vclass = "ENTER", "enter"
        headline = ("Intraday conditions favour a long — enter above VWAP with Supertrend as trail."
                    if mode == "intraday" else "Conditions favour a swing long entry.")
    elif score >= 35 and overbought:
        verdict, vclass = "WAIT", "wait"
        headline = "Trend is up but extended — wait for a pullback (20 EMA / VWAP) instead of chasing."
    elif score <= -35:
        verdict, vclass = "AVOID", "avoid"
        headline = "Trend and momentum are against a long — stay out or look elsewhere."
    else:
        verdict, vclass = "WAIT", "wait"
        headline = "Signals are mixed — no edge right now. Wait for confirmation."

    # Trade plan: intraday uses tighter ATR stop
    atr_v = float(last["ATR"])
    if mode == "intraday":
        stop = round(price - 1.0 * atr_v, 2)
        if "ST" in d and int(d["STdir"].iloc[-1]) == 1:
            stop = round(max(stop, float(d["ST"].iloc[-1])), 2)
    else:
        recent_low = float(d["Low"].tail(10).min())
        stop = round(min(recent_low, price - 1.5 * atr_v), 2)
    risk = max(price - stop, 0.01)
    plan = {"entry": round(price, 2), "stop": stop,
            "target1": round(price + 2 * risk, 2), "target2": round(price + 3 * risk, 2),
            "risk_per_share": round(risk, 2), "atr": round(atr_v, 2)}
    plan.update(position_size(capital, risk_pct, price, stop))

    base.update({"verdict": verdict, "vclass": vclass, "headline": headline,
                 "score": score, "bull": bull, "bear": bear, "checks": checks,
                 "plan": plan, "mode": mode, "extras": extras, "df": d})
    return base
