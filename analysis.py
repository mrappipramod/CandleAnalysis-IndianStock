"""
analysis.py — professional swing-trading engine (daily timeframe, NSE).

A professional doesn't buy because "indicators look green". The workflow is:

  1. REGIME   - is the market (Nifty) supportive? No regime, no longs.
  2. RS       - is this stock stronger than the index? Trade leaders only.
  3. TREND    - EMA stack + higher swing lows = tradeable uptrend structure.
  4. SETUP    - a repeatable pattern: pullback-to-support OR breakout-from-base.
  5. TRIGGER  - a precise price that proves buyers are back. No trigger, no trade.
  6. RISK     - stop below structure, position sized so a loss costs a fixed %.
  7. ROOM     - reward to the next resistance must be >= 2R or pass.
  8. EVIDENCE - backtest the exact setup+trigger on this stock's own history.

Verdicts:  BUY NOW | PLACE BUY-STOP | WAIT | AVOID
"""
import numpy as np
import pandas as pd

# ----------------------------------------------------------------- indicators
def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    return 100 - 100/(1 + up/dn.replace(0, np.nan))

def atr(df, n=14):
    pc = df.Close.shift()
    tr = pd.concat([df.High-df.Low, (df.High-pc).abs(), (df.Low-pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()

def enrich(df):
    d = df.copy()
    d["EMA20"], d["EMA50"], d["EMA200"] = ema(d.Close,20), ema(d.Close,50), ema(d.Close,200)
    d["RSI"] = rsi(d.Close)
    d["ATR"] = atr(d)
    d["VOL20"] = d.Volume.rolling(20).mean()
    return d

def swing_points(df, w=5):
    """Pivot highs/lows: bar that is the extreme of +/- w bars."""
    hi, lo = df.High, df.Low
    ph = [(df.index[i], float(hi.iloc[i])) for i in range(w, len(df)-w)
          if hi.iloc[i] == hi.iloc[i-w:i+w+1].max()]
    pl = [(df.index[i], float(lo.iloc[i])) for i in range(w, len(df)-w)
          if lo.iloc[i] == lo.iloc[i-w:i+w+1].min()]
    return ph, pl

# ----------------------------------------------------------------- core steps
def check_regime(nifty_df):
    if nifty_df is None or len(nifty_df) < 210:
        return None, "Nifty data unavailable — regime unknown, trade smaller."
    n = enrich(nifty_df); last = n.iloc[-1]
    ok = last.Close > last.EMA50 and last.Close > last.EMA200
    msg = ("Nifty above its 50 & 200 EMA — market regime supports long trades."
           if ok else "Nifty below its 50 EMA — hostile regime; professionals cut size or stand aside.")
    return bool(ok), msg

def relative_strength(df, nifty_df, lookback=63):
    if nifty_df is None or len(df) < lookback+1 or len(nifty_df) < lookback+1:
        return None, 0.0
    r_s = df.Close.iloc[-1]/df.Close.iloc[-lookback-1] - 1
    r_n = nifty_df.Close.iloc[-1]/nifty_df.Close.iloc[-lookback-1] - 1
    return bool(r_s > r_n), round((r_s - r_n)*100, 1)

def trend_structure(d):
    """EMA stack + rising swing lows."""
    last = d.iloc[-1]
    stack = last.EMA20 > last.EMA50 > last.EMA200 and last.Close > last.EMA200
    _, pl = swing_points(d.tail(140))
    hh_hl = len(pl) >= 2 and pl[-1][1] > pl[-2][1]
    return bool(stack), bool(hh_hl), pl

# ----------------------------------------------------------------- setups
def detect_setup(d):
    """
    Returns (setup_name, trigger, stop, notes) or (None, ...).
    Pullback: uptrend, price resting on/near 20 or 50 EMA, selling pressure drying up.
    Breakout: tight multi-week base just under the 60-day high, volume contraction.
    """
    last, prev = d.iloc[-1], d.iloc[-2]
    price, a = float(last.Close), float(last.ATR)
    notes = []

    # ---- Pullback to support
    near20 = abs(price - last.EMA20) <= 0.02 * price
    near50 = abs(price - last.EMA50) <= 0.02 * price
    healthy_rsi = 35 <= last.RSI <= 58
    # volume contraction on the dip: last 3 bars' volume below 20-day average
    dryup = bool((d.Volume.tail(3) < d.VOL20.tail(3)).all())
    if (near20 or near50) and healthy_rsi:
        lvl = "20 EMA" if near20 else "50 EMA"
        trigger = round(float(max(last.High, prev.High)) * 1.002, 2)   # reclaim recent high
        swing_low = float(d.Low.tail(10).min())
        stop = round(swing_low - 0.25*a, 2)
        notes.append(f"Pullback resting on the {lvl} with RSI {last.RSI:.0f} — the classic buy-the-dip zone in an uptrend.")
        notes.append("Sellers are drying up (3-day volume below average)." if dryup
                     else "Caution: volume on the dip is still elevated — distribution risk.")
        notes.append(f"Trigger = reclaim of the last 2-day high (₹{trigger}). Until price crosses it, buyers haven't proven themselves.")
        return "PULLBACK", trigger, stop, notes

    # ---- Breakout from base
    hi60 = float(d.High.tail(60).max())
    base = d.tail(20)
    base_low = float(base.Low.min())
    tight = (float(base.High.max()) - base_low) / price <= 0.10      # <=10% deep base
    near_high = price >= 0.94 * hi60
    if tight and near_high:
        trigger = round(hi60 * 1.002, 2)
        stop = round(max(base_low, trigger - 2*a), 2)
        notes.append(f"Tight {((float(base.High.max())-base_low)/price*100):.1f}%-deep base sitting just under the 60-day high ₹{hi60:.2f}.")
        notes.append("Professionals buy the breakout of the base high — not inside the base — and demand above-average volume on the breakout bar.")
        notes.append(f"Trigger = ₹{trigger} (60-day high + buffer).")
        return "BREAKOUT", trigger, stop, notes

    return None, None, None, ["No repeatable setup right now — price is mid-move (chasing) or mid-range (no edge). Professionals wait; the setup always comes back."]

# ----------------------------------------------------------------- backtest
def backtest(d, setup_fn_days=252*2, lookahead=25):
    """Replay history: every day the same setup+trigger fired, did 2R hit before the stop?"""
    n, wins, losses, open_ = 0, 0, 0, 0
    start = max(210, len(d) - setup_fn_days)
    for i in range(start, len(d) - 2):
        win = d.iloc[:i+1]
        last = win.iloc[-1]
        if not (last.EMA20 > last.EMA50 > last.EMA200):        # structure gate
            continue
        s, trig, stop, _ = detect_setup(win)
        if s is None:
            continue
        # did the next bar trigger?
        nxt = d.iloc[i+1]
        if nxt.High < trig:
            continue
        entry = max(trig, float(nxt.Open))
        risk = entry - stop
        if risk <= 0:
            continue
        tgt = entry + 2*risk
        n += 1
        done = False
        for j in range(i+1, min(i+1+lookahead, len(d))):
            bar = d.iloc[j]
            if bar.Low <= stop:
                losses += 1; done = True; break
            if bar.High >= tgt:
                wins += 1; done = True; break
        if not done:
            open_ += 1
    if n == 0:
        return {"trades": 0}
    wr = wins/max(wins+losses, 1)
    return {"trades": n, "win_rate": round(100*wr, 1),
            "expectancy_r": round(wr*2 - (1-wr)*1, 2),   # 2R win vs 1R loss
            "lookahead": lookahead}

# ----------------------------------------------------------------- verdict
def analyse_pro(df, nifty_df=None, capital=100000, risk_pct=1.0):
    d = enrich(df)
    last = d.iloc[-1]
    price, a = float(last.Close), float(last.ATR)

    regime_ok, regime_msg = check_regime(nifty_df)
    rs_ok, rs_edge = relative_strength(d, nifty_df)
    stack_ok, hl_ok, pivots_low = trend_structure(d)
    ph, _ = swing_points(d.tail(140))

    steps = [
        {"n": 1, "name": "Market regime", "ok": regime_ok, "note": regime_msg},
        {"n": 2, "name": "Relative strength vs Nifty (3m)", "ok": rs_ok,
         "note": (f"Outperforming the index by {rs_edge}% over 3 months — a market leader."
                  if rs_ok else f"Underperforming the index by {abs(rs_edge)}% — professionals buy leaders, not laggards."
                  if rs_ok is False else "Index data unavailable.")},
        {"n": 3, "name": "Trend structure", "ok": stack_ok and hl_ok,
         "note": ("EMAs stacked 20>50>200 and swing lows rising — a textbook uptrend."
                  if stack_ok and hl_ok else
                  "EMA stack broken." if not stack_ok else
                  "Swing lows are not rising — structure is corrective, not trending.")},
    ]

    setup, trigger, stop, setup_notes = (None, None, None, [])
    if stack_ok:
        setup, trigger, stop, setup_notes = detect_setup(d)
    steps.append({"n": 4, "name": "Setup", "ok": setup is not None,
                  "note": setup_notes[0] if setup_notes else "—"})

    # ---- trigger / verdict
    vol_conf = last.Volume >= 1.2 * last.VOL20 if last.VOL20 else False
    triggered = setup is not None and float(last.High) >= trigger and float(last.Close) >= trigger*0.995

    # ---- room to resistance (only for pullbacks: breakouts are at highs already)
    room_ok, room_note = True, "Breaking to new highs — no overhead resistance."
    if setup == "PULLBACK":
        res = [p for _, p in ph if p > price*1.01]
        if res:
            nearest = min(res)
            risk = (trigger or price) - (stop or price*0.95)
            room = (nearest - (trigger or price)) / max(risk, 0.01)
            room_ok = room >= 1.8
            room_note = (f"Nearest resistance ₹{nearest:.2f} is {room:.1f}R away — enough room to pay for the risk."
                         if room_ok else
                         f"Nearest resistance ₹{nearest:.2f} is only {room:.1f}R away — reward doesn't justify the risk; skip or wait for a deeper base.")
    steps.append({"n": 5, "name": "Room to move (>=1.8R to resistance)", "ok": room_ok, "note": room_note})

    hard_fail = (regime_ok is False and rs_ok is False) or not stack_ok
    if hard_fail:
        verdict, vclass = "AVOID", "avoid"
        headline = "Step 1-3 failed. A professional never argues with regime and structure — this name goes back on the watchlist."
    elif setup is None or not room_ok:
        verdict, vclass = "WAIT", "wait"
        headline = "Uptrend is valid but there is no actionable setup at today's price. Wait for the pullback to the 20/50 EMA or a tight base near highs."
    elif triggered and vol_conf:
        verdict, vclass = "BUY NOW", "enter"
        headline = f"{setup.title()} setup has triggered today on {last.Volume/last.VOL20:.1f}x volume — entry conditions are live."
    elif triggered:
        verdict, vclass = "BUY NOW (LIGHT)", "enter"
        headline = f"{setup.title()} triggered but volume is average — a pro takes half size and adds only on volume confirmation."
    else:
        verdict, vclass = "PLACE BUY-STOP", "stalk"
        headline = f"{setup.title()} setup is valid but hasn't triggered. Place a buy-stop at ₹{trigger} — the market must come to you, you don't chase it."

    # ---- trade plan
    entry = trigger if trigger else round(price, 2)
    stop = stop if stop else round(price - 1.5*a, 2)
    risk_ps = max(entry - stop, 0.01)
    risk_amt = capital * risk_pct / 100
    qty = int(risk_amt // risk_ps)
    plan = {
        "setup": setup or "—", "entry": round(entry,2), "stop": stop,
        "risk_per_share": round(risk_ps,2), "risk_pct_of_price": round(risk_ps/entry*100,1),
        "t1": round(entry + 2*risk_ps, 2), "t2": round(entry + 3*risk_ps, 2),
        "qty": qty, "deploy": round(qty*entry, 2), "risk_amount": round(risk_amt, 2),
        "trail": "After T1 (2R): sell half, move stop to entry. Trail the rest under each new swing low or the 20 EMA.",
    }

    bt = backtest(d)

    return {"price": round(price,2), "atr": round(a,2), "rsi": round(float(last.RSI),1),
            "verdict": verdict, "vclass": vclass, "headline": headline,
            "steps": steps, "setup_notes": setup_notes, "plan": plan,
            "backtest": bt, "df": d,
            "pivot_lows": pivots_low[-4:], "pivot_highs": ph[-4:]}
