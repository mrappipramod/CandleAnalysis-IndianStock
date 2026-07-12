"""
app.py — ProTrader v2: pro swing workflow + local SQLite persistence.
Dashboard = live watchlist analysis, portfolio P&L with alerts, journal stats,
recent searches. Data refreshes from Yahoo Finance on every page load.

pip install -r requirements.txt && python app.py -> http://127.0.0.1:5000
"""
import json, os, time
from concurrent.futures import ThreadPoolExecutor
from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import yfinance as yf
from analysis import analyse_pro, ema
import db
import dhan_data
from fno_list import FNO

app = Flask(__name__)
db.init()

APP_PASSWORD = os.environ.get("APP_PASSWORD", "")

@app.before_request
def _gate():
    """Optional protection for public hosting: set APP_PASSWORD in Replit Secrets."""
    if not APP_PASSWORD or request.path.startswith("/static"):
        return
    from flask import session
    app.secret_key = app.secret_key or APP_PASSWORD
    if session.get("ok"):
        return
    if request.method == "POST" and request.form.get("pw") == APP_PASSWORD:
        session["ok"] = True
        return redirect("/")
    return ('<form method="post" style="font-family:sans-serif;margin:20vh auto;width:280px">'
            '<h3>ProTrader</h3><input name="pw" type="password" placeholder="Password" '
            'style="width:100%;padding:10px;margin:8px 0"><button style="width:100%;padding:10px">'
            'Enter</button></form>')
DEFAULT_WL = "RELIANCE, TCS, HDFCBANK, INFY, ICICIBANK"
_CACHE = {}   # ticker -> (ts, df); 10-min cache so the dashboard stays fast

DATA_SOURCE = "Dhan API (live)" if dhan_data.enabled() else "Yahoo Finance (delayed) — add dhan.env for live Dhan data"
_FAIL = {}   # ticker -> ts of last failure; skip retries for 5 min

def fetch(t, period="2y"):
    """Daily candles: Dhan first (if configured), yfinance fallback. 10-min cache."""
    now = time.time()
    if t in _CACHE and now - _CACHE[t][0] < 600:
        return _CACHE[t][1]
    if t in _FAIL and now - _FAIL[t] < 300:
        raise ValueError("recently failed — retry in a few minutes")
    d = None
    if dhan_data.enabled():
        try:
            sym = "NIFTY" if t == "^NSEI" else t.replace(".NS", "")
            d = dhan_data.historical_daily(sym)
        except Exception:
            d = None            # silent fallback to Yahoo
    if d is None or len(d) < 220:
        for per in (period, "5y"):
            y = yf.download(t, period=per, interval="1d", auto_adjust=True, progress=False)
            if isinstance(y.columns, pd.MultiIndex):
                y.columns = y.columns.get_level_values(0)
            y = y[["Open","High","Low","Close","Volume"]].dropna() if len(y) else y
            if len(y) >= 220 or (len(y) and per == "5y"):
                d = y; break
            if d is None or (len(y) > (len(d) if d is not None else 0)):
                d = y
    if d is None or len(d) == 0:
        _FAIL[t] = now
        raise ValueError("no data returned (bad symbol or rate-limited)")
    _CACHE[t] = (now, d)
    return d

def nifty():
    try: return fetch("^NSEI")
    except Exception: return None

def live_prices(symbols):
    """Batch LTP overlay from Dhan (one API call); {} if not configured."""
    if not dhan_data.enabled() or not symbols:
        return {}
    try:
        return dhan_data.ltp_batch(symbols)
    except Exception:
        return {}

def resolve(s):
    s = s.strip().upper()
    return s if "." in s or s.startswith("^") else s + ".NS"

ORDER = {"enter": 0, "stalk": 1, "wait": 2, "avoid": 3}

INDEXES = [("NIFTY 50", "^NSEI"), ("BANK NIFTY", "^NSEBANK"),
           ("NIFTY IT", "^CNXIT"), ("NIFTY MIDCAP 50", "^NSEMDCP50")]

def index_stats():
    """Trend + stats for major indexes (cheap: no backtest)."""
    out = []
    for name, t in INDEXES:
        try:
            d = fetch(t)
            c = d.Close
            e20, e50, e200 = ema(c,20).iloc[-1], ema(c,50).iloc[-1], ema(c,200).iloc[-1]
            p = float(c.iloc[-1])
            above = sum([p > e20, p > e50, p > e200])
            trend, tclass = (("STRONG UPTREND","enter") if above==3 else
                             ("UPTREND","stalk") if above==2 else
                             ("SIDEWAYS / WEAK","wait") if above==1 else
                             ("DOWNTREND","avoid"))
            from analysis import rsi as _rsi
            out.append({"name": name, "price": round(p,2),
                        "chg": round((c.iloc[-1]/c.iloc[-2]-1)*100,2),
                        "trend": trend, "tclass": tclass,
                        "rsi": round(float(_rsi(c).iloc[-1]),1),
                        "r1m": round((c.iloc[-1]/c.iloc[-22]-1)*100,1) if len(c)>22 else 0,
                        "r3m": round((c.iloc[-1]/c.iloc[-64]-1)*100,1) if len(c)>64 else 0})
        except Exception:
            continue
    return out

_ACACHE = {}   # (t, capital, risk) -> (ts, result)

def analyse_symbol(sym, capital, risk, ndf):
    t = resolve(sym)
    key = (t, capital, risk)
    now = time.time()
    if key in _ACACHE and now - _ACACHE[key][0] < 600:
        return _ACACHE[key][1]
    df = fetch(t)
    if len(df) < 120:
        raise ValueError(f"only {len(df)} bars of history — recently listed or invalid symbol")
    r = analyse_pro(df, ndf, capital, risk)
    if len(df) < 220:
        r["headline"] = "Limited history (<1 trading year): 200-EMA and backtest are unreliable. " + r["headline"]
    r["chg"] = round((df.Close.iloc[-1]/df.Close.iloc[-2]-1)*100, 2)
    out = (t, df, r)
    _ACACHE[key] = (now, out)
    return out

# ------------------------------------------------------------------ dashboard
@app.route("/")
def dashboard():
    capital = float(request.args.get("capital", 100000) or 100000)
    risk = float(request.args.get("risk", 1) or 1)
    ndf = nifty()

    regime = None
    if ndf is not None and len(ndf) > 210:
        last = ndf.Close.iloc[-1]
        regime = {"ok": bool(last > ema(ndf.Close,50).iloc[-1] and last > ema(ndf.Close,200).iloc[-1]),
                  "level": round(float(last), 2)}

    # live watchlist analysis
    wl_rows, errors = [], []
    wl = db.wl_all()
    wl_ltp = live_prices([w["symbol"] for w in wl])
    def job(w):
        try:
            t, df, r = analyse_symbol(w["symbol"], capital, risk, ndf)
            live = wl_ltp.get(w["symbol"])
            return {"sym": w["symbol"], "note": w["note"],
                    "price": round(live, 2) if live else r["price"],
                    "chg": r["chg"], "verdict": r["verdict"], "vclass": r["vclass"],
                    "setup": r["plan"]["setup"], "trigger": r["plan"]["entry"],
                    "wr": r["backtest"].get("win_rate","—")}
        except Exception as e:
            return {"err": f"{w['symbol']}: {e}", "sym": w["symbol"]}
    if wl:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for res in ex.map(job, wl):
                (errors if "err" in res else wl_rows).append(res.get("err", res) if "err" in res else res)
    errors = [e if isinstance(e, str) else e for e in errors]
    wl_rows.sort(key=lambda x: ORDER.get(x["vclass"], 9))

    # live portfolio + alerts
    positions, alerts, total_pnl, total_deploy = [], [], 0.0, 0.0
    open_pos = db.pos_all("OPEN")
    pos_ltp = live_prices([p["symbol"] for p in open_pos])
    for p in open_pos:
        ltp = pos_ltp.get(p["symbol"].upper())
        if ltp is None:
            try:
                df = fetch(resolve(p["symbol"]))
                ltp = float(df.Close.iloc[-1])
            except Exception:
                ltp = p["entry"]
        pnl = (ltp - p["entry"]) * p["qty"]
        risk_ps = max(p["entry"] - p["stop"], 0.01)
        rmult = round((ltp - p["entry"]) / risk_ps, 2)
        total_pnl += pnl; total_deploy += p["entry"]*p["qty"]
        status = ""
        if ltp <= p["stop"]:
            status = "stop"; alerts.append(f"{p['symbol']}: STOP HIT (₹{ltp:.2f} ≤ ₹{p['stop']}) — exit per plan, no averaging down.")
        elif ltp >= p["target"]:
            status = "target"; alerts.append(f"{p['symbol']}: TARGET HIT (₹{ltp:.2f} ≥ ₹{p['target']}) — book at least half, trail the rest.")
        elif rmult >= 2 and p["stop"] < p["entry"]:
            alerts.append(f"{p['symbol']}: up {rmult}R — move stop to breakeven (₹{p['entry']}).")
        positions.append({**p, "ltp": round(ltp,2), "pnl": round(pnl,2),
                          "pnl_pct": round((ltp/p["entry"]-1)*100,2), "r": rmult, "flag": status})

    bad = request.args.get("bad")
    if bad:
        errors.insert(0, f"'{bad}' was not added — no valid NSE data found for it (check the symbol).")
    return render_template("dashboard.html",
        regime=regime, wl=wl_rows, errors=errors, positions=positions, alerts=alerts,
        total_pnl=round(total_pnl,2), total_deploy=round(total_deploy,2),
        journal=db.journal_stats(), recent=db.recent_searches(),
        indexes=index_stats(), live=dhan_data.enabled(),
        capital=capital, risk=risk, default_wl=DEFAULT_WL, data_source=DATA_SOURCE)

# ------------------------------------------------------------------ scan/detail
@app.route("/scan")
def scan():
    syms = [s for s in (x.strip() for x in request.args.get("symbols","").split(",")) if s][:15]
    capital = float(request.args.get("capital", 100000) or 100000)
    risk = float(request.args.get("risk", 1) or 1)
    ndf = nifty()
    inwl = {w["symbol"] for w in db.wl_all()}
    rows, errors = [], []
    def job(s):
        try:
            t, df, r = analyse_symbol(s, capital, risk, ndf)
            return {"sym": s.upper(), "t": t, "price": r["price"], "chg": r["chg"],
                    "verdict": r["verdict"], "vclass": r["vclass"],
                    "setup": r["plan"]["setup"], "rsi": r["rsi"],
                    "wr": r["backtest"].get("win_rate","—"),
                    "inwl": s.upper() in inwl}
        except Exception as e:
            return {"err": f"{s}: {e}"}
    if syms:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for res in ex.map(job, syms):
                (errors if "err" in res else rows).append(res.get("err", res) if "err" in res else res)
    rows.sort(key=lambda x: ORDER.get(x["vclass"], 9))
    return render_template("scan.html", rows=rows, errors=errors,
                           symbols=request.args.get("symbols",""), capital=capital, risk=risk)

@app.route("/detail")
def detail():
    sym = request.args.get("symbol","RELIANCE").upper()
    capital = float(request.args.get("capital", 100000) or 100000)
    risk = float(request.args.get("risk", 1) or 1)
    try:
        t, df, r = analyse_symbol(sym, capital, risk, nifty())
        db.log_search(sym)
    except Exception as e:
        return f"<pre>Could not load {sym}: {e}</pre>", 500
    d = r.pop("df").tail(220).reset_index()
    chart = {
        "date": d.iloc[:,0].dt.strftime("%Y-%m-%d").tolist(),
        "open": d.Open.round(2).tolist(), "high": d.High.round(2).tolist(),
        "low": d.Low.round(2).tolist(), "close": d.Close.round(2).tolist(),
        "volume": d.Volume.astype(int).tolist(),
        "ema20": d.EMA20.round(2).tolist(), "ema50": d.EMA50.round(2).tolist(),
        "ema200": d.EMA200.round(2).tolist(), "rsi": d.RSI.round(1).tolist(),
        "pl": [[str(pd.Timestamp(x).date()), y] for x, y in r["pivot_lows"]],
        "ph": [[str(pd.Timestamp(x).date()), y] for x, y in r["pivot_highs"]],
    }
    inwl = sym in {w["symbol"] for w in db.wl_all()}
    return render_template("detail.html", t=t, sym=sym, r=r, chart=json.dumps(chart),
                           inwl=inwl, capital=capital, risk=risk,
                           back=request.referrer or "/")

# ------------------------------------------------------------------ watchlist / portfolio actions
@app.route("/wl/add")
def wl_add():
    sym = request.args.get("symbol","").strip().upper()
    if not sym:
        return redirect(request.referrer or "/")
    try:
        df = fetch(resolve(sym))
        if len(df) < 120:
            raise ValueError("too little history")
        db.wl_add(sym, request.args.get("note",""))
    except Exception:
        return redirect(f"/?bad={sym}")
    return redirect(request.referrer or "/")

@app.route("/wl/remove")
def wl_remove():
    db.wl_remove(request.args.get("symbol",""))
    return redirect(request.referrer or "/")

@app.route("/pos/open", methods=["POST"])
def pos_open():
    f = request.form
    db.pos_open(f["symbol"], f["qty"], f["entry"], f["stop"], f["target"], f.get("setup",""))
    return redirect("/")

@app.route("/pos/close", methods=["POST"])
def pos_close():
    db.pos_close(request.form["id"], request.form["exit_price"])
    return redirect("/")

@app.route("/pos/stop", methods=["POST"])
def pos_stop():
    db.pos_update_stop(request.form["id"], request.form["stop"])
    return redirect("/")

@app.route("/api/ltp")
def api_ltp():
    """Live LTP JSON for watchlist + open positions (polled by the dashboard)."""
    from flask import jsonify
    wl = [w["symbol"] for w in db.wl_all()]
    pos = db.pos_all("OPEN")
    prices = live_prices(list({*wl, *[p["symbol"] for p in pos]}))
    plist = []
    for p in pos:
        ltp = prices.get(p["symbol"].upper())
        if ltp is None: continue
        risk_ps = max(p["entry"] - p["stop"], 0.01)
        plist.append({"id": p["id"], "ltp": round(ltp,2),
                      "pnl": round((ltp-p["entry"])*p["qty"],2),
                      "pnl_pct": round((ltp/p["entry"]-1)*100,2),
                      "r": round((ltp-p["entry"])/risk_ps,2),
                      "stop_hit": ltp <= p["stop"], "target_hit": ltp >= p["target"]})
    return jsonify({"prices": prices, "positions": plist, "ts": time.strftime("%H:%M:%S")})


@app.route("/fno")
def fno():
    """Scan the whole F&O universe; show actionable names first."""
    capital = float(request.args.get("capital", 100000) or 100000)
    risk = float(request.args.get("risk", 1) or 1)
    ndf = nifty()
    inwl = {w["symbol"] for w in db.wl_all()}
    rows, errors = [], []
    def job(s):
        try:
            t, df, r = analyse_symbol(s, capital, risk, ndf)
            return {"sym": s, "t": t, "price": r["price"], "chg": r["chg"],
                    "verdict": r["verdict"], "vclass": r["vclass"],
                    "setup": r["plan"]["setup"], "rsi": r["rsi"],
                    "wr": r["backtest"].get("win_rate","—"), "inwl": s in inwl}
        except Exception as e:
            return {"err": f"{s}: {e}"}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(job, FNO):
            (errors if "err" in res else rows).append(res.get("err", res) if "err" in res else res)
    rows.sort(key=lambda x: ORDER.get(x["vclass"], 9))
    n_act = sum(1 for r in rows if r["vclass"] in ("enter","stalk"))
    return render_template("scan.html", rows=rows, errors=errors[:5],
                           symbols=",".join(FNO[:5])+"…", capital=capital, risk=risk,
                           fno_note=f"F&O universe: {len(rows)} scanned · {n_act} actionable (BUY / BUY-STOP) · {len(errors)} skipped")

@app.route("/journal")
def journal():
    return render_template("journal.html", closed=db.pos_all("CLOSED"), stats=db.journal_stats())

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)),
            debug=os.environ.get("REPL_ID") is None)   # debug off on Replit
