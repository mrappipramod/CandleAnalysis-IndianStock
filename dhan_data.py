"""
dhan_data.py — DhanHQ v2 Data API client for ProTrader.

Setup (either way works):
  1. Environment variables:  DHAN_CLIENT_ID  and  DHAN_ACCESS_TOKEN
  2. Or create a file  dhan.env  next to this file:
        DHAN_CLIENT_ID=1000000001
        DHAN_ACCESS_TOKEN=eyJhbGciOi...

Endpoints used (DhanHQ v2):
  POST /v2/charts/historical   — daily OHLCV (up to inception)
  POST /v2/marketfeed/ltp      — live LTP for up to 1000 instruments in one call
Instrument mapping via Dhan's scrip master CSV (cached locally for 24h).
Nifty 50 index = securityId 13 on segment IDX_I.
"""
import os, csv, io, time, json
from pathlib import Path
from datetime import date, timedelta

import requests
import pandas as pd

BASE = "https://api.dhan.co/v2"
HERE = Path(__file__).parent
SCRIP_CACHE = HERE / "dhan_scrips.csv"
SCRIP_URL = "https://images.dhan.co/api-scrip-master/api-scrip-master.csv"
NIFTY = {"securityId": "13", "segment": "IDX_I", "instrument": "INDEX"}
INDEX_IDS = {"NIFTY": "13", "BANKNIFTY": "25"}   # Dhan IDX_I security IDs


def _load_env():
    f = HERE / "dhan.env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())

_load_env()
CLIENT_ID = os.environ.get("DHAN_CLIENT_ID", "")
TOKEN = os.environ.get("DHAN_ACCESS_TOKEN", "")


def enabled() -> bool:
    return bool(CLIENT_ID and TOKEN)


def _headers():
    return {"access-token": TOKEN, "client-id": CLIENT_ID,
            "Content-Type": "application/json", "Accept": "application/json"}


# ------------------------------------------------------------- scrip master
_SYMBOL_MAP = None

def _scrip_master() -> dict:
    """symbol (e.g. RELIANCE) -> securityId for NSE equity."""
    global _SYMBOL_MAP
    if _SYMBOL_MAP is not None:
        return _SYMBOL_MAP
    fresh = SCRIP_CACHE.exists() and time.time() - SCRIP_CACHE.stat().st_mtime < 86400
    if not fresh:
        r = requests.get(SCRIP_URL, timeout=60)
        r.raise_for_status()
        SCRIP_CACHE.write_bytes(r.content)
    m = {}
    with open(SCRIP_CACHE, newline="", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        cols = {c.upper().strip(): c for c in reader.fieldnames}
        # column names in the master vary in case; find them defensively
        def col(*names):
            for n in names:
                if n in cols: return cols[n]
            return None
        c_exch = col("SEM_EXM_EXCH_ID", "EXCH_ID")
        c_seg  = col("SEM_SEGMENT", "SEGMENT")
        c_inst = col("SEM_INSTRUMENT_NAME", "INSTRUMENT_NAME", "SEM_EXCH_INSTRUMENT_TYPE")
        c_sym  = col("SEM_TRADING_SYMBOL", "TRADING_SYMBOL", "SM_SYMBOL_NAME")
        c_id   = col("SEM_SMST_SECURITY_ID", "SECURITY_ID")
        for row in reader:
            try:
                if c_exch and row[c_exch].strip().upper() != "NSE":
                    continue
                seg = (row[c_seg].strip().upper() if c_seg else "")
                inst = (row[c_inst].strip().upper() if c_inst else "")
                if seg not in ("E", "EQ", "EQUITY") and inst not in ("EQUITY", "ES"):
                    continue
                sym = row[c_sym].strip().upper()
                if sym and sym not in m:
                    m[sym] = row[c_id].strip()
            except Exception:
                continue
    _SYMBOL_MAP = m
    return m


def security_id(symbol: str) -> str | None:
    return _scrip_master().get(symbol.upper().replace(".NS", ""))


# ------------------------------------------------------------- historical
def historical_daily(symbol: str, days: int = 750) -> pd.DataFrame:
    """Daily OHLCV DataFrame indexed by date. symbol='NIFTY' for the index."""
    su = symbol.upper()
    if su in ("^NSEI", "NIFTY50", "NIFTY 50"): su = "NIFTY"
    if su == "^NSEBANK": su = "BANKNIFTY"
    if su in INDEX_IDS:
        sec, seg, inst = INDEX_IDS[su], "IDX_I", "INDEX"
    else:
        sec = security_id(symbol)
        if not sec:
            raise ValueError(f"{symbol}: not found in Dhan scrip master (NSE equity)")
        seg, inst = "NSE_EQ", "EQUITY"
    body = {"securityId": sec, "exchangeSegment": seg, "instrument": inst,
            "oi": False,
            "fromDate": (date.today() - timedelta(days=days)).isoformat(),
            "toDate": date.today().isoformat()}
    r = requests.post(f"{BASE}/charts/historical", headers=_headers(),
                      data=json.dumps(body), timeout=30)
    r.raise_for_status()
    j = r.json()
    if not j.get("close"):
        raise ValueError(f"{symbol}: empty history from Dhan")
    df = pd.DataFrame({
        "Open": j["open"], "High": j["high"], "Low": j["low"],
        "Close": j["close"], "Volume": j.get("volume", [0]*len(j["close"])),
    }, index=pd.to_datetime(pd.Series(j["timestamp"]), unit="s").dt.tz_localize("UTC")
        .dt.tz_convert("Asia/Kolkata").dt.normalize().dt.tz_localize(None))
    df.index.name = "Date"
    return df.dropna()


# ------------------------------------------------------------- live quotes
def ltp_batch(symbols: list[str]) -> dict:
    """{SYMBOL: last traded price} for NSE equities, one API call."""
    ids, back = [], {}
    for s in symbols:
        sid = security_id(s)
        if sid:
            ids.append(int(sid)); back[int(sid)] = s.upper()
    if not ids:
        return {}
    r = requests.post(f"{BASE}/marketfeed/ltp", headers=_headers(),
                      data=json.dumps({"NSE_EQ": ids}), timeout=15)
    r.raise_for_status()
    out = {}
    data = r.json().get("data", {}).get("NSE_EQ", {})
    for sid, v in data.items():
        sym = back.get(int(sid))
        if sym and isinstance(v, dict) and "last_price" in v:
            out[sym] = float(v["last_price"])
    return out
