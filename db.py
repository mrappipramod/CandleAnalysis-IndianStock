"""db.py — local SQLite persistence for ProTrader (protrader.db in project folder)."""
import sqlite3, time
from pathlib import Path

DB = Path(__file__).parent / "protrader.db"

def conn():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c

def init():
    with conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS searches(
            id INTEGER PRIMARY KEY, symbol TEXT, ts REAL);
        CREATE TABLE IF NOT EXISTS watchlist(
            symbol TEXT PRIMARY KEY, added_ts REAL, note TEXT DEFAULT '');
        CREATE TABLE IF NOT EXISTS positions(
            id INTEGER PRIMARY KEY, symbol TEXT, qty INTEGER, entry REAL,
            stop REAL, target REAL, opened_ts REAL,
            status TEXT DEFAULT 'OPEN',          -- OPEN / CLOSED
            exit_price REAL, closed_ts REAL, setup TEXT DEFAULT '');
        """)

def log_search(symbol):
    with conn() as c:
        c.execute("INSERT INTO searches(symbol, ts) VALUES(?,?)", (symbol, time.time()))
        c.execute("""DELETE FROM searches WHERE id NOT IN
                     (SELECT id FROM searches ORDER BY ts DESC LIMIT 25)""")

def recent_searches(n=10):
    with conn() as c:
        rows = c.execute("""SELECT symbol, MAX(ts) t FROM searches
                            GROUP BY symbol ORDER BY t DESC LIMIT ?""", (n,)).fetchall()
    return [r["symbol"] for r in rows]

def wl_all():
    with conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT * FROM watchlist ORDER BY added_ts DESC").fetchall()]

def wl_add(symbol, note=""):
    with conn() as c:
        c.execute("INSERT OR REPLACE INTO watchlist(symbol, added_ts, note) VALUES(?,?,?)",
                  (symbol.upper(), time.time(), note))

def wl_remove(symbol):
    with conn() as c:
        c.execute("DELETE FROM watchlist WHERE symbol=?", (symbol.upper(),))

def pos_open(symbol, qty, entry, stop, target, setup=""):
    with conn() as c:
        c.execute("""INSERT INTO positions(symbol,qty,entry,stop,target,opened_ts,setup)
                     VALUES(?,?,?,?,?,?,?)""",
                  (symbol.upper(), int(qty), float(entry), float(stop),
                   float(target), time.time(), setup))

def pos_close(pid, exit_price):
    with conn() as c:
        c.execute("""UPDATE positions SET status='CLOSED', exit_price=?, closed_ts=?
                     WHERE id=?""", (float(exit_price), time.time(), pid))

def pos_update_stop(pid, stop):
    with conn() as c:
        c.execute("UPDATE positions SET stop=? WHERE id=?", (float(stop), pid))

def pos_all(status=None):
    q = "SELECT * FROM positions"
    args = ()
    if status:
        q += " WHERE status=?"; args = (status,)
    q += " ORDER BY opened_ts DESC"
    with conn() as c:
        return [dict(r) for r in c.execute(q, args).fetchall()]

def journal_stats():
    closed = pos_all("CLOSED")
    if not closed:
        return None
    rs, wins = [], 0
    for p in closed:
        risk = max(p["entry"] - p["stop"], 0.01)
        r = (p["exit_price"] - p["entry"]) / risk
        rs.append(r)
        wins += r > 0
    n = len(rs)
    return {"n": n, "win_rate": round(100*wins/n, 1),
            "avg_r": round(sum(rs)/n, 2),
            "best_r": round(max(rs), 2), "worst_r": round(min(rs), 2),
            "total_r": round(sum(rs), 2)}
