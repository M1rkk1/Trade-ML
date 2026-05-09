"""
GammaTrade MT5 Bridge
=====================
Runs on the Windows machine where MetaTrader 5 is installed.
The Rust bot connects to this over HTTP.

Install:
    pip install flask MetaTrader5

Run:
    python bridge.py

The Rust bot then connects to http://localhost:5000
(or whatever BRIDGE_URL is set to)
"""

import json
import sys
import time
import logging
from flask import Flask, jsonify, request

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("bridge.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("MT5Bridge")

try:
    import MetaTrader5 as mt5
except ImportError:
    log.error("MetaTrader5 not installed. Run: pip install MetaTrader5")
    sys.exit(1)

app = Flask(__name__)

# ─────────────────────────────────────────────────────────────
#  MT5 TIMEFRAME MAP
# ─────────────────────────────────────────────────────────────
TF_MAP = {
    "M1":  mt5.TIMEFRAME_M1,
    "M5":  mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1":  mt5.TIMEFRAME_H1,
    "H4":  mt5.TIMEFRAME_H4,
    "D1":  mt5.TIMEFRAME_D1,
}

# ─────────────────────────────────────────────────────────────
#  INIT MT5
# ─────────────────────────────────────────────────────────────
def init_mt5():
    if not mt5.initialize():
        log.error(f"MT5 initialize() failed: {mt5.last_error()}")
        sys.exit(1)
    info = mt5.account_info()
    if info:
        log.info(f"MT5 connected | account={info.login} broker={info.company} balance=${info.balance:.2f}")
    else:
        log.warning("MT5 connected but account_info() returned None.")

init_mt5()


# ─────────────────────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────────────────────
@app.route("/price/<symbol>")
def get_price(symbol):
    tick = mt5.symbol_info_tick(symbol)
    if not tick:
        return jsonify({"error": f"No tick for {symbol}"}), 404
    mid = (tick.bid + tick.ask) / 2
    return jsonify({"bid": tick.bid, "ask": tick.ask, "mid": round(mid, 5)})


@app.route("/candles/<symbol>/<timeframe>/<int:count>")
def get_candles(symbol, timeframe, count):
    tf = TF_MAP.get(timeframe.upper())
    if tf is None:
        return jsonify({"error": f"Unknown timeframe {timeframe}"}), 400

    # Ensure symbol is visible
    mt5.symbol_select(symbol, True)

    # Fetch count+1 candles, drop the live one
    rates = mt5.copy_rates_from_pos(symbol, tf, 0, count + 1)
    if rates is None or len(rates) == 0:
        return jsonify({"error": f"No data for {symbol}", "closes": []}), 404

    closes = [float(r[4]) for r in rates[:-1]]  # index 4 = close, drop last
    return jsonify({"symbol": symbol, "timeframe": timeframe, "closes": closes})


@app.route("/account")
def get_account():
    info = mt5.account_info()
    if not info:
        return jsonify({"error": "No account info"}), 500
    return jsonify({
        "balance": info.balance,
        "equity":  info.equity,
        "margin":  info.margin,
        "login":   info.login,
        "server":  info.server,
    })


@app.route("/order", methods=["POST"])
def place_order():
    data    = request.json
    symbol  = data["symbol"]
    action  = data["action"].upper()   # BUY | SELL | CLOSE
    lot     = float(data["lot"])
    sl      = float(data["sl"])
    tp      = float(data["tp"])
    ticket  = data.get("ticket")
    magic   = int(data.get("magic", 20240001))
    dry_run = bool(data.get("dry_run", True))

    log.info(f"Order: {action} {symbol} lot={lot} sl={sl} tp={tp} dry={dry_run}")

    if dry_run:
        fake_ticket = int(time.time())
        log.info(f"[DRY] {action} {symbol} → ticket={fake_ticket}")
        return jsonify({"success": True, "ticket": fake_ticket, "message": "dry run"})

    tick = mt5.symbol_info_tick(symbol)
    if not tick:
        return jsonify({"success": False, "ticket": 0, "message": f"No tick for {symbol}"}), 400

    sym_info = mt5.symbol_info(symbol)

    if action == "CLOSE" and ticket:
        # Close by ticket
        positions = mt5.positions_get(ticket=int(ticket))
        if not positions:
            return jsonify({"success": False, "ticket": 0, "message": "Position not found"}), 404
        pos       = positions[0]
        close_type  = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
        close_price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
        req = {
            "action":       mt5.TRADE_ACTION_DEAL,
            "symbol":       symbol,
            "volume":       pos.volume,
            "type":         close_type,
            "position":     pos.ticket,
            "price":        close_price,
            "deviation":    20,
            "magic":        magic,
            "comment":      "GammaTrade close",
            "type_time":    mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
    else:
        order_type  = mt5.ORDER_TYPE_BUY if action == "BUY" else mt5.ORDER_TYPE_SELL
        order_price = tick.ask if action == "BUY" else tick.bid

        # Round lot to broker's step
        if sym_info:
            step  = sym_info.volume_step
            lot   = round(round(lot / step) * step, 8)
            lot   = max(sym_info.volume_min, min(sym_info.volume_max, lot))

        req = {
            "action":       mt5.TRADE_ACTION_DEAL,
            "symbol":       symbol,
            "volume":       lot,
            "type":         order_type,
            "price":        order_price,
            "sl":           sl,
            "tp":           tp,
            "deviation":    20,
            "magic":        magic,
            "comment":      "GammaTrade",
            "type_time":    mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

    result = mt5.order_send(req)
    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
        log.info(f"[LIVE] {action} {symbol} → ticket={result.order}")
        return jsonify({"success": True, "ticket": result.order, "message": "ok"})
    else:
        err = mt5.last_error()
        msg = f"retcode={result.retcode if result else 'None'} err={err}"
        log.error(f"Order failed: {msg}")
        return jsonify({"success": False, "ticket": 0, "message": msg}), 500


@app.route("/health")
def health():
    info = mt5.account_info()
    return jsonify({
        "status":    "ok",
        "connected": info is not None,
        "balance":   info.balance if info else 0,
    })


# ─────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    log.info(f"MT5 Bridge starting on {args.host}:{args.port}")
    log.info("Rust bot should set BRIDGE_URL=http://<this-machine-ip>:5000")
    app.run(host=args.host, port=args.port, debug=False)
