# GammaTrade GoldBot — XAUUSD Rust Trading System

## Project Structure
```
goldbot/              ← Rust bot (runs on PC or Railway)
├── src/
│   ├── main.rs       ← Entry point
│   ├── config.rs     ← All settings
│   ├── indicators.rs ← EMA, RSI, volatility
│   ├── signals.rs    ← Signal engine + feature extraction
│   ├── risk.rs       ← Position sizing, SL/TP, exits
│   ├── learner.rs    ← Adaptive ML (gradient boosted stumps)
│   ├── exchange.rs   ← HTTP client → bridge
│   ├── engine.rs     ← Main trading loop
│   └── backtest.rs   ← Backtesting
├── Cargo.toml
└── railway.toml

bridge/               ← Python relay (runs on Windows MT5 machine)
├── bridge.py         ← Flask HTTP server talking to MT5
└── requirements.txt
```

---

## Setup: Two machines or one?

### Option A: Everything on one Windows PC (simplest)
Run the bridge AND the Rust bot on the same machine where MT5 is installed.

### Option B: Bot on Railway, bridge on Windows PC
Bridge runs on the client's Windows PC. Rust bot runs on Railway in the cloud.
The bot connects to the bridge via the PC's IP address.

---

## Step 1 — Set up the bridge (Windows PC with MT5)

```bash
# In the bridge/ folder
pip install -r requirements.txt
python bridge.py
```

MT5 must be open and logged in before running the bridge.
The bridge starts on port 5000.

---

## Step 2 — Set up the Rust bot

### Install Rust
https://rustup.rs — download and run the installer

### Build
```bash
cd goldbot
cargo build --release
```

### Configure
Edit `src/config.rs` OR set environment variables:

| Variable | Default | Description |
|---|---|---|
| BRIDGE_URL | http://localhost:5000 | URL of the MT5 bridge |
| SYMBOL | XAUUSD | Trading pair |
| TIMEFRAME | H1 | Candle interval |
| DRY_RUN | true | true = no real orders |
| ML_GATE | 0.73 | Win probability required (73%) |
| INITIAL_BALANCE | 0 | Set automatically on start |

---

## Step 3 — Run

```bash
# Dry run (default — safe, no real orders)
cargo run --release

# Backtest on MT5 historical data (builds learner memories)
cargo run --release -- --backtest
cargo run --release -- --backtest 2000

# Print learner report
cargo run --release -- --report

# Live trading (real orders)
cargo run --release -- --live
```

---

## Deploy to Railway

1. Push the `goldbot/` folder to GitHub
2. Connect repo to Railway.app
3. Set environment variables in Railway dashboard:
   - `BRIDGE_URL=http://<client-windows-pc-ip>:5000`
   - `DRY_RUN=false`
   - `ML_GATE=0.73`
4. Railway auto-builds and runs via `railway.toml`

**Important:** The client's Windows PC must have port 5000 open in their firewall,
or use a tunneling tool like ngrok:
```bash
ngrok http 5000
# Then set BRIDGE_URL to the ngrok URL in Railway
```

---

## How the ML works

The bot uses **gradient boosted decision stumps** — written entirely in Rust,
no external ML library. Here's what happens:

1. Every trade entry captures 10 market features (RSI, EMA gap, volatility,
   momentum, hour of day, streak state, vol trend)
2. When the trade closes, the outcome (WIN/LOSS) is attached
3. Every 5 trades the model retrains on all stored memories
4. Before every new entry, the model must score ≥73% win probability
5. If it scores below 73%, the entry is skipped

Every LOSS is also immediately classified into a mistake type:

| Mistake | What the bot does |
|---|---|
| SL hit in high volatility | Widens stop loss |
| Entered when RSI stretched | Lowers RSI gate |
| EMA cross was too weak | Requires stronger EMA gap |
| Gave back gains | Tightens trailing stop |
| Entered on 3+ loss streak | Pauses sooner |
| Negative momentum at entry | Requires positive momentum |
| Volatility expanding fast | Skips expanding vol regimes |

Repeat mistakes compound the fix (up to 3x). Bad UTC hours (3+ losses)
get permanently blocked. All adjustments survive restarts via learner_state.json.

---

## Files created at runtime
- `goldbot.log` — full trade + decision log
- `state.json` — open position (survives restarts)
- `learner_state.json` — all memories + ML model + adjustments
