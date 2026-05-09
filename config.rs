// config.rs — All tunable parameters
// Learner adjusts these at runtime. Base values are never overwritten.

use serde::{Deserialize, Serialize};
use std::env;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    // ── Bridge (Python MT5 relay) ─────────────────────────────
    pub bridge_url:          String,   // e.g. "http://localhost:5000"

    // ── Symbol ───────────────────────────────────────────────
    pub symbol:              String,   // "XAUUSD"
    pub timeframe:           String,   // "H1"
    pub lookback_candles:    usize,

    // ── Strategy ─────────────────────────────────────────────
    pub ema_fast:            usize,
    pub ema_slow:            usize,
    pub rsi_period:          usize,
    pub rsi_overbought:      f64,
    pub rsi_oversold:        f64,
    pub min_ema_gap_pct:     f64,      // learner raises this after false crosses

    // ── Risk (Gold-tuned) ─────────────────────────────────────
    pub risk_per_trade:      f64,      // fraction of balance (0.01 = 1%)
    pub stop_loss_pct:       f64,      // 0.008 = 0.8% (tight for gold)
    pub take_profit_pct:     f64,      // 0.024 = 2.4%  → 3:1 R/R
    pub trailing_stop:       bool,
    pub trailing_pct:        f64,
    pub leverage:            f64,      // 3000.0
    pub max_drawdown_pct:    f64,      // pause if account drops this much

    // ── Execution ─────────────────────────────────────────────
    pub dry_run:             bool,
    pub poll_interval_secs:  u64,
    pub trade_cooldown_secs: u64,
    pub max_loss_streak:     u32,
    pub min_lot_size:        f64,   // 0.01 — MT5 hard minimum, orders below this are rejected
    pub max_lot_size:        f64,   // safety cap

    // ── ML Gate ──────────────────────────────────────────────
    pub ml_confidence_gate:  f64,      // 0.73 = 73% win probability required
    pub ml_min_samples:      usize,    // trades needed before ML activates

    // ── Persistence ───────────────────────────────────────────
    pub state_file:          String,
    pub learner_state_file:  String,
    pub initial_balance:     f64,
}

impl Config {
    pub fn load() -> Self {
        // Values can be overridden via environment variables (for Railway)
        Self {
            bridge_url:          env_str("BRIDGE_URL",      "http://localhost:5000"),
            symbol:              env_str("SYMBOL",          "XAUUSD"),
            timeframe:           env_str("TIMEFRAME",       "H1"),
            lookback_candles:    env_usize("LOOKBACK",      150),

            // Strategy — tuned for Gold volatility
            ema_fast:            9,
            ema_slow:            21,
            rsi_period:          14,
            rsi_overbought:      70.0,
            rsi_oversold:        30.0,
            min_ema_gap_pct:     0.0,

            // Risk — Gold moves fast, keep SL tight, TP wide for 3:1
            risk_per_trade:      0.01,       // 1% risk per trade
            stop_loss_pct:       0.008,      // 0.8% SL  (Gold ~$20 on $2500)
            take_profit_pct:     0.024,      // 2.4% TP  → 3:1 R/R
            trailing_stop:       true,
            trailing_pct:        0.006,      // 0.6% trail
            leverage:            3000.0,
            max_drawdown_pct:    0.08,       // pause at 8% drawdown

            // Execution
            dry_run:             env_bool("DRY_RUN", true),
            poll_interval_secs:  env_u64("POLL_SECS", 60),
            trade_cooldown_secs: 300,
            max_loss_streak:     4,
            min_lot_size:        0.01,   // MT5 minimum — never go below this
            max_lot_size:        50.0,

            // ML — target 73% win probability gate
            ml_confidence_gate:  env_f64("ML_GATE", 0.73),
            ml_min_samples:      25,

            // Persistence
            state_file:          "state.json".into(),
            learner_state_file:  "learner_state.json".into(),
            initial_balance:     env_f64("INITIAL_BALANCE", 0.0),
        }
    }
}

fn env_str(key: &str, default: &str) -> String {
    env::var(key).unwrap_or_else(|_| default.to_string())
}
fn env_usize(key: &str, default: usize) -> usize {
    env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn env_u64(key: &str, default: u64) -> u64 {
    env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn env_f64(key: &str, default: f64) -> f64 {
    env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn env_bool(key: &str, default: bool) -> bool {
    env::var(key).ok()
        .map(|v| matches!(v.to_lowercase().as_str(), "true" | "1" | "yes"))
        .unwrap_or(default)
}
