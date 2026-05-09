// risk.rs — Position sizing and exit logic

use crate::config::Config;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Position {
    pub symbol:       String,
    pub ticket:       u64,
    pub entry_price:  f64,
    pub lot_size:     f64,
    pub stop_loss:    f64,
    pub take_profit:  f64,
    pub peak_price:   f64,
    pub entry_candle: usize,
    pub entry_time:   String,
    pub direction:    String,   // "BUY" | "SELL"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClosedTrade {
    pub symbol:      String,
    pub entry_price: f64,
    pub exit_price:  f64,
    pub lot_size:    f64,
    pub pnl:         f64,
    pub pnl_pct:     f64,
    pub result:      String,   // "WIN" | "LOSS"
    pub entry_time:  String,
    pub exit_time:   String,
    pub exit_reason: String,   // "SL" | "TP" | "TRAILING" | "SIGNAL"
}

#[derive(Debug, PartialEq)]
pub enum ExitReason { StopLoss, TakeProfit, Trailing, Signal }

impl std::fmt::Display for ExitReason {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            ExitReason::StopLoss  => write!(f, "SL"),
            ExitReason::TakeProfit => write!(f, "TP"),
            ExitReason::Trailing  => write!(f, "TRAILING"),
            ExitReason::Signal    => write!(f, "SIGNAL"),
        }
    }
}

/// Calculate lot size based on risk % of balance.
/// Gold-specific: uses pip value approximation for XAUUSD.
/// With 1:3000 leverage, even small lots control large notional.
/// Minimum lot is 0.01 — hard floor enforced before sending to MT5.
pub fn calc_lot_size(balance: f64, price: f64, cfg: &Config) -> f64 {
    let risk_amount  = balance * cfg.risk_per_trade;
    let sl_distance  = price * cfg.stop_loss_pct;

    // XAUUSD: 1 lot = 100 oz, pip value ≈ $1 per 0.01 move per lot
    let raw_lot = risk_amount / (sl_distance * 100.0);

    // Round to 2 decimal places (MT5 standard)
    let lot = (raw_lot * 100.0).round() / 100.0;

    // Hard clamp: 0.01 minimum (MT5 rejects anything below this),
    // 50.0 maximum (safety cap)
    lot.clamp(cfg.min_lot_size, cfg.max_lot_size)
}

/// Check price-based exit conditions. Updates peak_price for trailing.
pub fn check_exits(position: &mut Position, current_price: f64, cfg: &Config) -> Option<ExitReason> {
    // Update peak
    if current_price > position.peak_price {
        position.peak_price = current_price;
    }

    // Stop loss
    if position.direction == "BUY" && current_price <= position.stop_loss {
        return Some(ExitReason::StopLoss);
    }
    if position.direction == "SELL" && current_price >= position.stop_loss {
        return Some(ExitReason::StopLoss);
    }

    // Take profit
    if position.direction == "BUY" && current_price >= position.take_profit {
        return Some(ExitReason::TakeProfit);
    }
    if position.direction == "SELL" && current_price <= position.take_profit {
        return Some(ExitReason::TakeProfit);
    }

    // Trailing stop (BUY only for now — peak tracking)
    if cfg.trailing_stop && position.peak_price > position.entry_price {
        let trail = position.peak_price * (1.0 - cfg.trailing_pct);
        if position.direction == "BUY" && current_price <= trail {
            return Some(ExitReason::Trailing);
        }
    }

    None
}

/// Calculate PnL for a closed trade
pub fn calc_pnl(position: &Position, exit_price: f64) -> (f64, f64) {
    let direction_mult = if position.direction == "BUY" { 1.0 } else { -1.0 };
    let price_diff = (exit_price - position.entry_price) * direction_mult;
    let pnl_pct    = price_diff / position.entry_price * 100.0;
    // Approximate dollar PnL for XAUUSD (1 lot = 100 oz)
    let pnl        = price_diff * position.lot_size * 100.0;
    (pnl, pnl_pct)
}
