// signals.rs — Signal computation + feature extraction

use crate::config::Config;
use crate::indicators::{ema_series, rsi, volatility, momentum, vol_trend};
use chrono::Utc;

#[derive(Debug, Clone, PartialEq)]
pub enum Signal { Buy, Sell, Hold }

#[derive(Debug, Clone)]
pub struct SignalContext {
    pub signal:    Signal,
    pub rsi:       f64,
    pub ema_fast:  f64,
    pub ema_slow:  f64,
    pub cross:     Option<String>,
    pub gap_pct:   f64,
}

/// Compute signal from CLOSED candle prices only.
/// Enforces learner-trained min_ema_gap_pct to filter weak crossovers.
pub fn compute_signal(prices: &[f64], cfg: &Config) -> SignalContext {
    let mut ctx = SignalContext {
        signal: Signal::Hold, rsi: 50.0,
        ema_fast: 0.0, ema_slow: 0.0,
        cross: None, gap_pct: 0.0,
    };

    let min_len = cfg.ema_slow + cfg.rsi_period + 2;
    if prices.len() < min_len { return ctx; }

    let ef = ema_series(prices, cfg.ema_fast);
    let es = ema_series(prices, cfg.ema_slow);
    let cur_rsi = match rsi(prices, cfg.rsi_period) {
        Some(v) => v,
        None    => return ctx,
    };

    if ef.len() < 2 || es.len() < 2 { return ctx; }

    // Align series (slow is shorter)
    let offset  = ef.len().saturating_sub(es.len());
    let ef_prev = ef[ef.len() - 2 + offset];
    let ef_curr = *ef.last().unwrap();
    let es_prev = es[es.len() - 2];
    let es_curr = *es.last().unwrap();

    ctx.rsi      = (cur_rsi * 100.0).round() / 100.0;
    ctx.ema_fast = ef_curr;
    ctx.ema_slow = es_curr;
    ctx.gap_pct  = if es_curr != 0.0 { (ef_curr - es_curr).abs() / es_curr * 100.0 } else { 0.0 };

    let bullish = ef_prev <= es_prev && ef_curr > es_curr;
    let bearish = ef_prev >= es_prev && ef_curr < es_curr;
    let gap_ok  = ctx.gap_pct >= cfg.min_ema_gap_pct;

    if bullish {
        ctx.cross = Some("BULLISH".into());
        if cur_rsi < cfg.rsi_overbought && gap_ok {
            ctx.signal = Signal::Buy;
        }
    } else if bearish {
        ctx.cross = Some("BEARISH".into());
        if cur_rsi > cfg.rsi_oversold && gap_ok {
            ctx.signal = Signal::Sell;
        }
    }

    ctx
}

// ─────────────────────────────────────────────────────────────
//  FEATURE EXTRACTION
//  10 features captured at entry time — stored with outcome.
//  Must match FEATURE_NAMES in learner.rs exactly.
// ─────────────────────────────────────────────────────────────
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Features {
    pub rsi:               f64,
    pub ema_gap_pct:       f64,
    pub volatility:        f64,
    pub price_vs_ema_slow: f64,
    pub momentum_3:        f64,
    pub momentum_10:       f64,
    pub hour_of_day:       f64,
    pub win_streak:        f64,
    pub loss_streak:       f64,
    pub vol_trend:         f64,
}

impl Features {
    pub fn to_vec(&self) -> Vec<f64> {
        vec![
            self.rsi, self.ema_gap_pct, self.volatility,
            self.price_vs_ema_slow, self.momentum_3, self.momentum_10,
            self.hour_of_day, self.win_streak, self.loss_streak, self.vol_trend,
        ]
    }
}

pub fn extract_features(
    prices:     &[f64],
    ctx:        &SignalContext,
    win_streak:  u32,
    loss_streak: u32,
) -> Features {
    let price = *prices.last().unwrap_or(&0.0);
    let pve   = if ctx.ema_slow != 0.0 { (price - ctx.ema_slow) / ctx.ema_slow * 100.0 } else { 0.0 };
    let hour  = Utc::now().hour() as f64;

    Features {
        rsi:               ctx.rsi,
        ema_gap_pct:       ctx.gap_pct,
        volatility:        volatility(prices, 20),
        price_vs_ema_slow: pve,
        momentum_3:        momentum(prices, 3),
        momentum_10:       momentum(prices, 10),
        hour_of_day:       hour,
        win_streak:        win_streak as f64,
        loss_streak:       loss_streak as f64,
        vol_trend:         vol_trend(prices, 20),
    }
}

// Needed for hour extraction
use chrono::Timelike;
