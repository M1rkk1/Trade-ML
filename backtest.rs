// backtest.rs — Backtest on MT5 historical data with full learning loop

use crate::config::Config;
use crate::exchange::MT5Client;
use crate::learner::AdaptiveLearner;
use crate::risk::{self, ClosedTrade, Position, ExitReason};
use crate::signals::{self, Signal};
use chrono::Utc;
use tracing::info;

pub async fn run(cfg: &Config, candles: usize) {
    info!("Backtest | {} {} candles={}", cfg.symbol, cfg.timeframe, candles);

    let client  = MT5Client::new(cfg);
    let mut learner = AdaptiveLearner::load(&cfg.learner_state_file);
    let mut live_cfg = cfg.clone();

    let prices = client.get_candles(&cfg.symbol, &cfg.timeframe, candles).await;
    if prices.is_empty() {
        eprintln!("No candle data returned. Is the MT5 bridge running?");
        return;
    }

    let mut trades:      Vec<ClosedTrade> = Vec::new();
    let mut position:    Option<Position> = None;
    let mut win_streak:  u32 = 0;
    let mut loss_streak: u32 = 0;
    let mut candle_idx:  usize = 0;
    let mut last_trade:  usize = 0;
    let min_idx = cfg.ema_slow + cfg.rsi_period + 5;
    let balance  = 10_000.0_f64;  // simulated balance for backtest

    for i in min_idx..prices.len() {
        candle_idx += 1;
        learner.adjustments.apply_to_config(&mut live_cfg);

        let window    = &prices[..i];
        let cur_price = prices[i];

        // Exit check
        if let Some(ref mut pos) = position {
            if let Some(reason) = risk::check_exits(pos, cur_price, &live_cfg) {
                let pos_clone = pos.clone();
                let (pnl, pnl_pct) = risk::calc_pnl(&pos_clone, cur_price);
                let result = if pnl > 0.0 { "WIN" } else { "LOSS" };
                let hold_c = candle_idx.saturating_sub(pos_clone.entry_candle);

                if result == "WIN" { win_streak += 1; loss_streak = 0; }
                else               { loss_streak += 1; win_streak = 0; }

                learner.record_outcome(result, pnl_pct, &reason.to_string(), hold_c, win_streak, loss_streak);
                trades.push(ClosedTrade {
                    symbol: cfg.symbol.clone(),
                    entry_price: pos_clone.entry_price, exit_price: cur_price,
                    lot_size: pos_clone.lot_size,
                    pnl: (pnl * 100.0).round() / 100.0,
                    pnl_pct: (pnl_pct * 1000.0).round() / 1000.0,
                    result: result.to_string(),
                    entry_time: String::new(),
                    exit_time: Utc::now().to_rfc3339(),
                    exit_reason: reason.to_string(),
                });
                position = None;
                last_trade = i;
                continue;
            }
        }

        let ctx      = signals::compute_signal(window, &live_cfg);
        let features = signals::extract_features(window, &ctx, win_streak, loss_streak);

        if ctx.signal == Signal::Buy && position.is_none() {
            let cooldown_ok = (i - last_trade) >= (live_cfg.trade_cooldown_secs / 3600).max(1) as usize;
            let (learner_ok, _reason) = if cooldown_ok {
                learner.should_trade(&features, loss_streak, live_cfg.ml_confidence_gate, live_cfg.ml_min_samples)
            } else {
                (false, String::new())
            };

            if cooldown_ok && learner_ok {
                let lot = risk::calc_lot_size(balance, cur_price, &live_cfg);
                let sl  = cur_price * (1.0 - live_cfg.stop_loss_pct);
                let tp  = cur_price * (1.0 + live_cfg.take_profit_pct);
                learner.record_entry(features);
                position = Some(Position {
                    symbol: cfg.symbol.clone(), ticket: 0,
                    entry_price: cur_price, lot_size: lot,
                    stop_loss: sl, take_profit: tp, peak_price: cur_price,
                    entry_candle: candle_idx,
                    entry_time: String::new(),
                    direction: "BUY".into(),
                });
            }

        } else if ctx.signal == Signal::Sell && position.is_some() {
            let pos_clone = position.take().unwrap();
            let (pnl, pnl_pct) = risk::calc_pnl(&pos_clone, cur_price);
            let result = if pnl > 0.0 { "WIN" } else { "LOSS" };
            let hold_c = candle_idx.saturating_sub(pos_clone.entry_candle);

            if result == "WIN" { win_streak += 1; loss_streak = 0; }
            else               { loss_streak += 1; win_streak = 0; }

            learner.record_outcome(result, pnl_pct, "SIGNAL", hold_c, win_streak, loss_streak);
            trades.push(ClosedTrade {
                symbol: cfg.symbol.clone(),
                entry_price: pos_clone.entry_price, exit_price: cur_price,
                lot_size: pos_clone.lot_size,
                pnl: (pnl * 100.0).round() / 100.0,
                pnl_pct: (pnl_pct * 1000.0).round() / 1000.0,
                result: result.to_string(),
                entry_time: String::new(),
                exit_time: Utc::now().to_rfc3339(),
                exit_reason: "SIGNAL".into(),
            });
            last_trade = i;
        }
    }

    // Print results
    let wins   = trades.iter().filter(|t| t.result == "WIN").count();
    let losses = trades.len() - wins;
    let total  = wins + losses;
    let wr     = if total > 0 { wins as f64 / total as f64 * 100.0 } else { 0.0 };
    let pnl: f64 = trades.iter().map(|t| t.pnl).sum();
    let avg_w  = if wins > 0   { trades.iter().filter(|t| t.result == "WIN" ).map(|t| t.pnl).sum::<f64>() / wins as f64   } else { 0.0 };
    let avg_l  = if losses > 0 { trades.iter().filter(|t| t.result == "LOSS").map(|t| t.pnl).sum::<f64>() / losses as f64 } else { 0.0 };

    println!("\n{}", "═".repeat(52));
    println!("  BACKTEST RESULTS — {}", cfg.symbol);
    println!("{}", "═".repeat(52));
    println!("  Candles       : {}", candles);
    println!("  Total Trades  : {}", total);
    println!("  Wins / Losses : {} / {}", wins, losses);
    println!("  Win Rate      : {:.1}%", wr);
    println!("  Avg Win       : {:.2}", avg_w);
    println!("  Avg Loss      : {:.2}", avg_l);
    if avg_l != 0.0 { println!("  R/R Ratio     : {:.2}:1", (avg_w / avg_l).abs()); }
    println!("  Net PnL       : {:+.2}", pnl);

    let mut by_reason: std::collections::HashMap<&str, Vec<f64>> = std::collections::HashMap::new();
    for t in &trades {
        by_reason.entry(t.exit_reason.as_str()).or_default().push(t.pnl);
    }
    println!("\n  Exits:");
    let mut reasons: Vec<_> = by_reason.iter().collect();
    reasons.sort_by_key(|(k, _)| *k);
    for (r, pnls) in reasons {
        println!("    {:<12} count={:3}  avg={:.2}", r, pnls.len(), pnls.iter().sum::<f64>() / pnls.len() as f64);
    }

    println!("{}", learner.report());
}
