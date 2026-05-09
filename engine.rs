// engine.rs — Core Trading Engine
// Orchestrates: price fetch → signal → learner gate → entry/exit → learning

use crate::config::Config;
use crate::exchange::MT5Client;
use crate::learner::AdaptiveLearner;
use crate::risk::{self, ClosedTrade, Position, ExitReason};
use crate::signals::{self, Signal};
use chrono::Utc;
use tracing::{info, warn, error};

pub struct TradingEngine {
    cfg:         Config,
    client:      MT5Client,
    learner:     AdaptiveLearner,
    position:    Option<Position>,
    trades:      Vec<ClosedTrade>,
    win_streak:  u32,
    loss_streak: u32,
    candle_idx:  usize,
    last_trade:  Option<std::time::Instant>,
    initial_bal: f64,
}

impl TradingEngine {
    pub fn new(cfg: Config) -> Self {
        let client  = MT5Client::new(&cfg);
        let learner = AdaptiveLearner::load(&cfg.learner_state_file);
        let position = Self::restore_position(&cfg);

        info!(
            "Engine init | symbol={} tf={} dry_run={} ml_gate={:.0}%",
            cfg.symbol, cfg.timeframe, cfg.dry_run, cfg.ml_confidence_gate * 100.0
        );

        Self {
            cfg, client, learner,
            position,
            trades:      Vec::new(),
            win_streak:  0,
            loss_streak: 0,
            candle_idx:  0,
            last_trade:  None,
            initial_bal: 0.0,
        }
    }

    fn restore_position(cfg: &Config) -> Option<Position> {
        std::fs::read_to_string(&cfg.state_file)
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| {
                let pos = v.get("position")?;
                serde_json::from_value::<Position>(pos.clone()).ok()
            })
            .map(|p| {
                info!("Restored position: {} entry={}", p.symbol, p.entry_price);
                p
            })
    }

    pub async fn run(&mut self) {
        info!("Bot started | {}", self.cfg.symbol);

        // Record initial balance
        if let Some(acc) = self.client.get_account().await {
            self.initial_bal = acc.balance;
            info!("Account balance: ${:.2}", acc.balance);
        }

        // Apply any saved learner adjustments to config
        self.learner.adjustments.apply_to_config(&mut self.cfg);

        let poll = tokio::time::Duration::from_secs(self.cfg.poll_interval_secs);

        loop {
            if let Err(e) = self.tick().await {
                error!("Tick error: {}", e);
                tokio::time::sleep(tokio::time::Duration::from_secs(30)).await;
                continue;
            }
            tokio::time::sleep(poll).await;
        }
    }

    async fn tick(&mut self) -> Result<(), String> {
        self.candle_idx += 1;

        // Apply learner adjustments each tick
        self.learner.adjustments.apply_to_config(&mut self.cfg);

        // Fetch closed candles (live candle excluded by bridge)
        let prices = self.client.get_candles(
            &self.cfg.symbol, &self.cfg.timeframe, self.cfg.lookback_candles
        ).await;

        if prices.len() < self.cfg.ema_slow + self.cfg.rsi_period + 5 {
            warn!("Not enough candles ({}) — waiting", prices.len());
            return Ok(());
        }

        // Current price (mid of bid/ask)
        let current_price = match self.client.get_price(&self.cfg.symbol).await {
            Some(p) => p.mid,
            None    => *prices.last().unwrap(),
        };

        // Drawdown check
        if let Some(acc) = self.client.get_account().await {
            if self.initial_bal > 0.0 {
                let dd = (self.initial_bal - acc.equity) / self.initial_bal;
                if dd >= self.cfg.max_drawdown_pct {
                    warn!("Drawdown {:.1}% >= limit — all trading paused", dd * 100.0);
                    return Ok(());
                }
            }
        }

        // Exit check on open position (always runs, no signal needed)
        if let Some(ref mut pos) = self.position {
            if let Some(reason) = risk::check_exits(pos, current_price, &self.cfg) {
                let pos_clone = pos.clone();
                self.close_position(&pos_clone, current_price, reason).await;
                self.position = None;
                self.save_state();
                return Ok(());
            }
        }

        // Compute signal on closed candles
        let ctx      = signals::compute_signal(&prices, &self.cfg);
        let features = signals::extract_features(&prices, &ctx, self.win_streak, self.loss_streak);

        info!(
            "tick #{} | ${:.3} | signal={:?} RSI={:.1} cross={:?} gap={:.4}% pos={}",
            self.candle_idx, current_price, ctx.signal, ctx.rsi,
            ctx.cross, ctx.gap_pct,
            if self.position.is_some() { "OPEN" } else { "NONE" }
        );

        match ctx.signal {
            Signal::Buy if self.position.is_none() => {
                self.try_enter(current_price, "BUY", features, &prices).await;
            }
            Signal::Sell if self.position.is_some() => {
                let pos = self.position.take().unwrap();
                self.close_position(&pos, current_price, ExitReason::Signal).await;
                self.save_state();
            }
            _ => {}
        }

        Ok(())
    }

    async fn try_enter(&mut self, price: f64, direction: &str, features: crate::signals::Features, _prices: &[f64]) {
        // Cooldown check
        if let Some(last) = self.last_trade {
            let elapsed = last.elapsed().as_secs();
            if elapsed < self.cfg.trade_cooldown_secs {
                info!("Cooldown: {}s remaining", self.cfg.trade_cooldown_secs - elapsed);
                return;
            }
        }

        // Learner gate — the 73% ML check happens here
        let (allowed, reason) = self.learner.should_trade(
            &features,
            self.loss_streak,
            self.cfg.ml_confidence_gate,
            self.cfg.ml_min_samples,
        );

        if !allowed {
            info!("Learner blocked entry: {}", reason);
            return;
        }
        info!("Learner approved entry: {}", reason);

        // Get balance for lot sizing
        let balance = match self.client.get_account().await {
            Some(acc) => acc.balance,
            None      => { warn!("Can't get balance — skip"); return; }
        };

        let lot = risk::calc_lot_size(balance, price, &self.cfg);
        let (sl, tp) = match direction {
            "BUY"  => (
                price * (1.0 - self.cfg.stop_loss_pct),
                price * (1.0 + self.cfg.take_profit_pct),
            ),
            _      => (
                price * (1.0 + self.cfg.stop_loss_pct),
                price * (1.0 - self.cfg.take_profit_pct),
            ),
        };

        let result = self.client.place_order(
            &self.cfg.symbol, direction, lot, sl, tp, None, 20240001
        ).await;

        if let Some(order) = result {
            if order.success {
                self.learner.record_entry(features);
                self.position = Some(Position {
                    symbol:       self.cfg.symbol.clone(),
                    ticket:       order.ticket,
                    entry_price:  price,
                    lot_size:     lot,
                    stop_loss:    sl,
                    take_profit:  tp,
                    peak_price:   price,
                    entry_candle: self.candle_idx,
                    entry_time:   Utc::now().to_rfc3339(),
                    direction:    direction.to_string(),
                });
                self.last_trade = Some(std::time::Instant::now());
                info!(
                    "ENTERED {} | ${:.3} | lot={} SL={:.3} TP={:.3}",
                    direction, price, lot, sl, tp
                );
                self.save_state();
            }
        }
    }

    async fn close_position(&mut self, pos: &Position, price: f64, reason: ExitReason) {
        let close_dir = if pos.direction == "BUY" { "SELL" } else { "BUY" };
        self.client.place_order(
            &pos.symbol, close_dir, pos.lot_size, 0.0, 0.0,
            Some(pos.ticket), 20240001
        ).await;

        let (pnl, pnl_pct) = risk::calc_pnl(pos, price);
        let result = if pnl > 0.0 { "WIN" } else { "LOSS" };
        let hold_c = self.candle_idx.saturating_sub(pos.entry_candle);

        if result == "WIN" { self.win_streak += 1; self.loss_streak = 0; }
        else               { self.loss_streak += 1; self.win_streak = 0; }

        let reason_str = reason.to_string();
        self.learner.record_outcome(
            result, pnl_pct, &reason_str, hold_c, self.win_streak, self.loss_streak
        );

        self.trades.push(ClosedTrade {
            symbol:      pos.symbol.clone(),
            entry_price: pos.entry_price,
            exit_price:  price,
            lot_size:    pos.lot_size,
            pnl:         (pnl * 100.0).round() / 100.0,
            pnl_pct:     (pnl_pct * 1000.0).round() / 1000.0,
            result:      result.to_string(),
            entry_time:  pos.entry_time.clone(),
            exit_time:   Utc::now().to_rfc3339(),
            exit_reason: reason_str,
        });

        info!(
            "EXITED [{}] | ${:.3} | pnl={:+.2} ({:+.3}%) | {} | W{}/L{}",
            reason, price, pnl, pnl_pct, result, self.win_streak, self.loss_streak
        );
        self.print_stats();
    }

    fn save_state(&self) {
        let pos_json = self.position.as_ref()
            .and_then(|p| serde_json::to_value(p).ok())
            .unwrap_or(serde_json::Value::Null);

        let wins   = self.trades.iter().filter(|t| t.result == "WIN").count();
        let losses = self.trades.len() - wins;
        let pnl: f64 = self.trades.iter().map(|t| t.pnl).sum();

        let state = serde_json::json!({
            "position":    pos_json,
            "trade_count": self.trades.len(),
            "wins":        wins,
            "losses":      losses,
            "total_pnl":   (pnl * 100.0).round() / 100.0,
            "saved_at":    Utc::now().to_rfc3339(),
        });

        if let Ok(data) = serde_json::to_string_pretty(&state) {
            let _ = std::fs::write(&self.cfg.state_file, data);
        }
    }

    fn print_stats(&self) {
        let wins   = self.trades.iter().filter(|t| t.result == "WIN").count();
        let losses = self.trades.len() - wins;
        let total  = wins + losses;
        let wr     = if total > 0 { wins as f64 / total as f64 * 100.0 } else { 0.0 };
        let pnl: f64 = self.trades.iter().map(|t| t.pnl).sum();
        info!(
            "STATS | trades={} W={} L={} wr={:.1}% pnl={:+.2}",
            total, wins, losses, wr, pnl
        );
    }
}
