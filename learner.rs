// learner.rs — Adaptive Learning Engine
// ========================================
// 1. Records every trade as a TradeMemory (features + outcome)
// 2. Classifies every LOSS into a mistake type and applies a countermeasure
// 3. Blocks bad hours, limits loss streaks, filters bad market conditions
// 4. Runs a RandomForest-style ensemble (gradient boosted decision stumps)
//    entirely in Rust — no Python, no external ML deps
//    Target: 73% win probability gate

use crate::signals::Features;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

// ─────────────────────────────────────────────────────────────
//  CONSTANTS
// ─────────────────────────────────────────────────────────────
const MAX_MEMORIES:     usize = 2000;
const RETRAIN_EVERY:    usize = 5;

// ─────────────────────────────────────────────────────────────
//  TRADE MEMORY
// ─────────────────────────────────────────────────────────────
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradeMemory {
    pub features:     Features,
    pub result:       String,   // "WIN" | "LOSS"
    pub pnl_pct:      f64,
    pub exit_reason:  String,
    pub hold_candles: usize,
    pub timestamp:    String,
}

// ─────────────────────────────────────────────────────────────
//  MISTAKE TYPES
// ─────────────────────────────────────────────────────────────
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Mistake {
    HighVolSL,             // SL hit during volatility expansion
    OverboughtEntry,       // RSI already stretched at entry
    FalseCrossSL,          // EMA cross too thin, reversed fast
    HeldTooLong,           // Gave back gains through trailing stop
    LossStreakEntry,       // Entered on 3+ consecutive losses
    NegativeMomentum,      // Bought into negative momentum
    HighVolExpansion,      // Volatility expanding rapidly at entry
}

impl Mistake {
    pub fn description(&self) -> &str {
        match self {
            Mistake::HighVolSL         => "SL hit during volatility expansion",
            Mistake::OverboughtEntry   => "Entered when RSI already near overbought",
            Mistake::FalseCrossSL      => "EMA cross too thin — reversed into SL",
            Mistake::HeldTooLong       => "Gave back gains — trailing stop too loose",
            Mistake::LossStreakEntry   => "Entered during 3+ consecutive losses",
            Mistake::NegativeMomentum  => "Bought into negative short-term momentum",
            Mistake::HighVolExpansion  => "Entered during rapidly expanding volatility",
        }
    }

    pub fn fix(&self) -> &str {
        match self {
            Mistake::HighVolSL         => "Widen stop loss to survive spikes",
            Mistake::OverboughtEntry   => "Lower RSI overbought gate",
            Mistake::FalseCrossSL      => "Require stronger EMA gap before entry",
            Mistake::HeldTooLong       => "Tighten trailing stop",
            Mistake::LossStreakEntry   => "Pause trading sooner after losses",
            Mistake::NegativeMomentum  => "Require positive momentum before BUY",
            Mistake::HighVolExpansion  => "Skip trades when volatility accelerating",
        }
    }
}

// ─────────────────────────────────────────────────────────────
//  CONFIG ADJUSTMENTS (learner mutates these)
// ─────────────────────────────────────────────────────────────
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Adjustments {
    pub stop_loss_pct:    Option<f64>,
    pub rsi_overbought:   Option<f64>,
    pub min_ema_gap_pct:  Option<f64>,
    pub trailing_pct:     Option<f64>,
    pub max_loss_streak:  Option<u32>,
    pub min_momentum_3:   Option<f64>,
    pub max_vol_trend:    Option<f64>,
}

impl Adjustments {
    pub fn apply_to_config(&self, cfg: &mut crate::config::Config) {
        if let Some(v) = self.stop_loss_pct    { cfg.stop_loss_pct    = v; }
        if let Some(v) = self.rsi_overbought   { cfg.rsi_overbought   = v; }
        if let Some(v) = self.min_ema_gap_pct  { cfg.min_ema_gap_pct  = v; }
        if let Some(v) = self.trailing_pct     { cfg.trailing_pct     = v; }
        if let Some(v) = self.max_loss_streak  { cfg.max_loss_streak  = v; }
    }
}

// ─────────────────────────────────────────────────────────────
//  ML: GRADIENT BOOSTED DECISION STUMPS
//  Pure Rust implementation — no external ML crate needed.
//  Each stump splits on one feature at one threshold.
//  Ensemble vote → win probability.
// ─────────────────────────────────────────────────────────────
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Stump {
    feature_idx: usize,
    threshold:   f64,
    left_pred:   f64,  // prediction when feature <= threshold
    right_pred:  f64,  // prediction when feature > threshold
    weight:      f64,  // stump weight in ensemble
}

impl Stump {
    fn predict(&self, features: &[f64]) -> f64 {
        let val = features.get(self.feature_idx).copied().unwrap_or(0.0);
        if val <= self.threshold { self.left_pred } else { self.right_pred }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MLModel {
    stumps:  Vec<Stump>,
    trained: bool,
    accuracy: f64,
}

impl MLModel {
    /// Train on memories. Labels: 1.0 = WIN, 0.0 = LOSS.
    pub fn train(&mut self, memories: &[TradeMemory]) {
        if memories.len() < 20 { return; }

        let x: Vec<Vec<f64>> = memories.iter().map(|m| m.features.to_vec()).collect();
        let y: Vec<f64>      = memories.iter().map(|m| if m.result == "WIN" { 1.0 } else { 0.0 }).collect();

        // Gradient boosting: train 50 stumps sequentially
        let n_stumps      = 50;
        let learning_rate = 0.1_f64;
        let n_features    = 10;

        // Start with mean prediction
        let mean_y: f64 = y.iter().sum::<f64>() / y.len() as f64;
        let mut residuals: Vec<f64> = y.iter().map(|&yi| yi - mean_y).collect();
        let mut stumps: Vec<Stump> = Vec::with_capacity(n_stumps);

        for _ in 0..n_stumps {
            let mut best_stump = None;
            let mut best_loss  = f64::MAX;

            // Try each feature
            for feat_idx in 0..n_features {
                // Collect feature values
                let mut vals: Vec<f64> = x.iter().map(|row| row.get(feat_idx).copied().unwrap_or(0.0)).collect();
                vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
                vals.dedup_by(|a, b| (*a - *b).abs() < 1e-10);

                // Try thresholds at midpoints between unique values
                let thresholds: Vec<f64> = vals.windows(2)
                    .map(|w| (w[0] + w[1]) / 2.0)
                    .take(20)  // limit for speed
                    .collect();

                for &thresh in &thresholds {
                    let left_res:  Vec<f64> = x.iter().zip(residuals.iter())
                        .filter(|(row, _)| row.get(feat_idx).copied().unwrap_or(0.0) <= thresh)
                        .map(|(_, &r)| r).collect();
                    let right_res: Vec<f64> = x.iter().zip(residuals.iter())
                        .filter(|(row, _)| row.get(feat_idx).copied().unwrap_or(0.0) > thresh)
                        .map(|(_, &r)| r).collect();

                    if left_res.is_empty() || right_res.is_empty() { continue; }

                    let left_pred  = left_res.iter().sum::<f64>() / left_res.len() as f64;
                    let right_pred = right_res.iter().sum::<f64>() / right_res.len() as f64;

                    // MSE loss
                    let loss: f64 = x.iter().zip(residuals.iter()).map(|(row, &res)| {
                        let pred = if row.get(feat_idx).copied().unwrap_or(0.0) <= thresh {
                            left_pred
                        } else {
                            right_pred
                        };
                        (res - pred).powi(2)
                    }).sum::<f64>();

                    if loss < best_loss {
                        best_loss = loss;
                        best_stump = Some(Stump {
                            feature_idx: feat_idx,
                            threshold:   thresh,
                            left_pred:   left_pred * learning_rate,
                            right_pred:  right_pred * learning_rate,
                            weight:      1.0,
                        });
                    }
                }
            }

            if let Some(stump) = best_stump {
                // Update residuals
                for (i, row) in x.iter().enumerate() {
                    residuals[i] -= stump.predict(row);
                }
                stumps.push(stump);
            }
        }

        self.stumps = stumps;
        self.trained = true;

        // Compute training accuracy
        let correct = x.iter().zip(y.iter()).filter(|(row, &label)| {
            let prob = self.predict_proba(row);
            (prob >= 0.5) == (label >= 0.5)
        }).count();
        self.accuracy = correct as f64 / x.len() as f64;

        tracing::info!(
            "ML model trained on {} samples | training accuracy: {:.1}%",
            memories.len(),
            self.accuracy * 100.0
        );
    }

    /// Returns win probability (0.0–1.0)
    pub fn predict_proba(&self, features: &[f64]) -> f64 {
        if self.stumps.is_empty() { return 0.5; }
        let mean_y = 0.5_f64; // approximate prior
        let raw: f64 = mean_y + self.stumps.iter().map(|s| s.predict(features)).sum::<f64>();
        // Sigmoid to get probability
        1.0 / (1.0 + (-raw * 2.0).exp())
    }
}

// ─────────────────────────────────────────────────────────────
//  ADAPTIVE LEARNER
// ─────────────────────────────────────────────────────────────
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptiveLearner {
    pub memories:          Vec<TradeMemory>,
    pub adjustments:       Adjustments,
    pub mistake_counts:    HashMap<String, u32>,
    pub mistake_log:       Vec<MistakeEntry>,
    pub skip_hours:        Vec<u32>,
    pub hour_loss_counts:  HashMap<u32, u32>,
    pub max_loss_streak:   u32,
    pub min_momentum_3:    f64,
    pub max_vol_trend:     f64,
    pub model:             MLModel,
    pub trades_since_retrain: usize,
    #[serde(skip)]
    pub pending_features:  Option<Features>,
    pub state_file:        String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MistakeEntry {
    pub mistake:     String,
    pub description: String,
    pub fix:         String,
    pub count:       u32,
    pub timestamp:   String,
}

impl AdaptiveLearner {
    pub fn new(state_file: &str) -> Self {
        Self {
            memories:             Vec::new(),
            adjustments:          Adjustments::default(),
            mistake_counts:       HashMap::new(),
            mistake_log:          Vec::new(),
            skip_hours:           Vec::new(),
            hour_loss_counts:     HashMap::new(),
            max_loss_streak:      4,
            min_momentum_3:       -99.0,
            max_vol_trend:        99.0,
            model:                MLModel::default(),
            trades_since_retrain: 0,
            pending_features:     None,
            state_file:           state_file.to_string(),
        }
    }

    pub fn load(state_file: &str) -> Self {
        if Path::new(state_file).exists() {
            match std::fs::read_to_string(state_file) {
                Ok(data) => match serde_json::from_str::<AdaptiveLearner>(&data) {
                    Ok(mut learner) => {
                        learner.state_file = state_file.to_string();
                        tracing::info!(
                            "Learner loaded: {} memories | trained={} | accuracy={:.1}%",
                            learner.memories.len(),
                            learner.model.trained,
                            learner.model.accuracy * 100.0
                        );
                        // Retrain on load from saved memories
                        if learner.memories.len() >= 20 {
                            learner.model.train(&learner.memories);
                        }
                        return learner;
                    }
                    Err(e) => tracing::warn!("Learner parse error: {} — fresh start", e),
                },
                Err(e) => tracing::warn!("Learner file error: {} — fresh start", e),
            }
        }
        Self::new(state_file)
    }

    pub fn save(&self) {
        match serde_json::to_string_pretty(self) {
            Ok(data) => {
                if let Err(e) = std::fs::write(&self.state_file, data) {
                    tracing::error!("Learner save error: {}", e);
                }
            }
            Err(e) => tracing::error!("Learner serialize error: {}", e),
        }
    }

    // ── ENTRY RECORDING ────────────────────────────────────────
    pub fn record_entry(&mut self, features: Features) {
        self.pending_features = Some(features);
    }

    // ── OUTCOME RECORDING ──────────────────────────────────────
    pub fn record_outcome(
        &mut self,
        result:       &str,
        pnl_pct:      f64,
        exit_reason:  &str,
        hold_candles: usize,
        win_streak:   u32,
        loss_streak:  u32,
    ) {
        let features = match self.pending_features.take() {
            Some(f) => f,
            None    => return,
        };

        let memory = TradeMemory {
            features:    features.clone(),
            result:      result.to_string(),
            pnl_pct,
            exit_reason: exit_reason.to_string(),
            hold_candles,
            timestamp:   chrono::Utc::now().to_rfc3339(),
        };
        self.memories.push(memory.clone());
        if self.memories.len() > MAX_MEMORIES {
            self.memories.remove(0);
        }

        self.trades_since_retrain += 1;

        if result == "LOSS" {
            self.analyze_mistake(&memory);
        }

        // Retrain ML periodically
        if self.trades_since_retrain >= RETRAIN_EVERY && self.memories.len() >= 20 {
            self.model.train(&self.memories);
            self.trades_since_retrain = 0;
        }

        self.save();
    }

    // ── TRADE GATE ─────────────────────────────────────────────
    /// Returns (allowed, reason). Called before every potential entry.
    pub fn should_trade(
        &self,
        features:    &Features,
        loss_streak: u32,
        cfg_gate:    f64,
        min_samples: usize,
    ) -> (bool, String) {
        // Hour block
        let hour = features.hour_of_day as u32;
        if self.skip_hours.contains(&hour) {
            return (false, format!("Hour {}:00 UTC blocked — repeated losses", hour));
        }

        // Loss streak
        if loss_streak >= self.max_loss_streak {
            return (false, format!("Loss streak {} >= limit {} — cooling off", loss_streak, self.max_loss_streak));
        }

        // Extreme volatility hard cap
        if features.volatility > 6.0 {
            return (false, format!("Extreme volatility {:.2}% — skipping", features.volatility));
        }

        // Momentum filter
        if features.momentum_3 < self.min_momentum_3 {
            return (false, format!(
                "Momentum {:.2}% < required {:.2}%",
                features.momentum_3, self.min_momentum_3
            ));
        }

        // Volatility expansion filter
        if features.vol_trend > self.max_vol_trend {
            return (false, format!(
                "Vol trend {:.2}x > max {:.2}x",
                features.vol_trend, self.max_vol_trend
            ));
        }

        // ML gate (only when enough samples and model is trained)
        if self.model.trained && self.memories.len() >= min_samples {
            let vec      = features.to_vec();
            let win_prob = self.model.predict_proba(&vec);
            if win_prob < cfg_gate {
                return (false, format!(
                    "ML win prob {:.2} < gate {:.2} — skip",
                    win_prob, cfg_gate
                ));
            }
            return (true, format!("ML approved — win prob {:.2}", win_prob));
        }

        (true, format!(
            "Pre-ML ({}/{}) — base rules only",
            self.memories.len(), min_samples
        ))
    }

    // ── MISTAKE ANALYSIS ────────────────────────────────────────
    fn analyze_mistake(&mut self, m: &TradeMemory) {
        let mut found: Vec<Mistake> = Vec::new();
        let f = &m.features;

        if m.exit_reason == "SL" && f.vol_trend > 1.5 {
            found.push(Mistake::HighVolSL);
        }
        if f.rsi > 63.0 && m.exit_reason != "TP" {
            found.push(Mistake::OverboughtEntry);
        }
        if f.ema_gap_pct < 0.05 && m.exit_reason == "SL" {
            found.push(Mistake::FalseCrossSL);
        }
        if m.exit_reason == "TRAILING" && m.pnl_pct < 0.0 {
            found.push(Mistake::HeldTooLong);
        }
        if f.loss_streak >= 3.0 {
            found.push(Mistake::LossStreakEntry);
        }
        if f.momentum_3 < -0.5 {
            found.push(Mistake::NegativeMomentum);
        }
        if f.vol_trend > 2.0 {
            found.push(Mistake::HighVolExpansion);
        }

        // Track bad hours
        let hour = f.hour_of_day as u32;
        *self.hour_loss_counts.entry(hour).or_insert(0) += 1;
        if self.hour_loss_counts[&hour] >= 3 && !self.skip_hours.contains(&hour) {
            self.skip_hours.push(hour);
            tracing::info!("Learner: blocking hour {}:00 UTC (3+ losses)", hour);
        }

        // Apply countermeasures
        for mistake in &found {
            let key   = format!("{:?}", mistake);
            let count = self.mistake_counts.entry(key.clone()).or_insert(0);
            *count   += 1;
            let c     = *count;
            let scale = c.min(3) as f64;

            tracing::info!(
                "Learner: [{:?}] x{} | {} | fix: {}",
                mistake, c, mistake.description(), mistake.fix()
            );

            match mistake {
                Mistake::HighVolSL => {
                    let v = self.adjustments.stop_loss_pct.get_or_insert(0.008);
                    *v = (*v + 0.002 * scale).clamp(0.005, 0.04);
                }
                Mistake::OverboughtEntry => {
                    let v = self.adjustments.rsi_overbought.get_or_insert(70.0);
                    *v = (*v - 2.0 * scale).clamp(55.0, 78.0);
                }
                Mistake::FalseCrossSL => {
                    let v = self.adjustments.min_ema_gap_pct.get_or_insert(0.0);
                    *v = (*v + 0.03 * scale).clamp(0.0, 0.5);
                }
                Mistake::HeldTooLong => {
                    let v = self.adjustments.trailing_pct.get_or_insert(0.006);
                    *v = (*v - 0.001 * scale).clamp(0.002, 0.02);
                }
                Mistake::LossStreakEntry => {
                    self.max_loss_streak = self.max_loss_streak.saturating_sub(1).max(2);
                }
                Mistake::NegativeMomentum => {
                    self.min_momentum_3 = (self.min_momentum_3 + 0.3 * scale).clamp(-2.0, 2.0);
                }
                Mistake::HighVolExpansion => {
                    self.max_vol_trend = (self.max_vol_trend - 0.15 * scale).clamp(1.2, 3.5);
                }
            }

            self.mistake_log.push(MistakeEntry {
                mistake:     key,
                description: mistake.description().to_string(),
                fix:         mistake.fix().to_string(),
                count:       c,
                timestamp:   chrono::Utc::now().to_rfc3339(),
            });

            if self.mistake_log.len() > 200 {
                self.mistake_log.remove(0);
            }
        }
    }

    // ── REPORT ─────────────────────────────────────────────────
    pub fn report(&self) -> String {
        let total  = self.memories.len();
        let wins   = self.memories.iter().filter(|m| m.result == "WIN").count();
        let losses = total - wins;
        let wr     = if total > 0 { wins as f64 / total as f64 * 100.0 } else { 0.0 };

        let mut lines = vec![
            String::new(),
            "╔══════════════════════════════════════════╗".into(),
            "║    GoldBot Adaptive Learner Report       ║".into(),
            "╚══════════════════════════════════════════╝".into(),
            format!("  Memories         : {}/{}", total, MAX_MEMORIES),
            format!("  Win / Loss       : {} / {}", wins, losses),
            format!("  Historical WR    : {:.1}%", wr),
            format!("  ML model trained : {}", self.model.trained),
            format!("  ML accuracy      : {:.1}%", self.model.accuracy * 100.0),
            format!("  Blocked hours UTC: {:?}", self.skip_hours),
            format!("  Max loss streak  : {}", self.max_loss_streak),
            format!("  Min momentum_3   : {:.2}", self.min_momentum_3),
            format!("  Max vol trend    : {:.2}", self.max_vol_trend),
            String::new(),
            "  Live adjustments:".into(),
        ];

        if let Some(v) = self.adjustments.stop_loss_pct   { lines.push(format!("    stop_loss_pct    base=0.008  now={:.4}", v)); }
        if let Some(v) = self.adjustments.rsi_overbought  { lines.push(format!("    rsi_overbought   base=70.0   now={:.1}", v)); }
        if let Some(v) = self.adjustments.min_ema_gap_pct { lines.push(format!("    min_ema_gap_pct  base=0.0    now={:.4}", v)); }
        if let Some(v) = self.adjustments.trailing_pct    { lines.push(format!("    trailing_pct     base=0.006  now={:.4}", v)); }

        lines.push(String::new());
        lines.push("  Mistakes learned:".into());
        for (k, &c) in &self.mistake_counts {
            lines.push(format!("    {:<28} x{}", k, c));
        }

        lines.push(String::new());
        lines.join("\n")
    }
}
