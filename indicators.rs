// indicators.rs — Pure math, no dependencies

/// Full EMA series. Returns values aligned to prices[period-1..].
pub fn ema_series(prices: &[f64], period: usize) -> Vec<f64> {
    if prices.len() < period { return vec![]; }
    let k = 2.0 / (period as f64 + 1.0);
    let mut out = vec![prices[..period].iter().sum::<f64>() / period as f64];
    for &p in &prices[period..] {
        let prev = *out.last().unwrap();
        out.push(p * k + prev * (1.0 - k));
    }
    out
}

/// Latest RSI value only.
pub fn rsi(prices: &[f64], period: usize) -> Option<f64> {
    if prices.len() < period + 2 { return None; }
    let mut avg_gain = 0.0_f64;
    let mut avg_loss = 0.0_f64;
    for i in 1..=period {
        let d = prices[i] - prices[i - 1];
        if d > 0.0 { avg_gain += d; } else { avg_loss += d.abs(); }
    }
    avg_gain /= period as f64;
    avg_loss /= period as f64;
    for i in period..prices.len() - 1 {
        let d = prices[i + 1] - prices[i];
        avg_gain = (avg_gain * (period as f64 - 1.0) + d.max(0.0)) / period as f64;
        avg_loss = (avg_loss * (period as f64 - 1.0) + (-d).max(0.0)) / period as f64;
    }
    let rs = if avg_loss == 0.0 { 100.0 } else { avg_gain / avg_loss };
    Some(100.0 - 100.0 / (1.0 + rs))
}

/// Volatility: stddev of last N closes / mean * 100
pub fn volatility(prices: &[f64], period: usize) -> f64 {
    if prices.len() < period { return 0.0; }
    let window = &prices[prices.len() - period..];
    let mean   = window.iter().sum::<f64>() / period as f64;
    let var    = window.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / period as f64;
    var.sqrt() / mean * 100.0
}

/// Momentum: percentage change over N candles
pub fn momentum(prices: &[f64], period: usize) -> f64 {
    if prices.len() <= period { return 0.0; }
    let n = prices.len();
    (prices[n - 1] - prices[n - 1 - period]) / prices[n - 1 - period] * 100.0
}

/// Volatility trend: vol now vs vol N candles ago (>1 = expanding)
pub fn vol_trend(prices: &[f64], period: usize) -> f64 {
    if prices.len() < period * 2 + 5 { return 1.0; }
    let n       = prices.len();
    let vol_now = volatility(&prices[n - period..], period);
    let vol_old = volatility(&prices[n - period * 2..n - period], period);
    if vol_old == 0.0 { 1.0 } else { vol_now / vol_old }
}
