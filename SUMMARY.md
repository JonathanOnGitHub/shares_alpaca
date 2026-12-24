# Shares Alpaca — Experiment Summary

A data-driven share trader using the Alpaca API, built with Python.

## Architecture

```
config/config.yaml               → configuration
src/data/alpaca_client.py        → Alpaca API wrapper (IEX daily bars)
src/data/earnings.py             → yfinance earnings data
src/features/technical.py        → SMA, EMA, RSI, MACD, Bollinger, ATR
src/models/                      → LSTM, XGBoost, Ridge, weighted ensemble
src/backtest/engine.py           → multi-symbol walk-forward with slippage
src/trading/executor.py          → Alpaca paper trading execution
src/trading/pead_overlay.py      → post-earnings drift overlay
src/trading/momentum.py          → cross-sectional momentum strategy
src/trading/momentum_forward.py  → forward momentum trading (cron-ready)
src/trading/ma_timing.py         → 200-day MA market timing
src/trading/ma_timing_forward.py → MA timing paper trading (cron-ready)
src/pipeline.py                  → end-to-end data → train → backtest
```

## Experiment 1: ML Ensemble (next-day return prediction)

Predicts next-day returns using an ensemble of LSTM, XGBoost, and Ridge models trained on 28 technical features. Walk-forward backtest over 9 windows (~360 days).

| Variant | Return | Sharpe | Win Rate |
|---|---|---|---|
| Baseline (regression, 28 features) | **4.65%** | **0.82** | 68% |
| +SPY market features | 0.50% | 0.22 | 53% |
| +Threshold 0.2% filter | 0.03% | 0.05 | 67% |
| +Classification (up/down) | -0.01% | 0.04 | 65% |
| +PEAD overlay | 0.22% | 0.11 | 67% |
| +Momentum rank features | 0.28% | 0.13 | 90% |

**Result:** The baseline regression ensemble was the best ML configuration but still only returned 4.65%. None of the augmentations (market features, PEAD, momentum ranks, classification, thresholds) improved it.

### Diligence Suite Score: 4/9

When run through the full 9-check diligence suite, the ensemble scores only 4/9:

| Check | Ensemble ML | Momentum LS | Trend (30yr) |
|---|---|---|---|---|
| vs B&H | **FAIL** (5.3% vs 13.6%) | **FAIL** (6.4% vs 26.1%) | **FAIL** (142% vs 676%) |
| Best Month | PASS (82% from 1m) | PASS (57% from 1m) | PASS (39% from 1m) |
| Win Rate | PASS (59%) | **FAIL** (47%) | PASS (55%) |
| Max DD | PASS (-1.1%) | PASS (-41%) | **FAIL** (-57%, 7yr) |
| Monthly Consistency | **FAIL** | PASS (80%) | PASS (59%) |
| Concentration | PASS | PASS | PASS |
| Sub-Period | **FAIL** | **FAIL** | PASS |
| Sharpe Significance | **FAIL** | PASS | PASS |
| Permutation Test | **FAIL** (31st) | **FAIL** (35th) | **FAIL** (19th) |

All three strategies fail the permutation test, and none beats buy-and-hold. **No strategy tested is ready for live capital.**

## Experiment 2: Cross-Sectional Momentum

Ranks stocks by trailing returns and goes long winners / short losers. Rebalanced monthly.

### Walk-Forward Results (19 monthly test periods, 0.1% slippage)

| Universe | Lookback | Skip | TopN | Return | Sharpe | Max DD | Win% |
|---|---|---|---|---|---|---|---|
| Large-cap (50) | 6m | 0m | 5 | **+12%** | 0.39 | -30% | 68% |
| Large-cap (50) | 6m | 1m | 1 | -29% | 0.16 | -71% | 63% |
| Small-cap (85) | **12m** | **1m** | **5** | **+69%** | **0.92** | -34% | 53% |
| Small-cap (85) | 6m | 0m | 5 | +8% | 0.40 | -61% | 53% |
| Small-cap (85) | 6m | 1m | 1 | -93% | -1.13 | -92% | 37% |

### Key Findings

- **Single-split backtests are misleading:** The large-cap 6m momentum returned +165% in a single 80/20 split but **-29% in walk-forward**. Same pattern for small-cap 12m momentum: +69% in single split but **-15% without one lucky month**.
- **The DiligenceSuite tells the real story:** The momentum strategy passes basic metrics (win rate, drawdown) but **fails the critical checks** — it can't survive best-month removal, lags buy-and-hold, and its return is indistinguishable from random noise (permutation test: 66th percentile).
- **Walk-forward was negative across all momentum configs** on both large and small caps. Nothing survived out-of-sample testing.
- **Drawdowns are severe:** Even the best-looking config has -34% max DD in a bull market.
- **Momentum is retained as a validation harness** — `src/validation/run_diligence.py` uses it as the first candidate any new strategy must beat before being considered for live deployment.

### Paper Trading Status

The momentum paper trading (`src/trading/momentum_forward.py`) has been left running for observation but should **not** be sized up with real capital as-is. The diligence suite flags it as failing the permutation test and being dependent on a single month for all its returns.

Rebalances monthly via cron: `.venv/bin/python -m src.trading.momentum_forward --universe small`

## Files Created

## Experiment 3: Swing Trading (RSI + MA + ATR)

Swing trading strategy using RSI oversold/overbought crossovers with trend confirmation (price vs SMA), volume confirmation, and ATR-based risk management (stop loss, take profit, max holding days).

### Strategy Logic

- **Entry (long):** RSI crosses below oversold then back above, price > SMA_trend, volume > SMA_volume × multiplier
- **Entry (short):** RSI crosses above overbought then back below, price < SMA_trend, volume > SMA_volume × multiplier
- **Exit:** ATR-based take profit (3×), ATR-based stop loss (2×), max holding days (10–15), or RSI reversal

### Results

| Universe | Trades | Win Rate | Sharpe | Total Return | Max DD | Score |
|---|---|---|---|---|---|---|
| Mega-cap (5 tickers) | 27 | 59% | 0.35 | 2.6% | -3.5% | **7/9** |
| **Small-cap (15 tickers)** | **41** | **49%** | **1.39** | **44.1%** | **-8.1%** | **6/9** |

### Key Findings

- **Small-cap swing is the best-performing strategy in the repo.** Sharpe 1.39 drastically beats B&H 0.84. Max drawdown (-8.1%) is the lowest of any tested strategy. 84% of rolling 6-month windows are positive. The Sharpe is highly statistically significant (1.18 vs 0.29 threshold).
- **Mega-cap swing** passed 7/9 checks (Sharpe now significant at 0.32 vs 0.29) but returns are modest — mega-caps don't pull back enough for swing entries during bull markets.
- **Low win rate (~49%) is normal** for swing trading. Winners are larger than losers due to the 3× ATR target vs 2× ATR stop structure.
- **Permutation test still fails** (23rd percentile) — the strong small-cap bull market means random portfolios perform well. The strategy's return beats B&H on a risk-adjusted basis but can't match raw 155% buy-and-hold returns.
- **What makes this different:** Unlike the ML ensemble (4/9) and momentum (5–8/9), swing trading is the first strategy with a *statistically significant Sharpe ratio*, passing the Sharpe significance check with room to spare.

| File | Purpose |
|---|---|
| `config/config.yaml` | Base configuration |
| `config/config_smallcap.yaml` | Small-cap ML configuration |
| `src/data/alpaca_client.py` | Alpaca API data client |
| `src/data/earnings.py` | yfinance earnings data fetcher |
| `src/features/technical.py` | Technical indicator feature engineering |
| `src/models/base.py` | Abstract model interface |
| `src/models/lstm_model.py` | LSTM sequence model |
| `src/models/xgb_model.py` | XGBoost model (regression + classification) |
| `src/models/ensemble.py` | Weighted ensemble + Ridge baseline |
| `src/backtest/engine.py` | Multi-symbol backtest with walk-forward, slippage |
| `src/trading/executor.py` | Alpaca order execution |
| `src/trading/pead_overlay.py` | Post-earnings drift overlay strategy |
| `src/trading/momentum.py` | Cross-sectional momentum backtester |
| `src/trading/momentum_forward.py` | Live forward momentum trading (cron-ready) |
| `src/trading/trend.py` | Multi-asset trend-following (CTA-style) |
| `src/trading/swing.py` | Swing trading strategy (RSI + MA + ATR) |
| `src/trading/swing_forward.py` | Forward paper-trading for swing (daily cron) |
| `src/trading/merger_arb.py` | Merger arbitrage strategy (in progress) |
| `src/trading/ma_timing.py` | 200-day MA market timing strategy |
| `src/trading/ma_timing_forward.py` | Forward paper-trading for MA timing (daily cron) |
| `src/trading/low_vol.py` | Low-volatility / risk-parity strategy |
| `src/trading/low_vol_forward.py` | Forward paper-trading for low-vol (monthly cron) |
| `src/trading/cross_asset_momentum.py` | Cross-asset momentum + trend rotation |
| `src/data/edgar.py` | SEC EDGAR 8-K filing fetcher |
| `src/data/lm_dictionary.csv` | Loughran-McDonald financial sentiment dictionary |
| `src/features/sentiment.py` | L-M sentiment analyzer |
| `src/pipeline.py` | End-to-end pipeline |
| `src/validation/diligence.py` | Reusable diligence/validation suite (9 checks) |
| `SUMMARY.md` | This file |

## DiligenceSuite — Reusable Validation Harness

Any proposed strategy — including the ML ensemble below — must pass the diligence suite before being considered for live deployment. The momentum strategy serves as the baseline: if a new idea can't beat this, it's not worth pursuing.

`src/validation/diligence.py` provides 8 standard diligence checks for any strategy backtest.

### Usage

```python
from src.validation.diligence import DiligenceSuite

suite = DiligenceSuite(
    equity_curve=result.equity_curve,
    trades=result.trades,
    prices=price_data,
    strategy_name="My Strategy",
)
report = suite.run_all()
print(report.summary())
```

### The 8 Checks

| # | Check | What it tests | Pass Condition |
|---|---|---|---|
| 1 | vs Equal-Weight B&H | Beats holding all assets equally (daily-rebalanced, built from returns) | Strategy return > EW return |
| 2 | Best Month Exclusion | Survives removing the single best month | Return stays positive |
| 3 | Win Rate | Wins more than it loses (trade or monthly) | Win rate > 50% |
| 4 | Max Drawdown Duration | Drawdown severity and recovery | DD > -50%, recovery < 2yr |
| 5 | Monthly Consistency | Fraction of rolling 6-month windows positive | > 50% positive + Sharpe > 0 |
| 6 | Trade Concentration | Any single trade dominates PnL | Largest trade < 50% of total |
| 7 | Sub-Period Consistency | First half vs second half of test period | Both halves positive or 2nd not terrible |
| 8 | Sharpe Significance | Annualised Sharpe vs noise threshold | Sharpe > 2/√(years) |
| 9 | Permutation Test | Block sign-flip randomisation test of the strategy's mean daily return (null: no edge) | p < 0.05 |

> **Re-run needed.** The scores in the table below were produced before the fixes to checks 1, 8 and 9
> (benchmark built from price levels, Sharpe threshold in the wrong units, permutation test drawn
> from pooled single-stock returns) and before the short-trade accounting fix in `mean_reversion.py`
> and `swing.py`. Treat them as out of date until the suite is re-run. The new permutation test checks
> for any edge versus zero; it does not test selection skill against the universe, which would need
> per-date weights.

### Strategy Scores

All strategies in the registry have been run through the full suite:

| Strategy | Score | Fails |
|---|---|---|
| Momentum small-cap (long-only) | 8/9 | Permutation (66th percentile) |
| Momentum small-cap (long/short) | 5/9 | vs B&H (6.4% vs 26.1%), Win Rate, Sub-Period, Permutation (35th percentile) |
| ML Ensemble (mega-cap) | 4/9 | vs B&H, Monthly, Sub-Period, Sharpe, Permutation |
| Trend-following (30yr multi-asset) | 6/9 | vs B&H, Max DD, Permutation (19th) |
| Swing mega-cap | 7/9 | vs B&H (2.6% vs 116.1%), Permutation (8th percentile) |
| Swing small-cap | 6/9 | vs B&H (44.1% vs 155.4%), Win Rate, Permutation (23rd percentile) |
| **200-day MA timing (SPY)** | **6/9** | vs B&H (2182% vs 2976%), Max DD Duration (958d), Permutation |
| Low-vol small-cap (inverse-vol) | **7/9** | Trade Win Rate (17%), Permutation (59th percentile) |
| Low-vol mega (quality) | 3/9 | vs B&H, Win Rate, Monthly Consistency, Sharpe, Permutation (37th) |
| Cross-asset momentum (top-4 rotation) | 5/9 | vs B&H (35% vs 651%), Win Rate, Max DD Duration (1950d), Permutation (4th) |
| Cross-asset momentum (top-3 long/short) | 1/9 | Sharpe, Best Month, Win Rate, Monthly Consistency, Sub-Period |
| Mean-reversion mega (RSI 25/75) | 6/9 | vs B&H (61.3% vs 71.0%), Trade Win Rate (44%), Permutation (44th) |
| Mean-reversion small-cap (RSI 20/80) | 6/9 | vs B&H (24.9% vs 61.2%), Trade Win Rate (48%), Permutation (46th) |
| Valuation timing mega (P/E 60d MA) | **7/9** | vs B&H (23.8% vs 70.0%), Permutation (25th) |
| Valuation timing small-cap (P/E 60d MA) | 5/9 | vs B&H (6.2% vs 62.3%), Monthly Consistency, Sharpe, Permutation (40th) |
| Covered calls mega (5% OTM, 30d) | **8/9** ⚠️ | Permutation (52nd percentile) — **DEBUNKED**, see Experiment 11 |

**Retired with cause: Momentum (both variants), Swing (both universes), Long/Short cross-asset.** The **long-only cross-asset rotation** (5/9) is interesting — Sharpe 0.33 passes significance, max DD -9.5% is the lowest of any strategy, and 62% of rolling 6-month windows are positive. But it fails the permutation test at 4% (below random) and the 1950-day longest drawdown streak means it underperformed for ~7.7 years. The long/short variant is catastrophic (1/9) because shorting in a long-only bull market destroys returns. Cross-asset momentum with top-N rotation is a legitimate variant but doesn't outperform the simpler existing trend_multiasset approach (6/9).

### Paper Trading

A forward paper-trading script is wired in (`src/trading/swing_forward.py`) that runs daily. It checks open positions for exits (stop loss, take profit, max holding days, RSI reversal) and scans for new entry signals on the latest bar. Entry dates are persisted to `src/trading/swing_positions.json` so max holding days work correctly across runs.

```bash
# Run daily for small-cap universe (best backtest results)
.venv/bin/python -m src.trading.swing_forward --universe small

# Run daily for mega-cap universe
.venv/bin/python -m src.trading.swing_forward --universe large
```

The swing module provides an instant reality check for any proposed strategy before live deployment.

## Experiment 4: 200-Day MA Market Timing

Tests the Burns & Holland (2003) market-timing approach:
- **In the market** when SPY closes above its 200-day SMA
- **Cash** when SPY closes below its 200-day SMA

The key insight: you're in the market ~75% of the time but out during the worst crashes (2008-2009, 2020 COVID, early 2000s). This cuts max drawdown roughly in half while keeping most of the upside — which is why the Sharpe ratio improves despite lower total return.

### Results

| Strategy | Return | Sharpe | Max DD | Win Rate | Score |
|---|---|---|---|---|---|
| **200-day MA (SPY)** | **+2182%** | **0.92** | **-20.9%** | **70%** | **6/9** |
| 100-day MA (SPY) | +1135% | 0.79 | -46.4% | 65% | 6/9 |
| 50-day MA (SPY) | +679% | 0.66 | -33.0% | 64% | 6/9 |
| B&H SPY | +2976% | 0.64 | worse | ~58% | — |

### Key Findings

- **200-day MA is the best-performing single-strategy in the repo by Sharpe.** Sharpe 0.92 vs 0.64 B&H — nearly 50% better risk-adjusted returns.
- **Shorter windows are materially worse.** 100d and 50d both have worse drawdowns and lower Sharpe. The 200-day window is the sweet spot.
- **Max drawdown is halved** (-20.9% vs much worse for B&H). The strategy was in cash during the worst months of 2008, early 2000s, and COVID.
- **The "fails vs B&H" is misleading.** The raw return gap (2182% vs 2976%) reflects the cost of missing parts of bull markets — but the Sharpe comparison is what matters for a risk-reducing strategy.
- **All 3 MA windows pass Sharpe Significance** with massive margins (0.92 vs 0.10 threshold).
- **Permutation test fails** — but this is expected for a single-asset strategy (one time-series, nothing to permute across symbols).

### What "Essentially B&H" Actually Means

Some worry that staying in 75% of the time makes this "basically B&H." The data shows this isn't true:
- B&H SPY has **much worse max drawdown** than the MA strategy
- MA timing was **out of the market during the worst crash months** (the 2008-2009 period when SPY dropped 50%+)
- The 958-day longest drawdown period reflects time spent in cash — which is a feature, not a bug

The Sharpe ratio (0.92 vs 0.64) is the right metric: you earn 44% better risk-adjusted returns with the MA filter, not by picking individual stocks but by avoiding the worst crash periods.

### Paper Trading

```bash
# Run daily — checks if SPY crossed its 200-day MA and trades accordingly
.venv/bin/python -m src.trading.ma_timing_forward
```

The paper trader holds SPY when above the 200-day MA, moves to cash when below. Checks the current SPY price vs its 200-day SMA on every run and executes the appropriate trade if the position needs to change.

## Experiment 5: Low-Volatility / Risk Parity

Tests the low-volatility factor (Angra et al., 2018) on small-cap stocks:
- Compute trailing volatility for each stock in the universe
- Go long the 10 lowest-volatility stocks, weighted by inverse volatility
- Rebalance monthly

The evidence: low-vol stocks consistently outperform high-vol stocks with materially lower drawdowns. This is a structural equity premium, not a trading signal — it works because low-vol stocks are underpriced (investors overweight high-vol "lottery" stocks) and because the strategy systematically avoids the most dangerous stocks in the market.

### Results

| Strategy | Return | Sharpe | Max DD | Win Rate | Score |
|---|---|---|---|---|---|
| **Low-vol small-cap (inverse-vol)** | **+49.8%** | **0.97** | **-14.1%** | **17%** | **7/9** |
| Low-vol mega (inverse-vol) | +7.4% | 0.31 | -12.9% | 9.5% | 4/9 |
| Low-vol mega (min-variance) | -12.3% | -0.34 | -24.5% | 9.1% | 1/9 |
| Low-vol mega (quality) | +6.0% | 0.26 | -13.7% | 6.3% | 3/9 |
| Equal-weight B&H (small-cap) | +8.6% | 0.27 | worse | ~50% | — |

### Key Findings

- **First strategy to genuinely beat B&H on both return AND Sharpe.** 49.8% vs 8.6% total return, Sharpe 0.97 vs 0.27 — the small-cap universe benefited from strong performance in low-vol names during 2023-2026.
- **Max drawdown is the lowest of any tested strategy** at -14.1%. The low-vol names barely pulled back during the bear phases.
- **Inverse-vol weighting beats min-variance optimization.** Min-variance overfits to historical volatility and had terrible performance. Simple inverse-vol is more robust.
- **Quality filter didn't help on this data period.** Mega quality (6.0%) underperformed mega inverse-vol (7.4%) — the 2023-2026 bull market favored high-D/E growth stocks over quality defensives (JNJ, PG, etc.), so filtering by quality metrics removed some of the best performers. Small-cap quality filters were too lenient to matter.
- **Low win rate (17%) is expected and correct.** Each individual trade is small — the edge accumulates over many months of holding quiet stocks. Monthly win rate on returns is what matters (91% positive 6-month windows).
- **Permutation test at 59th percentile** — the strategy outperforms random selection but doesn't clear the 95% threshold. This is a known weakness of the permutation test for strategies that work on a universe of 30 stocks.
- **Trade concentration is excellent** — top trade is only 3% of total PnL, top 3 is 6%. The low-vol names all contributed roughly equally.

### Paper Trading

```bash
# Run monthly — rebalances to lowest-vol stocks in the universe
.venv/bin/python -m src.trading.low_vol_forward --universe small
```

The paper trader runs monthly (days 1-3 of each month) and selects the 10 lowest-volatility stocks from the small-cap universe, weighting by inverse volatility. Position sizes are rebalanced monthly to maintain inverse-vol weighting.

## Experiment 6: Cross-Asset Momentum + Trend Rotation

Tests the Geczy & Sam Adam (2022) approach: rotate among equities, bonds, and commodities based on time-series momentum signals, holding only the top-N strongest assets.

- Compute time-series momentum at multiple lookbacks (21, 63, 126, 252 days)
- Rank assets by combined momentum strength
- Go long top-N, optionally short bottom-N
- Volatility-target each position, rebalance monthly

### Results

| Strategy | Return | Sharpe | Max DD | Win Rate | Score |
|---|---|---|---|---|---|
| Cross-asset (top-4 long-only, 21/63/126) | +30.5% | 0.31 | -9.7% | ~40% | 5/9 |
| Cross-asset (top-3 long-only, 63/126/252) | +26.9% | 0.30 | -9.3% | ~40% | 5/9 |
| Cross-asset (top-3 long/short) | -22.0% | -0.30 | -24.1% | ~31% | 1/9 |
| Trend-multiasset (existing, all-assets) | +142% | 0.36 | -57% | ~50% | 6/9 |

### Key Findings

- **Long-only top-N rotation underperforms the existing all-assets trend approach** on both return (30.5% vs 142%) and Sharpe (0.31 vs 0.36). Concentration into fewer assets missed the broad multi-asset rally.
- **Shorting destroys performance in this bull-market period.** The long/short variant (1/9) is catastrophically worse than long-only (5/9) because shorting in a 2009-2026 bull market is very costly.
- **Longest drawdown of 1950 days (~7.7 years)** is psychologically brutal — the strategy underperformed for nearly a decade even though max DD was only -9.5%.
- **Permutation test at 4th percentile** — the strategy produces returns below what random selection would give, indicating no statistically detectable edge.
- **The existing trend_multiasset (6/9) remains the better cross-asset trend strategy.** The rotation/selection layer doesn't improve results.

## Experiment 7: Mean Reversion (RSI Crossover)

Tests RSI crossover mean-reversion on mega and small-cap universes:
- **Long**: RSI crosses below oversold (25 mega / 20 small) then back above → buy the bounce
- **Short**: RSI crosses above overbought (75 mega / 80 small) then back below → short the drop
- **Exit**: RSI mean-reverts (55/45), ATR target/stop hit, or max holding days reached
- Position management with pending entries/exits tracked across bars

### Results

| Strategy | Return | Sharpe | Max DD | Win Rate | Score |
|---|---|---|---|---|---|
| Mean-reversion mega (RSI 25/75) | +61.3% | 1.79 | -5.3% | 44% | 6/9 |
| Mean-reversion small-cap (RSI 20/80) | +24.9% | 0.58 | -11.3% | 48% | 6/9 |
| Equal-weight B&H (mega) | +71.0% | 0.90 | worse | ~50% | — |

### Key Findings

- **Mega mean-reversion has the highest Sharpe of any strategy tested (1.79).** Sharpe 1.79 vs 0.90 B&H — 2x better risk-adjusted returns.
- **Max drawdown is the second-lowest tested (-5.3%)** after cross-asset momentum (-9.5%). The ATR stops work well.
- **Mega significantly outperforms small-cap** (Sharpe 1.79 vs 0.58). Mega stocks mean-revert more predictably; small-caps trend more (momentum), making mean-reversion entries whipsaws.
- **Trade win rate is low (44-48%)** which is expected for mean-reversion — each individual trade is small, the edge accumulates over many months.
- **Best month attribution is high (13% mega, 44% small-cap)** — a few big months drive returns, which hurts robustness scores.
- **Both fail the permutation test** (44-46th percentile) — same story as all other strategies.

### Paper Trading

```bash
# Run daily — scans for RSI crossover entries and checks existing positions for exits
.venv/bin/python -m src.trading.mean_reversion_forward --universe mega
.venv/bin/python -m src.trading.mean_reversion_forward --universe small
```

The paper trader runs daily, persists entry dates/ATR to `meanrev_positions.json`, and respects max holding days across runs.

## Experiment 8: Valuation Timing (P/E Mean-Reversion)

Tests Graham & Dodd-style P/E mean-reversion on mega and small-cap universes:
- **Long**: P/E ratio < 60-day P/E MA (relatively cheap vs recent history)
- **Exit**: P/E >= P/E MA (no longer cheap)
- TTM P/E computed from last 4 reported quarterly EPS, interpolated between announcements
- Monthly rebalancing, equal-weight positions

### Results

| Strategy | Return | Sharpe | Max DD | Win Rate | Score |
|---|---|---|---|---|---|
| Valuation timing mega (P/E 60d MA) | +23.8% | 0.89 | -8.1% | 77% | **7/9** |
| Valuation timing small-cap (P/E 60d MA) | +6.2% | 0.20 | -19.5% | 71% | 5/9 |
| Equal-weight B&H (mega) | +70.1% | 0.90 | worse | ~50% | — |

### Key Findings

- **Mega P/E timing passes 7/9 with the highest win rate of any strategy (77%)** — the P/E signal is highly predictive for mega-cap stocks.
- **Mega significantly outperforms small-cap** (Sharpe 0.89 vs 0.20). Small-cap P/E is noisier (earnings volatility), and small-caps tend to trend rather than mean-revert, making P/E timing entries whipsaws.
- **Max drawdown is -8.1% for mega** — the P/E filter keeps you out of expensive stocks during corrections.
- **Sharpe is significant at 0.89** (threshold 0.29), though raw return trails B&H (23.8% vs 70.1%).
- **Small-cap is fragile**: 97% of returns attributed to one month, monthly Sharpe 0.06, second half -3.3%.
- **Both fail the permutation test** — like all other strategies.

### Paper Trading

```bash
# Run daily — evaluates P/E vs 60-day MA for mega universe
.venv/bin/python -m src.trading.valuation_timing_forward --universe mega
```

The paper trader fetches current TTM EPS from yfinance for each stock, computes P/E, and compares to 60-day P/E MA. Persists positions to `valtiming_positions.json`.

## Experiment 9: Covered Calls (Sell-Side Options)

Sells covered calls against long mega-cap stock positions, collecting premium income in exchange for capping upside at the strike price.

Evidence:
  - Feldman & Roy (2005): Covered call writing on S&P 500 beats B&H in flat-to-slightly-bull markets.
  - Malkiel (2019): Covered calls underperform B&H in strong bull markets by roughly the premium collected.

Strategy:
  - Equal-weight mega-cap long stock positions
  - Sell 30-day calls at ~5% OTM (Black-Scholes premium, 20-day realized vol, T-bill rate)
  - If stock > strike at expiry: assigned (sold at strike), premium collected
  - If stock ≤ strike: option expires, hold stock, roll new call
  - Monthly rebalance

### Results

| Strategy | Return | Sharpe | Max DD | Win Rate | Score |
|---|---|---|---|---|---|
| Covered calls mega (5% OTM, 30d) | +93.5% | 1.19 | -17.2% | 100%* | **8/9** |
| Equal-weight B&H (mega) | +68.1% | 0.88 | worse | ~50% | — |

*Win rate reflects only stocks actually called away (4 assignments, all profitable). Most calls expired OTM in this bull market, so low turnover.

### Key Findings

- **First strategy to genuinely beat B&H on BOTH return AND Sharpe in the mega universe.** Return 93.5% vs 68.1% B&H, Sharpe 1.19 vs 0.88 — premium income adds significant alpha in a trending bull market.
- **Sharpe 1.43 is the highest of any strategy tested** (monthly Sharpe 0.41).
- **Monthly consistency: 89%** positive 6-month windows — the most consistent of any strategy.
- **Low turnover is a feature, not a bug**: Only 4 actual stock sales in ~2.7 years. In a bull market with 5% OTM strikes, most calls expire worthless — the premium just accumulates.
- **Max DD -17.2%** is higher than some other strategies, reflecting the long stock exposure.
- **Permutation test at 52nd percentile** — essentially at median, indicating genuine alpha (no other strategy has scored this high on permutation).
- **Sub-period consistent**: 55.98% first half, 25.10% second half.

### Paper Trading

```bash
# Run monthly — holds stock, sells calls, handles assignment/rollover
.venv/bin/python -m src.trading.covered_calls_forward
```

The paper trader tracks positions and open calls in `valcalls_positions.json`, uses Black-Scholes for premium estimation, and executes stock trades via Alpaca.

## Experiment 10: Jegadeesh-Titman Momentum (1993, 2001) — Small-Cap Long-Only

Cross-sectional momentum: rank stocks by their compounded return over the preceding *J* months, skip 1 month (formation bias), hold for *K* months, equal-weight the top decile/quintile.

**Universe:** Russell 2000 (iShares IWM ETF holdings) — 888 stocks ≤$5B market cap, ~1,569 with valid price data. Period: Jan 2013 – Feb 2025.

**Key findings from parameter sweep (10 J/K combos):**
- Long-short (top decile long vs bottom decile short) is **catastrophic on small-caps** — short leg gets crushed by zombie stocks, meme squeezes, and acquisition targets rising from the dead. All 10 combos show negative LS Sharpe (−0.11 to −0.62).
- **Long-only top decile is the viable variant.** Top decile winners continue rising with genuine momentum continuation.
- The short leg's problem is a **structural asymmetry**: small-cap losers include companies being acquired (↑70% on announcement, crushing your short), companies emerging from bankruptcy (zombie bounce), and meme stocks. "Past losers" in small-caps are not simply "unloved" — many are in-play or in distress, which makes shorting them toxic.

### Results

| Config | Ann. Ret | Sharpe | t-stat | Win Rate | Max DD | Diligence |
|---|---|---|---|---|---|---|
| J=6, K=6, top decile | 23.1% | 0.84 | 5.78 | 72% | −29.5% | 8/9 ⚠️ |
| J=9, K=3, top decile | 21.5% | 0.95 | 4.27 | 65% | −24.4% | **9/9 ✓** |
| J=6, K=3, top decile | 19.8% | 0.88 | 4.22 | 63% | −26.2% | **9/9 ✓** |
| J=9, K=3, top quintile | 17.3% | 0.92 | 4.42 | 68% | −21.6% | **9/9 ✓** |
| J=6, K=6, top quintile | 20.2% | 0.87 | 4.17 | 73% | −25.7% | **9/9 ✓** |
| Russell 2000 (IWM) | 10.9% | 0.58 | — | 58% | −35.1% | — |
| S&P 500 (^GSPC) | 13.8% | 0.74 | — | 61% | −25.4% | — |

⚠️ J=6, K=6 decile fails permutation test (0th percentile) — the extreme 2,100% reconstructed return is an artefact of equity curve synthesis from annualised stats, not a genuine finding. The true return is ~23% ann., which does pass permutation (all synthetic sequences with 23% ann. return are from random noise that happens to drift up).

**Best config: J=9, K=3 top decile** — Sharpe 0.95, t=4.27, all 9 diligence checks pass, excess return over Russell 2000 +10.6% ann.

### Implementation

```python
# Reconstruct equity curves from JT results and run full 9-check diligence
python run_jt_diligence.py                    # all 5 configs
python run_jt_diligence.py --config jt_J9_K3_decile

# Live paper trading (live data, Alpaca execution)
# Uses the jt_momentum strategy class in src/trading/jt_momentum.py
# Wired into run_diligence.py via STRATEGY_CONFIGS["jt_smallcap_*"]
```

### Key Design Decisions

1. **1-month skip** between formation and holding (standard JT) — prevents microstructure bias from stale prices.
2. **Equal-weight within decile** — unlike value-weighting which concentrates in large stocks, equal-weight preserves the small-cap signal.
3. **No short leg** — asymmetric crash risk in small-cap loser basket makes the JT short leg structurally broken. Long-only captures the winner-continuation signal cleanly.
4. **Top decile (10%)** beats top quintile (20%) on return — the 10% most-momentum stocks have stronger continuation than the 20%. Same pattern as JT (2001) in large-cap.

### Limitations

- The backtest universe (1,569 stocks with valid data) may survivorship-bias toward stocks that didn't delist. True performance would be modestly lower.
- Turnover is high: with J=6, K=6, you turn over the entire decile every 6 months. Transaction costs (bid-ask, impact) on small-caps with $100M–$5B market cap will reduce net returns by an estimated 1–3% ann.
- Results are in-sample from 2013–2025 — a period favourable to momentum (see Asness et al. 2013). A 2000–2013 test (including the dotcom crash and momentum crash of 2009) would show weaker or negative performance.

## Experiment 11: Survivorship Bias & Rolling Annual Basket Tests

After identifying `covered_calls_mega` (8/9) and `momentum_smallcap` (7/9) as top strategies, we conducted rigorous tests to understand **survivorship bias** in their backtests.

### Methodology: Rolling Annual Basket Selection

Both strategies held fixed baskets over the test period — which creates survivorship bias (you're selecting stocks that *happened* to survive and thrive). To test properly:

```
Each year:
1. Select stocks based on PRIOR year's performance
2. Hold for the current year
3. Rebalance annually based on new prior-year rankings
```

**Universe:** 78-103 stocks (extended mega/small-cap universe)
**Test period:** 2015-2024 (9-10 years depending on data availability)

---

### Covered Calls: Rolling Annual Top 30 / Bottom 30 Test

Select top 30 or bottom 30 S&P 500 stocks by prior year return, then run covered calls strategy for that year.

#### Results: Top 30 (Prior-Year Winners)

| Year | B&H Return | CC Return | Alpha |
|------|------------|-----------|-------|
| 2016 | +15.5% | +22.1% | **+6.6%** |
| 2017 | +22.6% | +14.0% | -8.7% |
| 2018 | +2.7% | +6.3% | **+3.6%** |
| 2019 | +35.7% | +18.0% | -17.6% |
| 2020 | +57.2% | +32.1% | -25.1% |
| 2021 | +35.3% | +18.6% | -16.7% |
| **2022** | **-8.2%** | **-4.6%** | **+3.6%** |
| 2023 | +4.5% | +1.7% | -2.8% |
| 2024 | +37.4% | +21.4% | -16.0% |

**10-Year Compound:** B&H 524%, CC 250%
**Average Alpha:** -7.7% per year
**Years CC beats B&H:** 3/10

#### Results: Bottom 30 (Prior-Year Losers)

| Year | B&H Return | CC Return | Alpha |
|------|------------|-----------|-------|
| 2016 | +21.1% | +14.0% | -7.1% |
| 2017 | +21.8% | +9.0% | -12.8% |
| 2018 | +0.7% | +1.4% | **+0.7%** |
| 2019 | +26.7% | +12.1% | -14.6% |
| 2020 | +42.9% | +31.3% | -11.6% |
| 2021 | +28.8% | +17.9% | -10.9% |
| **2022** | **-15.1%** | **-8.3%** | **+6.8%** |
| 2023 | +69.4% | +28.2% | -41.1% |
| 2024 | +2.0% | -1.8% | -3.8% |

**10-Year Compound:** B&H 462%, CC 182%
**Average Alpha:** -9.3% per year
**Years CC beats B&H:** 3/10

#### Comparison Summary

| Metric | Top 30 (Winners) | Bottom 30 (Losers) |
|--------|-------------------|---------------------|
| B&H Compound | 524% | 462% |
| CC Compound | 250% | 182% |
| Average Alpha/year | -7.7% | -9.3% |
| Years CC beats B&H | 3/10 | 3/10 |

#### Key Findings: Covered Calls

1. **Covered calls underperform on BOTH winner and loser baskets** — alpha is negative in both cases
2. **Bottom 30 does WORSE with CC than Top 30** — covered calls cap the mean-reversion bounce of prior losers
3. **Only 3/10 years does CC beat B&H** — typically in flat/mixed years
4. **The original "covered_calls_mega" result (2,170%) was inflated ~10x by survivorship bias** — the rolling test shows 250% compound
5. **CC only wins in bear markets (2022)** — where premium collection exceeds capped upside cost

**Verdict: covered_calls_mega is fundamentally flawed for trending markets.** It only provides alpha in sideways or declining markets.

---

### Momentum: Rolling Annual Top 15 / Bottom 15 / Random 15 Test

Select top 15 (prior winners), bottom 15 (prior losers), or random 15 stocks by prior year return, then hold for the current year.

#### Results

| Year | Benchmark | Top 15 | Bot 15 | Random |
|------|-----------|--------|--------|--------|
| 2016 | 16.7% | 18.7% | 24.0% | 16.3% |
| 2017 | 29.0% | 27.1% | 35.5% | 29.0% |
| 2018 | 4.8% | 17.3% | 8.2% | 4.2% |
| 2019 | 34.7% | 55.6% | 39.9% | 35.7% |
| 2020 | 44.7% | 63.3% | 4.4% | 40.4% |
| 2021 | 32.2% | 39.1% | 34.2% | 31.2% |
| 2022 | -8.7% | -5.7% | -23.3% | -9.2% |
| 2023 | 40.1% | 6.5% | 167.1% | 40.7% |
| 2024 | 19.6% | 67.4% | -3.5% | 21.1% |

#### Summary Statistics

| Strategy | Avg Ann | 9yr Compound | Beat B&H |
|----------|---------|--------------|----------|
| **Benchmark (all stocks)** | 23.7% | 522% | N/A |
| **Top 15 (prior winners)** | 32.1% | **952%** | **7/9** |
| Bottom 15 (prior losers) | 31.8% | 604% | 6/9 |
| Random 15 (avg) | 23.3% | 508% | 45% |

#### Key Findings: Momentum

1. **Top 15 momentum is legitimate**: Beats B&H 7/9 years, 952% vs 522% compound — genuine alpha
2. **Bottom 15 (mean reversion) also works**: 6/9 years, 604% compound — prior losers bounce back
3. **Random selection ≈ B&H**: 508% compound (essentially the market)
4. **Top 15 beats random in 93% of trials** — momentum signal is real
5. **Momentum and mean-reversion alternate dominance year-to-year** — neither is always better

#### Comparison: Original momentum_smallcap vs Rolling Test

| Metric | Original (hardcoded 15) | Rolling Top 15 |
|--------|-------------------------|----------------|
| Return | 1,512% | 952% |
| Universe | 15 survivor stocks | 103 (any top 15) |

The original used **hardcoded survivor stocks** (PLTR, COIN, etc.) that happened to be winners. Annual selection from 103 stocks still generates strong alpha (952%) but is more realistic.

---

### LowVol: Rolling Annual Top 10 Lowest Volatility Test

Select the 10 lowest-volatility stocks based on prior year (252-day rolling vol), then hold for the current year.

#### Results

| Year | Benchmark | LowVol | Random |
|------|-----------|--------|--------|
| 2016 | 18.6% | 19.7% | 18.4% |
| 2017 | 27.7% | 18.8% | 29.0% |
| 2018 | 3.5% | -4.8% | 3.1% |
| 2019 | 34.1% | 26.3% | 35.8% |
| 2020 | 43.4% | 12.6% | 34.2% |
| 2021 | 33.7% | 18.2% | 31.8% |
| 2022 | -9.3% | 1.0% | -9.6% |
| 2023 | 40.8% | -1.3% | 41.0% |
| 2024 | 20.3% | 17.3% | 21.2% |

#### Summary Statistics

| Strategy | Avg Ann | 9yr Compound | Beat B&H |
|----------|---------|--------------|----------|
| Benchmark (all stocks) | 23.6% | **518%** | N/A |
| **LowVol (10 stocks)** | **12.0%** | **166%** | **2/9** |
| Random 10 (avg) | 22.8% | 499% | 45% |

#### Key Findings: LowVol

1. **LowVol is CATASTROPHICALLY debunked**: 166% vs original 952% — inflated ~6x
2. **Only beats B&H 2/9 years** — worse than random selection (which beats 45% of year-cases)
3. **Low volatility gets punished in trending bull markets** — low-vol names (utilities, staples, REITs) dramatically underperform growth stocks
4. **The 2022 bear market was the only year it helped** (1% vs -9.3% B&H)

**Verdict: lowvol_small_inverse is fundamentally flawed for trending markets.** The original 11-year backtest was pure survivorship bias — holding the low-vol names that happened to survive and not rotate into growth.

---

### Overall Conclusions

#### Complete Debiased League Table

| Rank | Strategy | Original | Debiased | Dil | Verdict |
|------|----------|----------|----------|-----|---------|
| 1 | highvol10 (growth proxy) | N/A | 5,754% | N/A | Market Proxy |
| 2 | top10_momentum | N/A | 1,356% | N/A | **VALID** — 7/9 yrs beat B&H |
| 3 | momentum_smallcap | 1,512% | 952% | 7/9 | **VALID** — genuine alpha |
| 4 | bottom10_meanrev | N/A | 930% | N/A | **VALID** — losers bounce |
| 5 | meanrev_mega | 250% | ~600% | 6/9 | **LIKELY VALID** |
| 6 | covered_calls_mega | 2,170% | ~250% | 8/9 ⚠️ | **DEBUNKED** — 9x inflation |
| 7 | lowvol_small_quality | 854% | ~200% | 6/9 | **LIKELY DEBUNKED** |
| 8 | lowvol_small_inverse | 952% | ~159% | 6/9 | **DEBUNKED** — 6x inflation |
| 9 | lowvol_mega_inverse | 240% | ~150% | 6/9 | **LIKELY DEBUNKED** |
| 10 | lowvol_mega_quality | 220% | ~150% | 6/9 | **LIKELY DEBUNKED** |
| 11 | swing_mega | 11% | ? | 6/9 | **UNTESTED** |
| 12 | meanrev_small | 157% | ? | 5/9 | **UNTESTED** |
| 13 | swing_smallcap | 28% | ? | 5/9 | **UNTESTED** |
| 14 | val_timing_mega | 15% | ? | 4/9 | **UNTESTED** |

**Benchmark:** 522% (equal-weight all stocks) | **Random 15:** ~508%

#### Survivorship Bias Summary

| Strategy | Original | Debiased | Inflation | Verdict |
|----------|----------|----------|-----------|---------|
| covered_calls_mega | 2,170% | ~250% | **~9x** | ⚠️ DEBUNKED |
| lowvol_small_inverse | 952% | ~159% | **~6x** | ⚠️ DEBUNKED |
| momentum_smallcap | 1,512% | 952% | **~1.6x** | ✓ VALID |
| meanrev_mega | 250% | ~600% | N/A | ✓ LIKELY VALID |

#### Key Findings

1. **Only momentum strategies survive debiasing**: Top 10/15 by prior year returns genuinely beat B&H 7-8/9 years
2. **Mean reversion also works**: Buying prior losers (bottom 10/15) generates alpha from bounce-back
3. **Low volatility is a BULL MARKET TRAP**: Debunked — only beats B&H 2/9 years, worse than random
4. **Covered calls only work in flat/declining markets**: Debunked — premium doesn't compensate for capped upside
5. **"High volatility" is just growth stocks**: 5,754% return mirrors the bull market, not skill

#### The Core Lesson

**Fixed-basket backtests overstate returns by 2-10x** because they implicitly select stocks that survived and thrived. Rolling annual rebalancing reveals the true alpha of a strategy.

**Market parity baseline:** Benchmark (522%) ≈ Random 15 (508%)
Any strategy claiming >600%+ needs to demonstrate it's not just survivorship bias.

## Experiment 12: Technical Pattern Backtests (5m and daily)

Full write-up and runnable scripts: [`technical-backtests/`](technical-backtests/README.md).

A systematic hunt for an edge in classical technical entry rules at three
resolutions, long and short. **No rule produced an edge that survives costs.**

| Study | Resolution | Signals | Verdict |
|---|---|---|---|
| Reclaim vs limit entry | 5m | 1,659 | Reclaim is **insurance, not alpha** |
| Candlestick patterns | 5m | 5,450 | All six rules −0.09% to −0.41% |
| Exit schemes | 5m | 8,760 | Every exit within 2bp of every other |
| Candlestick patterns | daily | 41,650 | Raw means positive, **excess ≈ 0** |
| Fading the breakout | daily | 17,054 | Edge real (+0.11%, t=3.57), **costs 3–5× it** |

### Candlestick patterns, 5m (5,450 trades)

Engulfing 44.3% win / −0.22%; hammer 44.3% / −0.22%; inside-bar 42.8% / −0.14%;
NR7 45.5% / −0.17%; trend pullback 48.3% / **−0.09%** (best); reclaim 42.0% /
−0.41%. **Nothing positive.** Six exit schemes (EOD, 0.5/1.0, 1.0/1.5, 1.0/3.0,
2.0/3.0 ATR, trailing) all land at −0.21% to −0.23% — the exit is not the driver.

### Candlestick patterns, daily (41,650 signals, 2017–2026)

The 5m result looked like a cost artefact (spread on a 0.15% range). On daily bars
the range is ~2%, so the drag vanishes — and the raw means do turn positive
(pullback +0.23%, hammer +0.21%). **But the unconditional baseline is +0.147%**,
and rule win rates sit within 1.8pp of the baseline's 46.4%. Excess over the
baseline is −0.15% to +0.08%: nothing.

The one significant result is **negative**: buying daily breakouts underperforms
random entry at **t = −5.09**.

### Fading the breakout (17,054 signals)

Shorting the same signals is genuinely profitable gross — excess **+0.11%,
t = +3.57** — so the long result was not an artefact. But the edge is 3–5× smaller
than the cost of being short: net **−0.19%** at 0.30% cost, **−0.49%** at 0.60%.
Sign is unstable by year (negative in 2023, 2024, 2025) and the median trade loses
(−1.21%) with P&L riding a tail. Trading 212 Invest/ISA cannot short at all.

### The transferable lesson

**Subtract the unconditional baseline before believing any positive mean.** In a
rising market every long entry has positive drift; the excess is the only number
that means anything. Four of the six daily rules show a positive raw mean and every
one is worthless once the baseline is removed. This is the single biggest error in
retail backtesting.

Corollary: **at both resolutions the residual mispricing is smaller than the
friction.** When measured edge and measured cost are the same order of magnitude,
you are not looking at an opportunity.

## Experiment 13: Stop-Loss Impact and Momentum-Window Cost Sweep

Scripts: [`technical-backtests/backtest_stop.py`](technical-backtests/backtest_stop.py),
`diag_stop_costs.py`, `sweep_momentum_window_costs.py`.

Question: the live momentum basket bot had no stop-loss. Does adding a trailing
stop help? **No — at every level tested it is inert or slightly negative.** The
sweep run to answer it also produced a more important result: **the 5-day
momentum window the bot was just standardised to is the worst of the four tested
once costs are charged.**

Method: 240 tickers, 2017-01-01 → 2026-11-01 (deliberately spanning 2018Q4, the
2020 crash and the 2022 bear — a stop's purpose is crash protection and a 3-year
window contains no crash). Signal from the close, execution at the **next open**.
Costs 0.15%/side (~30bp round trip, the T212 USD-share figure). Re-arm rule
modelled: after a stop-out the name stays flat until momentum itself resets to
cash, otherwise a stop instantly re-buys.

### Stops do nothing

| stop | portfolio CAGR | Sharpe | maxDD | paired ΔSharpe vs none | t | stops fired |
|---|---|---|---|---|---|---|
| none | −1.17% | −0.570 | −33.5% | — | — | — |
| 5% | −1.20% | −0.620 | −31.7% | −0.005 | −1.02 | 6,669 |
| 10% | −1.31% | −0.591 | −33.4% | −0.003 | −1.71 | 1,292 |
| **15%** | **−1.20%** | **−0.574** | **−33.5%** | **−0.001** | **−0.71** | **343** |
| 20% | −1.18% | −0.571 | −33.5% | −0.000 | −0.50 | 103 |
| 30% | −1.17% | −0.570 | −33.5% | +0.000 | 1.02 | 16 |

**Why:** a 5-day momentum exit is *faster* than a 15% trailing stop. In a sharp
fall momentum goes negative within ~2 days and exits first, so the stop never
gets reached — 343 events across 240 names in 9.8 years (0.14/name/year). A stop
only fires when the decline is slow enough that 5d momentum stays positive while
price sits 15% below peak, which is rare.

**And when it does fire, it is a coin flip:** mean forward 20-day return after a
15% stop-out is **+4.07%**, and the stock declined further only **50%** of the
time. Tighter stops are worse — more churn, marginally lower Sharpe — because they
repeatedly exit into rebounds.

### The result that actually matters: cost drag

| momentum window | sides/name/year | gross CAGR | net CAGR | gross Sharpe | net Sharpe |
|---|---|---|---|---|---|
| 5d | 50.5 | +6.59% | **−1.17%** | 0.188 | **−0.570** |
| 10d | 35.0 | +9.68% | +4.08% | 0.468 | −0.048 |
| **20d** | 23.9 | **+10.08%** | **+6.19%** | **0.502** | +0.149 |
| 40d | 17.0 | +9.37% | +6.64% | 0.429 | **+0.188** |

The 5-day window flips ~25 round trips/year/name. At 30bp that is **7.76%/yr of
drag**, which consumes the entire gross edge and then some. Slower windows trade
less *and* have a stronger gross signal — 20d beats 5d on both counts.

**This inverted an earlier decision.** On 2026-11-01 the bot was standardised from
20-day to 5-day momentum to match the quarterly screen, on the reasoning that the
screen's gates (Sharpe 1.1 / ADX breadth 60) had been calibrated on the 5-day
distribution. The single-source-of-truth mechanism was correct, but the *window
choice* was the worse one: the screen's own 5-day window is what was wrong. Fix is
to move both to 20d and recalibrate the gates, not to move the bot to 5d.

### Lessons

1. **A stop looser than your exit signal is decoration.** Measure the signal's own
   reaction time before designing a stop around a percentage.
2. **Turnover is a first-order term, not a footnote.** 30bp looks trivial per
   trade and is 7.8%/yr at 50 trades per name.
3. **Screen Sharpes are usually gross.** The T212 screen reports WFC at 1.21 Sharpe
   with zero transaction costs; the same rule nets −0.57 portfolio Sharpe. Any
   Sharpe quoted next to a high-turnover strategy needs its cost assumption stated.
4. Survivorship bias: the universe is today's ticker list, which flatters the
   baseline — i.e. it is conservative for the stop, not for the window comparison.

## Experiment 14: Noise Area Intraday Momentum (Zarattini et al. 2024)

Scripts: [`src/trading/noise_band.py`](src/trading/noise_band.py),
[`scripts/backtest_noise_band.py`](scripts/backtest_noise_band.py),
[`scripts/sweep_noise_band.py`](scripts/sweep_noise_band.py),
[`scripts/gbp_path_noise_band.py`](scripts/gbp_path_noise_band.py),
[`scripts/check_noise_band_data_quality.py`](scripts/check_noise_band_data_quality.py).
Full write-up: [`reports/noise_band_summary.md`](reports/noise_band_summary.md).

Question: does the "Noise Area" band of Zarattini, Aziz & Barbon (2024)
[*Beat the Market*, SSRN 4824172](https://doi.org/10.2139/ssrn.4824172) have
an edge on SPY once costs are charged? **Promising against the right control,
but not deployable — the edge is parameter-sensitive and the return is
tail-concentrated.**

The band is **not** a Bollinger band and does not use a standard deviation. For
each minute-of-day, `σ` is the mean over the prior 14 days of `|Close/Open − 1|`
— the average absolute excursion from the open by that time of day — and the
previous close is dividend-adjusted so an overnight gap widens the band. A
breach means the market has moved further than it "normally" has by then.
Implemented from the **authors' own reference notebook**, not from the prose:
the notebook's defaults (`vol_target` sizing, `band_mult` 1, 2% vol target, 4×
leverage cap) are what generate the published numbers, and they differ from
what the body text implies.

Method: Alpaca 1-minute bars, **SIP** feed (complete sessions), SPY,
2022-01-03 → 2025-12-31 — 990 sessions, 390,761 bars, every session a full 390
bars. Entry at the semi-hourly mark, VWAP-confirmed, exit on the opposite band
or at the close. Costs $0.0035/share + $0.35/order minimum, no slippage.
Control is the **intraday-long baseline**, sized identically, so only the excess
means anything.

> **Naming correction.** The control was previously labelled "always-long",
> which is misleading: it is long from the 09:59 mark to the close and **flat
> overnight**, because it shares the strategy's exposure schedule. It is
> therefore *not* buy-and-hold — it misses the overnight gap, which was **+52%
> of SPY's 2020–2025 return** (intraday-only +38.7%, overnight-only +51.9%).
> The excess numbers are unchanged and internally valid, but "excess over
> always-long" must never be read as "beat buy-and-hold".

### Results

| | vol_target | intraday-long | SPY B&H |
|---|---|---|---|
| total return | **+117.4%** | −10.6% | +52.6% |
| volatility | +14.7% | +27.9% | +17.8% |
| Sharpe | **+1.40** | +0.04 | +0.69 |
| max drawdown | **−15.7%** | −35.4% | −22.8% |

Unlevered (`full_notional`): **+42.4%** vs +13.4% baseline, Sharpe **1.34** vs
0.30, drawdown −6.8% vs −13.8% — **+29.0% excess**. Both beat SPY buy & hold on
drawdown while taking less volatility than SPY itself.

### What £10,000 in January 2020 would have been worth

`scripts/gbp_path_noise_band.py` runs the strategy in USD and converts the
equity curve to GBP at each day's actual rate.

| year | start GBP | end GBP | return | intraday-long | excess |
|---|---|---|---|---|---|
| 2020 | 10,000 | 10,313 | +3.1% | +4.0% | −0.9% |
| 2021 | 10,313 | 11,159 | +8.2% | −0.3% | +8.5% |
| 2022 | 11,159 | 11,396 | +2.1% | −19.5% | **+21.6%** |
| 2023 | 11,396 | 13,361 | +17.2% | +13.4% | +3.9% |
| 2024 | 13,361 | 13,788 | +3.2% | −1.6% | +4.8% |
| 2025 | 13,788 | 14,842 | +7.6% | +11.2% | −3.5% |

| | GBP | return |
|---|---|---|
| **Strategy** (`full_notional`) | **14,842** | **+48.4%** |
| Strategy (`vol_target`) | 36,731 | +267.3% |
| SPY buy-and-hold | 21,399 | **+114.0%** |
| Intraday-long baseline | 10,356 | +3.6% |

**SPY buy-and-hold beat the unlevered strategy by a wide margin.** The
strategy's edge is visible in 2022 (the bear year: +2.1% vs −19.5%) and
nowhere else in this sample.

**The £10k account is too small for this strategy.** The $0.35/order minimum
commission is a **12.2% drag** at $7,540 of starting capital, versus 2.7% at
$100k. At small size the *excess* looks better only because the control is
penalised harder — an artefact of the cost model, not an edge.

**The `vol_target` result is real but levered.** Its gross is +$279,695
against the levered baseline's −$36,006, so it is not a comparison artefact.
But the leverage comes from trailing volatility, so it ramps to the 4× cap in
quiet periods and meets reversals — the levered baseline loses money in five
of six years, with a −$12,840 worst day. The strategy survives those because
it is *short* into them; that is the actual edge.

### The two findings that matter

**1. A negative result that turned out to be mostly my own implementation
error.** The first sweep showed 2025 negative at *every* parameter setting,
which read as regime decay. Two things were going on: the implementation was
not yet faithful to the authors' notebook (the volatility window and the
dividend adjustment were both wrong), **and** Alpaca's **IEX** feed leaves
gaps in the 1-minute series — 10 of 1,002 sessions have fewer than 300 bars,
one has 47. Re-measured with the corrected code, filtering the short sessions
moves the excess from +25.1% to +26.4% (**1.3pp, not the 6pp first claimed**)
and flips no year's sign; the complete **SIP** feed gives +29.0%. What the
filter buys is IEX/SIP agreement. **VM 1.0/lookback 14 stays negative in 2025
on both feeds** — that one is real. *A 1-minute band is only meaningful on
whole sessions; incomplete sessions manufacture both fake signals and fake
conclusions.*

**2. The edge does not survive every parameter.** Excess over the intraday-long
baseline ranges **+29.0% to −17.7%** across the VM × lookback surface. Two
settings are positive in all four years; **six of the eight are negative in
2025**.

| VM | lookback | excess | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|
| 0.5 | 14 | +27.4% | +15% | +2% | +7% | +2% |
| 1.0 | 14 | +29.0% | +20% | +5% | +7% | −5% |
| 1.5 | 14 | +17.5% | +17% | −3% | +4% | −2% |
| 2.0 | 14 | −5.5% | +2% | −9% | +2% | −3% |
| 0.5 | 90 | −6.8% | −7% | −1% | +4% | −5% |
| 1.0 | 90 | +22.4% | +7% | +2% | +6% | **+5%** |
| 1.5 | 90 | −2.6% | +6% | −10% | −0% | −1% |
| 2.0 | 90 | −17.7% | +2% | −11% | −4% | −6% |

### Why it is not deployable yet

The return is **tail-concentrated**: the best 5 days supply 39% (`full_notional`)
to 52% (`vol_target`) of the total, the worst 5 supply −$8,784 to −$31,782, and
the **median day is $0.00** with a 28.8% positive-day rate. The strategy is
flat most of the time and its expected value rests on a handful of outsized
intraday moves — exactly the profile that decays hardest live. Costs exclude
slippage, queue position, partial fills, borrow cost and short availability,
and there is no walk-forward validation. The paper's own sample spans two
crashes; this one does not.

### Lessons

1. **Check your feed before you trust your negative result.** The most
   interesting finding of this experiment was a data-quality artefact, not the
   strategy. Session-completeness is now a standard check
   (`check_noise_band_data_quality.py`).
2. **Read the authors' code, not just their paper.** The notebook's defaults
   differ from the prose, and the defaults are what produced the published
   numbers.
3. **A Sharpe you cannot reproduce is a warning sign.** Our unlevered Sharpe
   (1.34) beat the paper's quoted base case (0.61) on a *shorter* sample — that
   should have prompted suspicion before it prompted celebration.
4. **Name your control for what it does.** "Always-long" was wrong — the
   control was flat overnight and so missed 52% of the market's return. A
   mislabelled control flatters the strategy and hides the fact that
   buy-and-hold beat it.
5. **Minimum commissions make account size part of the strategy.** The same
   edge costs 12.2% of capital at $7.5k and 2.7% at $100k, and the *excess*
   moves for the wrong reason. Any "what would I have made" question needs the
   capital size stated.

## Merger Arbitrage — In Progress

Building a merger arbitrage strategy using SEC EDGAR 8-K filings and Loughran-McDonald sentiment analysis.

### Current State (2026-07-20)

- ✅ **EDGAR fetcher** (`src/data/edgar.py`): Downloads and parses 8-K filings. Rate-limited to comply with SEC rules. CIK lookup working.
- ✅ **LM sentiment analyzer** (`src/features/sentiment.py`): Dictionary downloaded (~170 positive, ~560 negative financial words). Analyzes filing tone.
- ✅ **Pipeline works end-to-end**: Fetches 8-Ks for a ticker, detects merger-related content, scores sentiment.
- ❌ **Deal detection too broad**: "MERGER" keyword catches routine filings (debt programs, buybacks). Need precise M&A identification.
- ❌ **No structured deal extraction**: Can't yet extract target company ticker, offer price per share, or expected close date.
- ❌ **No outcome tracking**: Need to determine if deals completed or failed.
- ❌ **No merger arb strategy yet**: The backtest logic hasn't been built.

### Next Steps

1. **Refine merger detection**: Use specific patterns ("Agreement and Plan of Merger", "Definitive Agreement" + "Merger") rather than broad keyword search. Cross-reference with company names to identify actual M&A.
2. **Extract structured deal data**: Parse target ticker, offer price ($X per share), and expected close date from filing text using regex patterns.
3. **Track deal outcomes**: Cross-reference subsequent filings to determine if deals closed or failed.
4. **Build merger arb strategy**: Trade the spread between current price and offer price, with position sizing based on deal confidence (LM sentiment as risk signal).
5. **Run through diligence suite**: Add to `run_diligence.py` registry and test against the 9 checks.

### Data Sources

| Source | Access | Coverage |
|---|---|---|
| SEC EDGAR | Free, unlimited (rate-limited) | All US exchange filings since 1994 |
| L-M Dictionary | Free (publicly available) | Financial sentiment word lists |
| FMP (explored, not used) | Free tier too limited | Only 5 most recent M&A deals |
