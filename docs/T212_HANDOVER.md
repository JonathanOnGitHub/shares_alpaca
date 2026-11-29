# Handover: the 5-day window, and the gates that go with it

For whoever runs the T212 quarterly review. Two changes, and the
evidence for both.

## 1. The bot's momentum window: 5 days -> 20 days

`MOMENTUM_DAYS` in `technical-backtests/backtest_stop.py` is now 20, and
the sweep script uses it. That is the change the repo's own Experiment 13
asked for:

> *"Fix is to move both to 20d and recalibrate the gates, not to move the
> bot to 5d."*

## 2. The screen's gates have to be re-derived

The screen's gates (Sharpe 1.1 / ADX breadth 60) were calibrated on the
**5-day distribution**. They are thresholds on a distribution, so moving
the window moves what they mean - the same numbers do not select the
same names.

They also have to be re-derived **net of costs**, because the screen's
quoted Sharpe is gross. The repo's own lesson:

> *"Screen Sharpes are usually gross. The T212 screen reports WFC at 1.21
> Sharpe with zero transaction costs; the same rule nets -0.57 portfolio
> Sharpe."*

So a gate calibrated on a gross Sharpe of 1.1 is a gate on a rule that
loses money once the broker takes its cut.

## The evidence

**Published (Experiment 13, the T212 universe, 240 names, 2017-2026):**

| window | gross CAGR | net CAGR | gross Sharpe | net Sharpe | trades/name/yr |
|---|---|---|---|---|---|
| 5d | +6.59% | **-1.17%** | 0.188 | **-0.570** | 50.5 |
| 10d | +9.68% | +4.08% | 0.468 | -0.048 | 35.0 |
| **20d** | **+10.08%** | **+6.19%** | **0.502** | **+0.149** | 23.9 |
| 40d | +9.37% | +6.64% | 0.429 | **+0.188** | 17.0 |

**Re-run here, on a different universe** (the broker's tradable US
equities filtered on price and liquidity - 240 names, 2017-01-01 to
2026-11-29), to check the conclusion is not an artefact of the ticker
list:

| window | gross CAGR | net CAGR | gross Sharpe | net Sharpe | trades/name/yr |
|---|---|---|---|---|---|
| 5d | +8.19% | **+0.13%** | 0.292 | **-0.325** | 51.6 |
| 10d | +11.47% | +5.63% | 0.527 | +0.101 | 35.8 |
| **20d** | **+12.26%** | **+8.18%** | **0.577** | **+0.287** | 24.7 |
| 40d | +10.98% | +8.20% | 0.488 | +0.289 | 17.0 |

Same shape on a different universe: the 5-day window is wiped out by
costs, 20 days is the best gross window, and 40 days is a hair better
net but trades half as much.

**Why the 5-day window dies:** it flips ~25 round trips a year a name.
At 30bp a side that is ~7.8%/yr of drag, which consumes the entire
gross edge and then some. Slower windows trade less *and* have the
stronger signal.

## What is NOT changing

The stops. Experiment 13 found them inert or slightly negative at every
level tested (5%, 10%, 15%, 20%, 30%), and that a 15% stop-out is
followed by a **+4.07%** mean forward 20-day return - the stock fell
further only half the time. A stop looser than the exit signal is
decoration.

## How to re-derive the gates

Run the screen's own rule at 20 days, net of 30bp a side, and take the
thresholds from that distribution rather than the 5-day one. The
quantity to match is the screen's *net* Sharpe, not its gross 1.21.
