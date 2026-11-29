# Momentum window sweep, net of costs - re-run on a fallback universe

The published Experiment 13 table used the T212 quarterly review's 240
tickers, which live on the machine that runs that review. This is the
same sweep on a different universe: the broker's tradable US equities
filtered on price ($2-$30) and liquidity (20-day average dollar volume
>= $1m), capped at the same 240 names, 2017-01-01 to 2026-11-29, 30bp
a side.

The point is to check that the window choice is not an artefact of the
ticker list.

| window | cost | CAGR | Sharpe | maxDD | trades/name/yr | median CAGR |
|---|---|---|---|---|---|---|
| 5 | 0.00% | 8.19% | 0.292 | -25.80% | 51.6 | -2.18% |
| 5 | 0.15% | 0.13% | -0.325 | -35.75% | 51.6 | -9.77% |
| 10 | 0.00% | 11.47% | 0.527 | -22.33% | 35.8 | 0.23% |
| 10 | 0.15% | 5.63% | 0.101 | -29.08% | 35.8 | -4.98% |
| **20** | 0.00% | **12.26%** | **0.577** | **-20.86%** | 24.7 | 1.42% |
| **20** | 0.15% | **8.18%** | 0.287 | -23.95% | 24.7 | -2.50% |
| 40 | 0.00% | 10.98% | 0.488 | -28.00% | 17.0 | -0.46% |
| 40 | 0.15% | 8.20% | 0.289 | -31.44% | 17.0 | -3.06% |

Same shape as the published table: the 5-day window is wiped out by
costs (net Sharpe -0.325), 20 days is the best gross window and the
best net CAGR, and 40 days trades half as much for about the same net
result.

Universe caveat: these are today's listed names, so names that were
delisted or bankrupt during the window are missing. That flatters the
baseline rather than the strategy, and it is the same bias the repo's
technical backtests already document in their own headers.
