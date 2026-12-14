# Kronos gold backtest (walk-forward)

- Points: 70, from 2024-10-01 12:00:00 to 2026-04-14 00:00:00 (UTC)
- Data: Yahoo GC=F; 30 paths per forecast, T=1.0, top_p=0.9

## Forecast quality

| TF | Calls (non-neutral) | Hit rate | Always-up hit rate | Momentum hit rate | P10-P90 coverage | Median error vs no-change |
|---|---|---|---|---|---|---|
| 4H | 64 / 70 | 39% | 63% | 54% | 34% | 2.13x ($128 vs $60) |
| 1H | 63 / 70 | 44% | 53% | 61% | 34% | 1.57x ($71 vs $45) |

## Alignment trade (4H and 1H agree)

- Signals: 10 of 70 points (1 long, 9 short)
- Win rate: 40%
- Average result: $1.61 per trade, +1.83 R
- Total: $16.08 per 1 oz, before spread and slippage
- Exits: {'stop': 6, 'target': 4}

Reading it: a hit rate that doesn't clearly beat the baselines, or coverage far from 80%, means the forecast adds little. Small samples are noisy: treat fewer than ~50 trades as anecdotal.

_Backtest of model output, not financial advice._
