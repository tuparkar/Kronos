# Kronos gold backtest (walk-forward)

- Points: 100, from 2024-10-01 12:00:00 to 2026-12-10 08:00:00 (UTC)
- Data: Yahoo GC=F; 30 paths per forecast, T=1.0, top_p=0.9

## Forecast quality

| TF | Calls (non-neutral) | Hit rate | Always-up hit rate | Momentum hit rate | P10-P90 coverage | Median error vs no-change |
|---|---|---|---|---|---|---|
| 4H | 93 / 100 | 41% | 55% | 56% | 36% | 2.06x ($132 vs $64) |
| 1H | 91 / 100 | 46% | 51% | 54% | 32% | 1.65x ($78 vs $47) |

## Alignment trade (4H and 1H agree)

- Signals: 15 of 100 points (3 long, 12 short)
- Win rate: 40%
- Average result: $1.52 per trade, +1.17 R
- Total: $22.82 per 1 oz, before spread and slippage
- Exits: {'stop': 9, 'target': 6}

Reading it: a hit rate that doesn't clearly beat the baselines, or coverage far from 80%, means the forecast adds little. Small samples are noisy: treat fewer than ~50 trades as anecdotal.

_Backtest of model output, not financial advice._
