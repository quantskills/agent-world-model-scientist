# Daily Market World Model Scientist Briefing (2026-11-26)

- **Data Source**: `pandadata (cached)`
- **Active Theory Version**: `v36` (Active Edges: `10`, Falsified Archive: `24`)
- **Volatility Regime**: `high_vol` | **Epistemic Humility Throttle**: `89.81%`
- **Latest Composite Surprise**: `0.7171` (EMA: `0.8545`)

## Falsifiable Forecasts & Epistemic Weights

| Target | Pred Mean | Pred Std | Epistemic Std | P(Up) | Target Weight | Top Driving Causal Edges |
|---|---:|---:|---:|---:|---:|---|
| **CSI300** | -0.260% | 0.92% | 0.148% | 38.8% | 2.2% | `us_qqq_ret1`(all): -0.03% |
| **CSI1000** | -0.246% | 2.59% | 0.437% | 46.2% | 1.7% | `us_fxi_gap`(high_vol): +0.13%, `us_qqq_ret1`(neg_only): -0.07% |
| **DIVIDEND** | -0.063% | 0.76% | 0.129% | 46.7% | 2.3% | — |
| **GOLD** | -0.389% | 2.43% | 0.681% | 43.7% | 3.4% | `cmd_ferrous_pulse`(high_vol): -0.16%, `us_tlt_ret5`(all): +0.08% |
| **COPPER** | -0.095% | 1.49% | 0.199% | 47.4% | 3.0% | `us_qqq_ret1`(neg_only): -0.09%, `us_qqq_mom5`(high_vol): -0.03% |
| **US_QQQ** | -0.070% | 2.86% | 0.701% | 49.0% | 2.4% | `cmd_gold_mom10`(high_vol): +0.17%, `us_fxi_gap`(neg_only): -0.00% |

## Recent Theory Evolutions (RSI Audit)

- **2026-06-01** (`v31 -> v32`, `PRUNE_FALSIFIED_EDGE`): Falsified & pruned `cn_defense_spread` -> `DIVIDEND` (rolling_credit=-0.001) | OOS Surprise: `0.772 -> 0.754`
- **2026-06-11** (`v32 -> v33`, `ADD_CAUSAL_EDGE`): Discovered new edge `us_fxi_gap` (lag=2, gate=neg_only, |t|=3.52) -> `US_QQQ` | OOS Surprise: `0.739 -> 0.721`
- **2026-08-31** (`v33 -> v34`, `ADD_CAUSAL_EDGE`): Discovered new edge `cmd_gold_mom10` (lag=0, gate=low_vol, |t|=2.31) -> `GOLD` | OOS Surprise: `0.663 -> 0.655`
- **2026-11-05** (`v34 -> v35`, `PRUNE_FALSIFIED_EDGE`): Falsified & pruned `cmd_gold_mom10` -> `GOLD` (rolling_credit=-0.024) | OOS Surprise: `0.640 -> 0.632`
- **2026-11-18** (`v35 -> v36`, `ADD_CAUSAL_EDGE`): Discovered new edge `us_qqq_ret1` (lag=0, gate=neg_only, |t|=4.00) -> `COPPER` | OOS Surprise: `0.614 -> 0.570`

> **Research-Only Notice**: Generated strictly for quantitative research and causal hypothesis auditing. Not investment advice.
