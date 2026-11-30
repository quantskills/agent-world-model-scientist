# Source Boundary, Data Contract & Risk Disclosures

## 1. Data Sources

Primary live data source: **PandaData Python SDK (`panda_data >= 1.0.5`)**.

| Market Domain | PandaData API | Representative Symbols | Usage |
|---|---|---|---|
| China A-Share Indices | `panda_data.get_index_daily` | `000300.SH`, `000852.SH`, `000922.SH`, `399006.SZ` | Core A-share targets & domestic style/breadth/turnover causal nodes |
| China Domestic ETFs | `panda_data.get_fund_daily` (auto-chunked <= 1 yr/request) | `511260.SH` (10Y CGB ETF), `510300.SH`, `512100.SH`, `510880.SH`, `518880.SH` | Domestic risk-free rate/bond proxy & tradable ETF verification |
| China Commodity Futures (Post-Adjusted Dominant) | `panda_data.get_future_daily_post(method="close_pcs")` | `AU` (Gold), `CU` (Copper), `SC` (Crude Oil), `RB` (Rebar), `I` (Iron Ore), `AG` (Silver) | Global/domestic commodity targets & inflation/growth/safe-haven causal nodes |
| US Equities & Global Macro ETFs | `panda_data.get_us_etf_daily` | `SPY`, `QQQ`, `IWM`, `TLT`, `UUP`, `GLD`, `USO`, `FXI` | Global liquidity, US rates, USD strength, risk appetite & overnight China proxy |
| US Equity Indices | `panda_data.get_us_index_daily` | `SPX`, `NDX`, `DJI` | Cross-check & benchmark series |

## 2. Cross-Timezone Alignment (Zero Lookahead Guarantee)

Predicting China trading day $T$ return $r_{i, T} = \frac{P_{i, T}}{P_{i, T-1}} - 1$ (or next-open-to-close / close-to-close shifted execution):

- **US Market Nodes**: Strictly aligned via `merge_asof(..., direction="backward", allow_exact_matches=False)`. Only US sessions with date $d_{\text{US}} < T$ are visible before China market open on day $T$.
- **China Equity & Commodity Nodes**: Strictly lagged by at least 1 trading day ($t \le T-1$) before predicting return on day $T$.
- **Rolling Statistics & Normalization**: All rolling means, standard deviations, volatility percentiles, and Z-scores are computed purely causally using past observations up to $T-1$.

## 3. Execution & Cost Assumptions (Shadow Portfolio)

- **Signal-to-Fill**: Position weight $w_{i, T}$ is computed strictly from information available before day $T$ and earns day $T$ return $r_{i, T}$ (with an optional extra 1-day execution delay flag `--extra-delay` for conservative sensitivity stress tests).
- **Transaction Costs**: Explicit one-way proportional cost (default `10 bps = 0.0010` per unit turnover, configurable) deducted on every weight change $|w_{i,T} - w_{i,T-1}|$.
- **Position Bounds**: Single-asset gross weight capped at `0.50`, portfolio gross leverage capped at `1.00` (long-only or long-short configurable; default allows controlled long/defensive allocation with cash buffer during high epistemic surprise).

## 4. Known Limitations & Research-Only Disclaimer

1. **Statistical Causality vs. Interventional Causality**: Observational financial time series cannot establish randomized interventional causality. The "causal edges" in this agent represent *falsifiable predictive structural hypotheses* disciplined by lag ordering, partial correlation, out-of-sample surprise reduction, and MDL complexity penalties.
2. **Liquidity & Tradability**: Index and continuous post-adjusted futures returns approximate tradable ETFs/futures; live production requires contract-roll execution checks, margin constraints, and exchange limit-up/limit-down handling.
3. **No Investment Advice**: This software and its generated reports are strictly for quantitative research, methodology exploration, and educational use. Past shadow-replay performance does not guarantee future results.
