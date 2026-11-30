# Market Causal World Model Scientist — Scientific Replay Report

> **Evaluation Window**: `2023-06-20` to `2025-02-24` (440 strictly out-of-sample trading days)  
> **Data Source**: `synthetic_regime_shift` (US Equities + Commodities + China A-Shares, zero-lookahead timezone aligned)  
> **Final Theory Version**: `v16` (15 Truth-Court-approved structural reconstructions)

## 1. Scientific Verdict: RSI World Model vs. Static Prior vs. Equal-Weight Benchmark

| Strategy / Model | Total Return | CAGR | Annual Vol | Sharpe | Sortino | Max Drawdown | Calmar | Avg Gross | Avg Daily Turnover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RSI World Model Scientist** | **+35.74%** | **+19.12%** | 4.98% | **3.54** | 4.52 | **-2.19%** | 8.72 | 47.3% | 21.94% |
| Static Prior World Model (No RSI) | +7.94% | +4.48% | 4.24% | 1.05 | 1.19 | -10.11% | 0.44 | 40.2% | 22.50% |
| Equal-Weight Cross-Market Benchmark | -6.88% | -4.00% | 7.25% | -0.53 | -0.51 | -12.61% | -0.32 | 100.0% | 0.23% |

## 2. Falsification & Prediction Surprise Audit

| Metric | RSI Scientist | Static Prior | Improvement |
|---|---:|---:|---:|
| Mean Composite Surprise (Lower is Better) | `0.7151` | `0.7595` | `+5.85%` |
| Mean Directional NLL (Log-Loss) | `0.6541` | `0.6927` | `+0.0386` |
| Mean Brier Score | `0.2320` | `0.2494` | `+0.0174` |
| Mean Directional Hit Rate | `58.60%` | `54.62%` | `+3.98 pp` |

### Per-Target Surprise & Structural Turnover

| Target Asset | RSI Mean Surprise | Static Mean Surprise | Surprise Delta | Active Edges | Falsified Archive |
|---|---:|---:|---:|---:|---:|
| **CSI300** | 0.6999 | 0.7733 | +9.49% | 2 | 2 |
| **CSI1000** | 0.7225 | 0.7564 | +4.48% | 1 | 1 |
| **DIVIDEND** | 0.7411 | 0.7476 | +0.88% | 1 | 1 |
| **GOLD** | 0.7187 | 0.7671 | +6.31% | 2 | 2 |
| **COPPER** | 0.6901 | 0.7600 | +9.20% | 1 | 2 |
| **US_QQQ** | 0.7183 | 0.7525 | +4.55% | 1 | 2 |

## 3. Surviving Active Causal Graph (`v16`)

| Target | Source Node (Domain) | Lag | Regime Gate | Posterior Weight | Cumulative Credit | Born | Status |
|---|---|---:|---|---:|---:|---:|---|
| **COPPER** | `cmd_ag_au_ratio` (Commodity) | 0 | `all` | +0.744% | +49.87 | v13 (2024-10-04) | `active` |
| **CSI1000** | `cn_size_spread` (CN) | 0 | `high_vol` | +0.662% | +0.00 | v8 (2024-06-11) | `active` |
| **CSI300** | `cmd_copper_gold` (Commodity) | 0 | `all` | +0.673% | +23.76 | v15 (2024-12-19) | `active` |
| **CSI300** | `cmd_copper_gold` (Commodity) | 0 | `high_vol` | +0.143% | +0.00 | v9 (2024-06-25) | `active` |
| **DIVIDEND** | `cn_bond_bid` (CN) | 0 | `pos_only` | +0.108% | -3.38 | v10 (2024-06-26) | `active` |
| **GOLD** | `cmd_crude_shock` (Commodity) | 0 | `all` | +0.506% | +7.49 | v16 (2024-12-25) | `active` |
| **GOLD** | `cmd_crude_shock` (Commodity) | 0 | `high_vol` | +0.076% | +0.00 | v12 (2024-07-18) | `active` |
| **US_QQQ** | `us_qqq_mom5` (US) | 0 | `all` | +0.607% | +21.45 | v14 (2024-11-29) | `active` |

## 4. Falsified Hypotheses Graveyard (10 Pruned Edges)

| Target | Falsified Source | Gate | Born -> Falsified | Cumulative Credit | Rationale |
|---|---|---|---|---:|---|
| CSI300 | ~~`us_qqq_ret1`~~ | `all` | v1 → v4 (2024-03-20) | +58.78 | Overnight US tech risk appetite spills over to China large caps |
| CSI300 | ~~`us_fxi_gap`~~ | `all` | v1 → v9 (2024-06-25) | +27.96 | Offshore China ETF gap leads onshore A-share open/close |
| CSI1000 | ~~`cn_turnover_z`~~ | `all` | v1 → v3 (2024-03-13) | +53.02 | Domestic turnover surge fuels small-cap momentum |
| GOLD | ~~`us_uup_ret5`~~ | `all` | v1 → v12 (2024-07-18) | +19.85 | Stronger US dollar pressures gold |
| GOLD | ~~`us_tlt_ret5`~~ | `all` | v1 → v7 (2024-05-21) | +31.14 | Falling US long yields (rising TLT) support gold |
| COPPER | ~~`cmd_ferrous_pulse`~~ | `all` | v1 → v2 (2024-02-05) | +36.04 | China industrial ferrous demand co-moves with copper |
| DIVIDEND | ~~`cn_bond_bid`~~ | `all` | v1 → v10 (2024-06-26) | +26.62 | Falling China yields support high-dividend equities |
| US_QQQ | ~~`us_tlt_ret5`~~ | `all` | v1 → v6 (2024-04-16) | +40.72 | Long-duration US tech benefits from falling Treasury yields |
| COPPER | ~~`cmd_ferrous_pulse`~~ | `pos_only` | v2 → v5 (2024-03-26) | -2.20 | Regime-gated refinement of `cmd_ferrous_pulse` -> `COPPER` restricted to `pos_only` |
| US_QQQ | ~~`us_uup_ret5`~~ | `all` | v6 → v11 (2024-07-10) | -1.12 | Discovered via residual autopsy (US): us_uup_ret5 (lag=1, gate=all) exhibits negative causal signal (|t|=2.66) |

## 5. Truth Court Theory Reconstruction Ledger (15 Promotions)

| Date | Version | Target | Mutation | Trigger Surprise | OOS Surprise (Before→After) | OOS Sharpe (Before→After) | Summary |
|---|---|---|---|---:|---|---|---|
| 2024-02-05 | `v1→v2` | **COPPER** | `SPLIT_REGIME_GATE` | 0.979 | 0.697 → 0.688 | +2.41 → +2.68 | Refined `cmd_ferrous_pulse` -> `COPPER` from `all` to regime gate `pos_only` |
| 2024-03-13 | `v2→v3` | **CSI1000** | `PRUNE_FALSIFIED_EDGE` | 0.928 | 0.950 → 0.928 | -0.74 → +0.00 | Falsified & pruned `cn_turnover_z` -> `CSI1000` (rolling_credit=-0.215) |
| 2024-03-20 | `v3→v4` | **CSI300** | `PRUNE_FALSIFIED_EDGE` | 0.968 | 1.029 → 0.914 | +0.80 → +1.62 | Falsified & pruned `us_qqq_ret1` -> `CSI300` (rolling_credit=-0.191) |
| 2024-03-26 | `v4→v5` | **COPPER** | `PRUNE_FALSIFIED_EDGE` | 0.940 | 0.828 → 0.810 | -2.25 → +0.00 | Falsified & pruned `cmd_ferrous_pulse` -> `COPPER` (rolling_credit=-0.024) |
| 2024-04-16 | `v5→v6` | **US_QQQ** | `REPLACE_FALSIFIED_EDGE` | 0.932 | 0.897 → 0.823 | +2.15 → +3.58 | Replaced falsified `us_tlt_ret5` with `us_uup_ret5` (lag=1, gate=all, |t|=2.66) |
| 2024-05-21 | `v6→v7` | **GOLD** | `PRUNE_FALSIFIED_EDGE` | 0.913 | 0.952 → 0.872 | -0.50 → +0.84 | Falsified & pruned `us_tlt_ret5` -> `GOLD` (rolling_credit=-0.028) |
| 2024-06-11 | `v7→v8` | **CSI1000** | `ADD_CAUSAL_EDGE` | 0.946 | 0.803 → 0.753 | +0.00 → +2.93 | Discovered new edge `cn_size_spread` (lag=0, gate=high_vol, |t|=6.73) -> `CSI1000` |
| 2024-06-25 | `v8→v9` | **CSI300** | `REPLACE_FALSIFIED_EDGE` | 0.901 | 0.764 → 0.705 | -3.05 → +2.47 | Replaced falsified `us_fxi_gap` with `cmd_copper_gold` (lag=0, gate=high_vol, |t|=3.65) |
| 2024-06-26 | `v9→v10` | **DIVIDEND** | `SPLIT_REGIME_GATE` | 0.910 | 0.821 → 0.780 | -0.92 → +0.15 | Refined `cn_bond_bid` -> `DIVIDEND` from `all` to regime gate `pos_only` |
| 2024-07-10 | `v10→v11` | **US_QQQ** | `PRUNE_FALSIFIED_EDGE` | 0.911 | 0.837 → 0.828 | -0.78 → +1.56 | Falsified & pruned `us_uup_ret5` -> `US_QQQ` (rolling_credit=-0.023) |
| 2024-07-18 | `v11→v12` | **GOLD** | `REPLACE_FALSIFIED_EDGE` | 0.911 | 0.774 → 0.753 | -2.72 → +0.00 | Replaced falsified `us_uup_ret5` with `cmd_crude_shock` (lag=0, gate=high_vol, |t|=4.32) |
| 2024-10-04 | `v12→v13` | **COPPER** | `ADD_CAUSAL_EDGE` | 0.924 | 0.775 → 0.687 | +0.87 → +6.17 | Discovered new edge `cmd_ag_au_ratio` (lag=0, gate=all, |t|=4.68) -> `COPPER` |
| 2024-11-29 | `v13→v14` | **US_QQQ** | `ADD_CAUSAL_EDGE` | 0.980 | 0.769 → 0.645 | +1.97 → +5.74 | Discovered new edge `us_qqq_mom5` (lag=0, gate=all, |t|=5.54) -> `US_QQQ` |
| 2024-12-19 | `v14→v15` | **CSI300** | `ADD_CAUSAL_EDGE` | 0.911 | 0.682 → 0.604 | +0.00 → +4.14 | Discovered new edge `cmd_copper_gold` (lag=0, gate=all, |t|=5.90) -> `CSI300` |
| 2024-12-25 | `v15→v16` | **GOLD** | `ADD_CAUSAL_EDGE` | 0.910 | 0.804 → 0.733 | +0.00 → +1.74 | Discovered new edge `cmd_crude_shock` (lag=0, gate=all, |t|=5.31) -> `GOLD` |

---
> **Research & Risk Boundary**: All metrics include explicit one-way proportional transaction costs and strict pre-open cross-timezone alignment. Outputs represent falsifiable quantitative research artifacts, not investment advice.
