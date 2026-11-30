# Market Causal World Model Scientist — Scientific Replay Report

> **Evaluation Window**: `2022-08-17` to `2026-11-26` (1036 strictly out-of-sample trading days)  
> **Data Source**: `pandadata (cached)` (US Equities + Commodities + China A-Shares, zero-lookahead timezone aligned)  
> **Final Theory Version**: `v36` (35 Truth-Court-approved structural reconstructions)

## 1. Scientific Verdict: RSI World Model vs. Static Prior vs. Equal-Weight Benchmark

| Strategy / Model | Total Return | CAGR | Annual Vol | Sharpe | Sortino | Max Drawdown | Calmar | Avg Gross | Avg Daily Turnover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RSI World Model Scientist** | **+24.20%** | **+5.41%** | 4.88% | **1.11** | 1.09 | **-6.25%** | 0.87 | 42.8% | 12.01% |
| Static Prior World Model (No RSI) | +14.22% | +3.29% | 3.26% | 1.01 | 1.17 | -4.28% | 0.77 | 21.4% | 5.60% |
| Equal-Weight Cross-Market Benchmark | +30.97% | +6.78% | 12.23% | 0.60 | 0.56 | -20.55% | 0.33 | 100.0% | 0.10% |

## 2. Falsification & Prediction Surprise Audit

| Metric | RSI Scientist | Static Prior | Improvement |
|---|---:|---:|---:|
| Mean Composite Surprise (Lower is Better) | `0.7460` | `0.7486` | `+0.34%` |
| Mean Directional NLL (Log-Loss) | `0.6955` | `0.6954` | `-0.0001` |
| Mean Brier Score | `0.2509` | `0.2509` | `+0.0000` |
| Mean Directional Hit Rate | `52.33%` | `51.21%` | `+1.12 pp` |

### Per-Target Surprise & Structural Turnover

| Target Asset | RSI Mean Surprise | Static Mean Surprise | Surprise Delta | Active Edges | Falsified Archive |
|---|---:|---:|---:|---:|---:|
| **CSI300** | 0.7389 | 0.7435 | +0.62% | 1 | 2 |
| **CSI1000** | 0.7523 | 0.7458 | -0.86% | 3 | 5 |
| **DIVIDEND** | 0.7438 | 0.7406 | -0.44% | 0 | 3 |
| **GOLD** | 0.7411 | 0.7462 | +0.68% | 2 | 4 |
| **COPPER** | 0.7471 | 0.7674 | +2.64% | 2 | 6 |
| **US_QQQ** | 0.7528 | 0.7479 | -0.65% | 2 | 4 |

## 3. Surviving Active Causal Graph (`v36`)

| Target | Source Node (Domain) | Lag | Regime Gate | Posterior Weight | Cumulative Credit | Born | Status |
|---|---|---:|---|---:|---:|---:|---|
| **COPPER** | `us_qqq_ret1` (US) | 0 | `neg_only` | +0.380% | +1.77 | v36 (2026-11-18) | `probation` |
| **COPPER** | `us_qqq_mom5` (US) | 0 | `high_vol` | +0.025% | -1.27 | v29 (2026-01-06) | `active` |
| **CSI1000** | `us_qqq_ret1` (US) | 0 | `neg_only` | +0.332% | +4.04 | v31 (2026-03-23) | `active` |
| **CSI1000** | `cmd_oi_pressure` (Commodity) | 0 | `neg_only` | -0.313% | -2.26 | v7 (2023-06-26) | `active` |
| **CSI1000** | `us_fxi_gap` (US) | 0 | `high_vol` | +0.148% | +1.37 | v30 (2026-01-13) | `active` |
| **CSI300** | `us_qqq_ret1` (US) | 0 | `all` | +0.112% | +20.28 | v1 (2022-08-17) | `active` |
| **GOLD** | `us_tlt_ret5` (US) | 0 | `all` | +0.074% | -2.27 | v1 (2022-08-17) | `active` |
| **GOLD** | `cmd_ferrous_pulse` (Commodity) | 0 | `high_vol` | -0.034% | -0.72 | v4 (2023-02-06) | `active` |
| **US_QQQ** | `cmd_gold_mom10` (Commodity) | 2 | `high_vol` | -0.068% | -1.81 | v28 (2025-11-24) | `active` |
| **US_QQQ** | `us_fxi_gap` (US) | 2 | `neg_only` | -0.044% | -1.33 | v33 (2026-06-11) | `active` |

## 4. Falsified Hypotheses Graveyard (24 Pruned Edges)

| Target | Falsified Source | Gate | Born -> Falsified | Cumulative Credit | Rationale |
|---|---|---|---|---:|---|
| CSI300 | ~~`us_fxi_gap`~~ | `all` | v1 → v2 (2022-10-24) | -3.24 | Offshore China ETF gap leads onshore A-share open/close |
| CSI1000 | ~~`cn_turnover_z`~~ | `all` | v1 → v21 (2024-09-24) | -4.19 | Domestic turnover surge fuels small-cap momentum |
| GOLD | ~~`us_uup_ret5`~~ | `all` | v1 → v11 (2023-12-05) | +3.53 | Stronger US dollar pressures gold |
| COPPER | ~~`cmd_ferrous_pulse`~~ | `all` | v1 → v5 (2023-03-16) | -0.85 | China industrial ferrous demand co-moves with copper |
| DIVIDEND | ~~`cn_bond_bid`~~ | `all` | v1 → v9 (2023-09-04) | -1.92 | Falling China yields support high-dividend equities |
| US_QQQ | ~~`us_tlt_ret5`~~ | `all` | v1 → v3 (2022-11-10) | -0.78 | Long-duration US tech benefits from falling Treasury yields |
| US_QQQ | ~~`us_tlt_ret5`~~ | `neg_only` | v3 → v26 (2025-10-13) | -8.03 | Regime-gated refinement of `us_tlt_ret5` -> `US_QQQ` restricted to `neg_only` |
| COPPER | ~~`cmd_crude_shock`~~ | `low_vol` | v5 → v6 (2023-05-11) | -1.35 | Discovered via residual autopsy (Commodity): cmd_crude_shock (lag=0, gate=low_vol) exhibits negative causal signal (|t|=2.50) |
| COPPER | ~~`us_fxi_gap`~~ | `pos_only` | v6 → v23 (2025-03-24) | +15.00 | Discovered via residual autopsy (US): us_fxi_gap (lag=0, gate=pos_only) exhibits positive causal signal (|t|=2.55) |
| CSI1000 | ~~`us_qqq_ret1`~~ | `pos_only` | v8 → v14 (2024-02-19) | -2.19 | Discovered via residual autopsy (US): us_qqq_ret1 (lag=0, gate=pos_only) exhibits positive causal signal (|t|=2.59) |
| DIVIDEND | ~~`us_fxi_gap`~~ | `pos_only` | v9 → v19 (2024-07-10) | +2.38 | Discovered via residual autopsy (US): us_fxi_gap (lag=0, gate=pos_only) exhibits positive causal signal (|t|=3.15) |
| COPPER | ~~`us_qqq_ret1`~~ | `all` | v10 → v15 (2024-02-21) | +0.03 | Discovered via residual autopsy (US): us_qqq_ret1 (lag=0, gate=all) exhibits positive causal signal (|t|=3.19) |
| GOLD | ~~`us_uup_ret5`~~ | `pos_only` | v11 → v18 (2024-04-23) | -1.53 | Regime-gated refinement of `us_uup_ret5` -> `GOLD` restricted to `pos_only` |
| CSI300 | ~~`us_fxi_gap`~~ | `pos_only` | v12 → v20 (2024-07-11) | +0.41 | Discovered via residual autopsy (US): us_fxi_gap (lag=0, gate=pos_only) exhibits positive causal signal (|t|=4.02) |
| US_QQQ | ~~`cmd_oi_pressure`~~ | `pos_only` | v13 → v16 (2024-03-05) | -1.08 | Discovered via residual autopsy (Commodity): cmd_oi_pressure (lag=0, gate=pos_only) exhibits positive causal signal (|t|=3.00) |
| CSI1000 | ~~`cmd_gold_mom10`~~ | `pos_only` | v14 → v17 (2024-04-17) | -1.11 | Discovered via residual autopsy (Commodity): cmd_gold_mom10 (lag=2, gate=pos_only) exhibits positive causal signal (|t|=2.69) |
| COPPER | ~~`us_qqq_ret1`~~ | `low_vol` | v15 → v22 (2025-01-20) | +2.31 | Regime-gated refinement of `us_qqq_ret1` -> `COPPER` restricted to `low_vol` |
| CSI1000 | ~~`us_fxi_gap`~~ | `pos_only` | v17 → v27 (2025-10-17) | -0.20 | Discovered via residual autopsy (US): us_fxi_gap (lag=0, gate=pos_only) exhibits positive causal signal (|t|=2.61) |
| DIVIDEND | ~~`cn_defense_spread`~~ | `high_vol` | v19 → v32 (2026-06-01) | -3.94 | Discovered via residual autopsy (CN): cn_defense_spread (lag=1, gate=high_vol) exhibits negative causal signal (|t|=2.60) |
| CSI1000 | ~~`cn_turnover_z`~~ | `low_vol` | v21 → v31 (2026-03-23) | -3.07 | Regime-gated refinement of `cn_turnover_z` -> `CSI1000` restricted to `low_vol` |
| COPPER | ~~`us_fxi_gap`~~ | `all` | v22 → v29 (2026-01-06) | -3.73 | Discovered via residual autopsy (US): us_fxi_gap (lag=1, gate=all) exhibits positive causal signal (|t|=2.59) |
| GOLD | ~~`us_qqq_ret1`~~ | `neg_only` | v24 → v25 (2025-09-22) | -4.67 | Discovered via residual autopsy (US): us_qqq_ret1 (lag=0, gate=neg_only) exhibits positive causal signal (|t|=3.43) |
| US_QQQ | ~~`us_qqq_mom5`~~ | `high_vol` | v26 → v28 (2025-11-24) | -3.51 | Discovered via residual autopsy (US): us_qqq_mom5 (lag=0, gate=high_vol) exhibits negative causal signal (|t|=2.97) |
| GOLD | ~~`cmd_gold_mom10`~~ | `low_vol` | v34 → v35 (2026-11-05) | -1.60 | Discovered via residual autopsy (Commodity): cmd_gold_mom10 (lag=0, gate=low_vol) exhibits negative causal signal (|t|=2.31) |

## 5. Truth Court Theory Reconstruction Ledger (35 Promotions)

| Date | Version | Target | Mutation | Trigger Surprise | OOS Surprise (Before→After) | OOS Sharpe (Before→After) | Summary |
|---|---|---|---|---:|---|---|---|
| 2022-10-24 | `v1→v2` | **CSI300** | `PRUNE_FALSIFIED_EDGE` | 0.934 | 0.633 → 0.606 | -1.53 → -0.47 | Falsified & pruned `us_fxi_gap` -> `CSI300` (rolling_credit=-0.071) |
| 2022-11-10 | `v2→v3` | **US_QQQ** | `SPLIT_REGIME_GATE` | 0.959 | 0.718 → 0.709 | -1.03 → +3.30 | Refined `us_tlt_ret5` -> `US_QQQ` from `all` to regime gate `neg_only` |
| 2023-02-06 | `v3→v4` | **GOLD** | `ADD_CAUSAL_EDGE` | 0.927 | 0.674 → 0.660 | -1.49 → +2.70 | Discovered new edge `cmd_ferrous_pulse` (lag=0, gate=high_vol, |t|=2.78) -> `GOLD` |
| 2023-03-16 | `v4→v5` | **COPPER** | `REPLACE_FALSIFIED_EDGE` | 0.908 | 0.657 → 0.644 | -3.30 → +2.88 | Replaced falsified `cmd_ferrous_pulse` with `cmd_crude_shock` (lag=0, gate=low_vol, |t|=2.50) |
| 2023-05-11 | `v5→v6` | **COPPER** | `REPLACE_FALSIFIED_EDGE` | 0.943 | 0.672 → 0.635 | -3.08 → +1.35 | Replaced falsified `cmd_crude_shock` with `us_fxi_gap` (lag=0, gate=pos_only, |t|=2.55) |
| 2023-06-26 | `v6→v7` | **CSI1000** | `ADD_CAUSAL_EDGE` | 0.925 | 0.617 → 0.607 | -2.42 → -0.79 | Discovered new edge `cmd_oi_pressure` (lag=0, gate=neg_only, |t|=2.55) -> `CSI1000` |
| 2023-08-25 | `v7→v8` | **CSI1000** | `ADD_CAUSAL_EDGE` | 0.905 | 0.684 → 0.670 | -0.90 → +2.22 | Discovered new edge `us_qqq_ret1` (lag=0, gate=pos_only, |t|=2.59) -> `CSI1000` |
| 2023-09-04 | `v8→v9` | **DIVIDEND** | `REPLACE_FALSIFIED_EDGE` | 0.916 | 0.682 → 0.657 | -1.98 → +2.78 | Replaced falsified `cn_bond_bid` with `us_fxi_gap` (lag=0, gate=pos_only, |t|=3.15) |
| 2023-10-18 | `v9→v10` | **COPPER** | `ADD_CAUSAL_EDGE` | 0.915 | 0.615 → 0.597 | -0.82 → -1.03 | Discovered new edge `us_qqq_ret1` (lag=0, gate=all, |t|=3.19) -> `COPPER` |
| 2023-12-05 | `v10→v11` | **GOLD** | `SPLIT_REGIME_GATE` | 0.949 | 0.766 → 0.738 | -0.65 → +1.05 | Refined `us_uup_ret5` -> `GOLD` from `all` to regime gate `pos_only` |
| 2023-12-28 | `v11→v12` | **CSI300** | `ADD_CAUSAL_EDGE` | 0.971 | 0.678 → 0.658 | -0.74 → +0.58 | Discovered new edge `us_fxi_gap` (lag=0, gate=pos_only, |t|=4.02) -> `CSI300` |
| 2024-01-08 | `v12→v13` | **US_QQQ** | `ADD_CAUSAL_EDGE` | 0.903 | 0.642 → 0.633 | +3.18 → +4.15 | Discovered new edge `cmd_oi_pressure` (lag=0, gate=pos_only, |t|=3.00) -> `US_QQQ` |
| 2024-02-19 | `v13→v14` | **CSI1000** | `REPLACE_FALSIFIED_EDGE` | 1.050 | 1.066 → 1.042 | -4.08 → +1.06 | Replaced falsified `us_qqq_ret1` with `cmd_gold_mom10` (lag=2, gate=pos_only, |t|=2.69) |
| 2024-02-21 | `v14→v15` | **COPPER** | `SPLIT_REGIME_GATE` | 0.954 | 0.593 → 0.584 | -0.82 → +1.05 | Refined `us_qqq_ret1` -> `COPPER` from `all` to regime gate `low_vol` |
| 2024-03-05 | `v15→v16` | **US_QQQ** | `PRUNE_FALSIFIED_EDGE` | 0.932 | 0.685 → 0.673 | +0.91 → +1.85 | Falsified & pruned `cmd_oi_pressure` -> `US_QQQ` (rolling_credit=-0.152) |
| 2024-04-17 | `v16→v17` | **CSI1000** | `REPLACE_FALSIFIED_EDGE` | 0.900 | 1.236 → 1.218 | +1.08 → +3.26 | Replaced falsified `cmd_gold_mom10` with `us_fxi_gap` (lag=0, gate=pos_only, |t|=2.61) |
| 2024-04-23 | `v17→v18` | **GOLD** | `PRUNE_FALSIFIED_EDGE` | 0.992 | 0.831 → 0.822 | +2.50 → +3.30 | Falsified & pruned `us_uup_ret5` -> `GOLD` (rolling_credit=-0.066) |
| 2024-07-10 | `v18→v19` | **DIVIDEND** | `REPLACE_FALSIFIED_EDGE` | 0.903 | 0.787 → 0.773 | -2.39 → +2.78 | Replaced falsified `us_fxi_gap` with `cn_defense_spread` (lag=1, gate=high_vol, |t|=2.60) |
| 2024-07-11 | `v19→v20` | **CSI300** | `PRUNE_FALSIFIED_EDGE` | 0.908 | 0.690 → 0.674 | -2.60 → +1.17 | Falsified & pruned `us_fxi_gap` -> `CSI300` (rolling_credit=-0.130) |
| 2024-09-24 | `v20→v21` | **CSI1000** | `SPLIT_REGIME_GATE` | 0.909 | 0.721 → 0.707 | -2.59 → -2.56 | Refined `cn_turnover_z` -> `CSI1000` from `all` to regime gate `low_vol` |
| 2025-01-20 | `v21→v22` | **COPPER** | `REPLACE_FALSIFIED_EDGE` | 0.939 | 0.631 → 0.612 | -0.69 → +1.91 | Replaced falsified `us_qqq_ret1` with `us_fxi_gap` (lag=1, gate=all, |t|=2.59) |
| 2025-03-24 | `v22→v23` | **COPPER** | `PRUNE_FALSIFIED_EDGE` | 0.951 | 0.663 → 0.647 | +0.96 → +1.75 | Falsified & pruned `us_fxi_gap` -> `COPPER` (rolling_credit=+0.034) |
| 2025-04-07 | `v23→v24` | **GOLD** | `ADD_CAUSAL_EDGE` | 0.907 | 0.692 → 0.680 | +2.31 → +3.54 | Discovered new edge `us_qqq_ret1` (lag=0, gate=neg_only, |t|=3.43) -> `GOLD` |
| 2025-09-22 | `v24→v25` | **GOLD** | `PRUNE_FALSIFIED_EDGE` | 0.943 | 0.644 → 0.631 | +1.14 → +3.15 | Falsified & pruned `us_qqq_ret1` -> `GOLD` (rolling_credit=-0.020) |
| 2025-10-13 | `v25→v26` | **US_QQQ** | `REPLACE_FALSIFIED_EDGE` | 0.929 | 0.589 → 0.579 | +0.05 → +2.18 | Replaced falsified `us_tlt_ret5` with `us_qqq_mom5` (lag=0, gate=high_vol, |t|=2.97) |
| 2025-10-17 | `v26→v27` | **CSI1000** | `PRUNE_FALSIFIED_EDGE` | 0.940 | 0.624 → 0.609 | -1.57 → +2.07 | Falsified & pruned `us_fxi_gap` -> `CSI1000` (rolling_credit=-0.090) |
| 2025-11-24 | `v27→v28` | **US_QQQ** | `REPLACE_FALSIFIED_EDGE` | 0.929 | 0.672 → 0.628 | +0.31 → +4.61 | Replaced falsified `us_qqq_mom5` with `cmd_gold_mom10` (lag=2, gate=high_vol, |t|=2.38) |
| 2026-01-06 | `v28→v29` | **COPPER** | `REPLACE_FALSIFIED_EDGE` | 0.964 | 0.907 → 0.891 | +1.30 → +1.41 | Replaced falsified `us_fxi_gap` with `us_qqq_mom5` (lag=0, gate=high_vol, |t|=3.01) |
| 2026-01-13 | `v29→v30` | **CSI1000** | `ADD_CAUSAL_EDGE` | 0.919 | 0.648 → 0.633 | +3.43 → +4.40 | Discovered new edge `us_fxi_gap` (lag=0, gate=high_vol, |t|=3.49) -> `CSI1000` |
| 2026-03-23 | `v30→v31` | **CSI1000** | `REPLACE_FALSIFIED_EDGE` | 0.934 | 0.753 → 0.706 | +1.31 → +4.23 | Replaced falsified `cn_turnover_z` with `us_qqq_ret1` (lag=0, gate=neg_only, |t|=3.36) |
| 2026-06-01 | `v31→v32` | **DIVIDEND** | `PRUNE_FALSIFIED_EDGE` | 0.959 | 0.772 → 0.754 | -2.68 → -1.15 | Falsified & pruned `cn_defense_spread` -> `DIVIDEND` (rolling_credit=-0.001) |
| 2026-06-11 | `v32→v33` | **US_QQQ** | `ADD_CAUSAL_EDGE` | 0.913 | 0.739 → 0.721 | +4.12 → +4.50 | Discovered new edge `us_fxi_gap` (lag=2, gate=neg_only, |t|=3.52) -> `US_QQQ` |
| 2026-08-31 | `v33→v34` | **GOLD** | `ADD_CAUSAL_EDGE` | 0.909 | 0.663 → 0.655 | -0.01 → +0.68 | Discovered new edge `cmd_gold_mom10` (lag=0, gate=low_vol, |t|=2.31) -> `GOLD` |
| 2026-11-05 | `v34→v35` | **GOLD** | `PRUNE_FALSIFIED_EDGE` | 0.930 | 0.640 → 0.632 | -0.85 → -0.04 | Falsified & pruned `cmd_gold_mom10` -> `GOLD` (rolling_credit=-0.024) |
| 2026-11-18 | `v35→v36` | **COPPER** | `ADD_CAUSAL_EDGE` | 0.941 | 0.614 → 0.570 | -1.49 → +1.98 | Discovered new edge `us_qqq_ret1` (lag=0, gate=neg_only, |t|=4.00) -> `COPPER` |

---
> **Research & Risk Boundary**: All metrics include explicit one-way proportional transaction costs and strict pre-open cross-timezone alignment. Outputs represent falsifiable quantitative research artifacts, not investment advice.
