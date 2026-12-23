<p align="center">
  <img src="outputs/wechat_article/images_pro/cover_pro_235x100.png" alt="Agent World Model Scientist (v000) — Self-Evolving Cross-Market Causal World Model" width="100%" />
</p>

# Agent World Model Scientist (`v000`) — Self-Evolving Market Causal World Model

**No Black-Box LLM Price Guessing: An Open-Source, Pure-Math, Strictly Zero-Lookahead Cross-Market Causal World Model & Controlled RSI Engine for QuantSkills**

[简体中文](README.md) | [English](README.en.md)

[![Axiom-1 Live](https://img.shields.io/badge/Axiom--1-Live%20Simulation%20%E2%86%97-09090b?style=flat)](https://wt.quant789.com/)
[![QuantSkills](https://img.shields.io/badge/QuantSkills-Catalog%20Contract%20v2-2563eb)](AGENTS.md)
[![Paradigm](https://img.shields.io/badge/Paradigm-World%20Model%20%C3%97%20Causal%20%C3%97%20RSI-6366f1)](references/causal_methodology.md)
[![Markets](https://img.shields.io/badge/Cross--Market-US%20%7C%20Commodities%20%7C%20A--Shares-10b981)](references/universe_config.yaml)
[![Data](https://img.shields.io/badge/Data%20Engine-PandaData%20SDK-f59e0b)](references/source_boundary.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-334155)](requirements.txt)
[![License](https://img.shields.io/badge/License-GPL--3.0--only-2563eb)](LICENSE)

> [!TIP]
> **◈ Axiom-1 Live Simulation Observation Window (PandaAI × 松鼠Quant)**:
> This repository is the open-source research baseline (`Axiom-0 / v000`). The production-evolved model **Axiom-1** (3 × 100W cross-asset virtual simulation, dynamic multi-layer causal graph, and Truth Court audit log) is now live for public read-only observation:
> - **Overview & Architecture**: [https://wt.quant789.com/](https://wt.quant789.com/)
> - **Live Simulation Dashboard**: [https://wt.quant789.com/terminal](https://wt.quant789.com/terminal)
> - **Co-Presented By**: [PandaAI](https://www.pandaaiquant.com/) × [松鼠Quant](https://quant789.com)
>
> *Disclaimer: All balances, equity curves, and trades shown are virtual simulations for model research and observation only — not real-money accounts and not investment advice.*

---

## Why We Built This

Secondary-market quantitative research and trading have long been trapped between two extremes:
- **Legacy quantitative workflows**: Static rules silently bleed through macro regime shifts until manually shut down; periodic black-box retraining overwrites weights and erases evolutionary memory; full-sample correlation mining conflates coincidence with causation and leaks cross-timezone future data; models lack epistemic uncertainty awareness during transition regimes; and factor libraries bloat endlessly.
- **Black-box LLM return prediction**: Opaque, non-auditable, and incompatible with institutional risk governance.

Inspired by Google DeepMind's engineering principles for controlled Recursive Self-Improvement (RSI) — explicit environment modeling, objective evaluators, and persistent self-improvement memory — we open-source **`agent-world-model-scientist` (`v000` baseline)** under [QuantSkills](https://github.com/quantskills/quantskills). We intentionally avoid using black-box LLMs to guess asset prices; instead, `v000` establishes a **pure-math, strictly zero-lookahead, transaction-cost-aware cross-market foundation** combining **Market World Models, Causal Inference, and Controlled RSI**.

> **Core Loop**: Emit pre-market probabilistic forecasts from an executable JSON causal graph (decomposing aleatoric market noise and epistemic parameter uncertainty) → audit post-close with an anti-gaming Strictly Proper Dual Surprise (`NLL + CRPS`) and Leave-One-Edge-Out counterfactual credit → apply bounded online Kalman updates during normal regimes, or launch a 6-step **Purged Walk-Forward MDL "Truth Court"** during regime breaks to promote `world_model_v(N+1)` while permanently archiving pruned edges in a Falsification Graveyard.

---

## Core Architecture & Controlled Self-Evolution Engine

### 1. Causal Inference & Counterfactual Attribution Kernel (`feature_builder.py` + `scm_engine.py` + `portfolio.py`)

![Causal Inference Kernel](outputs/wechat_article/images_pro/fig02_causal_inference_kernel.png)

### 2. Controlled RSI 6-Step Self-Evolution Pipeline (`scientist_rsi.py`)

![Controlled RSI 6-Step Self-Evolution Engine](outputs/wechat_article/images_pro/fig03_rsi_self_evolution_kernel.png)

![Controlled RSI Dual-Channel Closed Loop](outputs/wechat_article/images_pro/fig04_anim_rsi_loop.gif)

### 3. Technical Stack Summary (Pure Scientific Python, Zero Black Boxes)

| Module | Core Mathematical & ML Techniques | Engineering Problem Solved |
|---|---|---|
| **Cross-Timezone Alignment**<br/>`data/feature_builder.py` | Backward non-exact `merge_asof(..., allow_exact_matches=False)` + 60-day rolling Z-score clipping | Strictly enforces `d_us < T` pre-open causality across US and China calendars |
| **Causal Inference Kernel**<br/>`model/schema.py` / `scm_engine.py` | 5-Gate Nonlinear Structural Causal Model (Gated SCM) + Bayesian Ridge posterior inference | Captures asymmetric regime transmission and separates aleatoric (`σ²_aleatoric`) from epistemic (`x'Px`) variance |
| **Scoring & Attribution**<br/>`model/scm_engine.py` | Strictly Proper Dual Surprise (`NLL` + model-independent volatility-normalized `Gaussian CRPS`) + Leave-One-Edge-Out | Blocks variance-inflation gaming and directly pinpoints underperforming edges post-close |
| **Normal-Regime Tracking**<br/>`model/scm_engine.py` | Bounded Online Kalman Filter (RLS) with `±3.5σ` innovation clipping and Bayesian prior covariance cap | Smoothly tracks gradual parameter drift while preventing dormant gated edges from spiking upon reactivation |
| **Self-Evolution Kernel**<br/>`model/scientist_rsi.py` | 220-day residual partial-correlation `\|t\|` screening + 4 graph mutations (`PRUNE/ADD/SPLIT/REPLACE`) + Purged Walk-Forward (`220d/5d/60d`) + MDL penalty | Evolves graph topology across macro shifts without leakage, overfitting, or catastrophic forgetting |
| **Transition Risk Control**<br/>`model/portfolio.py` | Fractional Kelly SNR scaling + epistemic uncertainty discount + exponential humility throttle `exp(-γ·max(0, S-0.82))` + turnover smoothing & deadband | Automatically throttles extrapolation during uncertain transition regimes while curbing turnover drag |

---

## 4-Year Live Out-of-Sample Empirical Results (2022-08-17 → 2026-11-26)

Evaluated on real daily cross-market data from **PandaData** (`2022-01-01` to `2026-11-26`, **1,036 strictly out-of-sample trading days** after 120-day warmup, `10 bps` one-way transaction cost). Version `v1` begins with just 8 naive textbook linear priors, with zero news feeds and zero hardcoded macro rules.

### 1. Portfolio & Scientific Audit Scorecard

| Model / Benchmark (1,036 OOS Trading Days) | Total Return | CAGR | Annual Vol | Sharpe | Max Drawdown | Calmar | Hit Rate | Composite Surprise ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RSI Causal World Model (`v1 → v36`)** | **+24.20%** | **+5.41%** | 4.88% | **1.11** | **-6.25%** | **0.87** | **52.33%** | **0.7460** |
| Static Prior Control (No RSI) | +14.22% | +3.29% | 3.26% | 1.01 | -4.28% | 0.77 | 51.21% | 0.7486 |
| Equal-Weight Cross-Market Benchmark | +30.97% | +6.78% | 12.23% | 0.60 | -20.55% | 0.33 | — | — |

![4-Year OOS Equity and Underwater Drawdown](outputs/wechat_article/images_pro/fig05_equity_drawdown.png)

- **Risk-Adjusted Efficiency**: Nearly **2× Sharpe (`1.11` vs `0.60`)** and **2.6× Calmar (`0.87` vs `0.33`)** of the Equal-Weight Benchmark with **less than one-third the Max Drawdown (`-6.25%` vs `-20.55%`)**.
- **Consistent Gain Over Static Prior**: Outperforms the identical-start static control across total return, Sharpe, Calmar, directional hit rate (`+1.12 pp` across 6,216 OOS target predictions), and strictly proper Composite Surprise.

### 2. Per-Target Honest Boundaries & Controlled Synthetic Causal-Break Test

![Per-Target Audit and Synthetic Causal-Break Validation](outputs/wechat_article/images_pro/fig06_audit_and_synthetic.png)

- **Honest Capability Boundary (Left)**: Delivers consistent surprise reductions on targets with clear cross-market macro anchors — **Copper (`+2.64%`), Gold (`+0.68%`), CSI 300 (`+0.62%`)** — while incurring slight exploration drag on domestic small-cap (`CSI1000`), global-origin (`US_QQQ`), and domestic dividend (`DIVIDEND`) series.
- **Controlled Ground-Truth Break (Right)**: On the offline 440-day synthetic market with a known ground-truth causal break, the Static Prior suffers `-10.11%` drawdown (Sharpe `1.05`), while RSI (`v1 → v16`) achieves **`+35.74%`** return, **Sharpe `3.54`**, **MaxDD `-2.19%`**, and **`+5.85%`** surprise reduction.

### 3. Annual/Regime Robustness, Tail Truncation & Full 35-Promotion Audit

![Annual and Volatility-Regime Robustness](outputs/wechat_article/images_pro/fig07_annual_and_regime.png)

![Monthly Heatmap, Relative Excess Equity and Tail Truncation](outputs/wechat_article/images_pro/fig08_monthly_heatmap_and_relative.png)

![Full Statistical Audit of All 35 Truth Court Promotions](outputs/wechat_article/images_pro/fig09_35_promotions_audit.png)

- **Multi-Cycle Robustness**: Beats the Static Prior in **5/5 calendar years** (2022–2026), preserving capital in benchmark drawdowns (2022 & 2026) and maintaining positive Sharpe across `low_vol`, `normal`, and `high_vol` regimes.
- **Left-Tail Truncation**: Worst monthly return across 52 months is **`-1.79%`** (under one-quarter of the benchmark's `-7.73%`), while cumulative `RSI / Static` relative equity rises steadily to **`1.087`**.
- **Zero Cherry-Picking (All 35 Promotions)**: **`35/35` (100%)** lowered OOS surprise and **`34/35` (97.1%)** lifted 60-day validation Sharpe (median `-0.82 → +1.98`), led by **`REPLACE`** mutations.

### 4. Four-Year Autonomous Topology Evolution (`v1 → v36`)

Six of the 8 textbook priors were empirically falsified over 1,036 OOS days; across **35 Truth Court promotions** and **24 archived falsifications**, the network converged to **10 nonlinear regime-gated edges**:

![Causal Graph Evolution Time Machine v1 to v36](outputs/wechat_article/images_pro/fig11_anim_causal_evolution.gif)

---

## Cross-Market Universe & Zero-Lookahead Contract

Integrates **19 causal state nodes** and **6 tradable cross-market targets**:

| Domain | PandaData API | Representative Instruments | Zero-Lookahead Rule |
|---|---|---|---|
| **US Equities & Macro ETFs** | `get_us_etf_daily` | `QQQ` (target), `SPY`, `IWM`, `TLT`, `UUP`, `GLD`, `USO`, `FXI` | Strict `merge_asof(..., allow_exact_matches=False)`: CN day `T` strictly reads US closes `< T` |
| **China Commodity Futures** | `get_future_daily_post` | `AU` Gold (target), `CU` Copper (target), `SC` Crude, `RB` Rebar, `I` Iron Ore, `AG` Silver | Post-adjusted dominant continuous series; all domestic momentum/ratio/OI-sentiment nodes shifted via `shift(1)` |
| **China A-Shares & Bonds** | `get_index_daily` / `get_fund_daily` | `000300.SH` CSI 300 (target), `000852.SH` CSI 1000 (target), `000922.SH` CSI Dividend (target), `399006.SZ` ChiNext, `511260.SH` 10Y CGB ETF | All domestic style, turnover, and bond-bid nodes strictly shifted via `shift(1)`; ETFs auto-adjusted via `cum_adj_factor` |

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Offline Synthetic Causal-Break Experiment (Zero Credentials Required)

```bash
python scripts/run_replay.py --source synthetic --output-dir outputs/synthetic_demo
```

Generates a self-contained offline interactive HTML dashboard at [`outputs/synthetic_demo/causal_evolution_dashboard.html`](outputs/synthetic_demo/causal_evolution_dashboard.html).

### 3. Reproduce the 2022–2026 Live PandaData Cross-Market Replay

Provide PandaData credentials strictly via environment variables (never hardcode secrets in code or docs):

```bash
export PANDADATA_USERNAME="your_username"
export PANDADATA_PASSWORD="your_password"
python scripts/run_replay.py --source pandadata --start 20220101 --end 20261126 --output-dir outputs/pandadata_replay
```

> Fetched market bundles are cached locally under `data_cache/` (gitignored). Interactive dashboard emitted to [`outputs/pandadata_replay/causal_evolution_dashboard.html`](outputs/pandadata_replay/causal_evolution_dashboard.html).

### 4. Generate Daily Pre-Market Forecast & Post-Close Audit Briefing

```bash
python scripts/run_daily.py --source pandadata --start 20220101 --as-of 20261126 --output-dir outputs/daily
```

### 5. Run Verification Tests & QuantSkills Contract Validator

```bash
PYTHONPATH=src python -m pytest -v
python scripts/validate_contract.py
```

---

## Repository Structure & Multi-Runtime QuantSkills Support

Compliant with **QuantSkills `catalog-contract v2`** (`schema_version: 2.0.0`, `project_type: agent`, `GPL-3.0-only`) across all 5 supported runtimes (`Cursor`, `Claude Code`, `Codex`, `Hermes`, `OpenClaw`):

```text
agent-world-model-scientist/
├── AGENTS.md                           # Canonical QuantSkills catalog-contract v2 declaration
├── CLAUDE.md                           # Claude Code runtime adapter
├── .cursor/rules/quantskills-agent.mdc # Cursor runtime adapter
├── agents/                             # Codex (openai.yaml) & Hermes/OpenClaw (portable-loader.md)
├── references/                         # universe_config.yaml, causal_methodology.md, source_boundary.md
├── src/world_model_scientist/
│   ├── data/                           # pandadata_client.py, feature_builder.py, synthetic_market.py
│   ├── model/                          # schema.py, scm_engine.py, scientist_rsi.py, portfolio.py
│   ├── pipeline/                       # replay_runner.py, daily_scientist.py
│   └── reporting/                      # html_dashboard.py, markdown_report.py
├── scripts/                            # run_replay.py, run_daily.py, validate_contract.py
├── tests/                              # Zero-lookahead, proper scoring, RSI evolution, E2E tests
└── outputs/                            # Replay audit logs, interactive HTML dashboards, figures
```

---

## Current Boundaries & Roadmap

- **`v000` Boundaries**:
  1. State pool is limited to 19 daily price/volume/macro ETF nodes (no order-book microstructure, earnings revisions, or industry supply-chain data yet);
  2. Candidate edges come from statistical residual scanning over the predefined pool rather than open-world discovery from unstructured filings or research reports.
- **Future Direction**:
  1. Expand state nodes to microstructure flows, fundamental revisions, policy cycles, and supply-chain indicators;
  2. Integrate frontier LLMs as **open-world hypothesis proposers** while locking final admission strictly inside the pure-math Purged Truth Court and Falsification Graveyard;
  3. Retrieve and reuse verified regime-gated edges from persistent evolutionary memory when analogous macro cycles return.

---

## References & Research Disclaimer

1. Google DeepMind, *AlphaEvolve: A coding agent for scientific and algorithmic discovery* (2025).
2. Google DeepMind, *Genie 3: Real-Time Interactive World Model* (2025–2026).
3. Google / Google DeepMind et al., *Dream-RSI: Recursive Self-Improvement through Evolving Worlds*, arXiv:2609.14858 (Sep 2026).
4. Xin Yu, Fei Xia, Adams Yu et al. (Google DeepMind, Google Cloud AI, Penn State), *Self-Improvement Memory Enables Continual Recursive Self-Improvement*, arXiv:2611.18856 (Nov 2026).
5. Tilmann Gneiting & Adrian E. Raftery, *Strictly Proper Scoring Rules, Prediction, and Estimation*, JASA (2007).

> **Research Boundary & Disclaimer**: All code, causal graphs, probabilistic forecasts, and out-of-sample replay diagnostics in this repository are strictly for quantitative research, architecture exploration, and open-source technical exchange. Nothing herein constitutes investment advice, return guarantees, or live trading instructions. Historical out-of-sample results do not guarantee future performance. Licensed under `GPL-3.0-only`.

## Offline article

Keep the HTML next to its images_pro directory. Run `python outputs/wechat_article/standalone.py` from the repository root to rebuild wechat_article_standalone.html with all images and animations embedded. This offline tool refuses to overwrite an existing file.

[abgyjaguo](https://github.com/abgyjaguo) maintains the QuantSkills release.
