---
name: agent-world-model-scientist
description: A recursive self-improving (RSI) cross-market causal world model scientist agent for US equities, commodities, and China A-shares powered by PandaData. Every trading day it emits falsifiable probabilistic forecasts from an executable Structural Causal Model (SCM), computes information and structural surprise post-close, attributes error to specific causal edges, and triggers MDL-governed causal graph reconstruction under purged walk-forward validation.
quantSkills:
  schema_version: 2.0.0
  organization: quantskills
  organization_url: https://github.com/quantskills
  repository: agent-world-model-scientist
  repository_url: https://github.com/quantskills/agent-world-model-scientist
  project_type: agent
  license: GPL-3.0-only
  maintainer: songshukuanke
  collection: research-operations
  catalog: {category: "09", subcategory: 09.research-agent}
  workflow: {primary_stage: modeling, workflow_stages: [data-ingestion, modeling, evaluation, monitoring, reporting]}
  tags: [world-model, causal-inference, recursive-self-improvement, active-inference, cross-market, pandadata, us-equities, commodities, a-share]
  requires: [skill-pandadata-api]
  summary_zh: 面向美股、大宗商品与 A 股的自进化市场因果世界模型科学家 Agent：每日基于可执行因果图发出可证伪概率预测，盘后计算惊奇度并精准归责到因果边，在机制突变时通过防过拟合真理法院自动重构市场因果图谱。
  summary_en: Recursive self-improving (RSI) cross-market causal world model scientist agent across US equities, commodities, and China A-shares using PandaData, surprise-driven causal graph reconstruction, and epistemic position sizing.
  status: active
  validation_level: runnable
  maintainer_type: community
  platforms: [cursor, claude-code, codex, hermes, openclaw]
  interface: {mode: not-applicable, reason: research-agent}
---

# Agent World Model Scientist (`agent-world-model-scientist`)

This repository implements a **Recursive Self-Improving (RSI) Market Causal World Model Scientist** operating across **US Equities, Commodities, and China A-Shares** with **PandaData**.

Instead of fitting static black-box alpha weights that silently decay during regime shifts, this agent maintains an **executable, versioned Structural Causal Model (`world_model_vN.json`)** and runs a strict Popperian falsification loop every trading day:

1. **Pre-Market Falsifiable Forecast (`Predict`)**: Propagate strictly point-in-time cross-market causal nodes (with explicit US-to-CN timezone alignment) through active causal edges to produce calibrated return distributions $(\hat{\mu}_{t}, \hat{\sigma}_{t}, p_t)$ and **Epistemic-Humility (surprise-adjusted) target weights**.
2. **Post-Close Surprise Audit (`Observe & Attribute`)**: Compute Information Surprise ($-\log p_t(y_t)$), Brier Score, and Structural Z-Surprise ($|y_t - \hat{\mu}_t|/\hat{\sigma}_t$), then back-attribute forecast error to individual causal edges.
3. **Surprise-Triggered Theory Reconstruction (`RSI Evolution`)**:
   - Under low surprise: perform online Recursive Least Squares / Bayesian belief updates on edge weights.
   - Under sustained surprise spikes (regime break): launch the Scientist RSI engine to scan unexplained residual drivers, propose structural mutations (`PRUNE_FALSIFIED_EDGE`, `ADD_CAUSAL_EDGE`, `SPLIT_REGIME_GATE`, `SWAP_LAG`), and submit candidates to the **Truth Court** (Purged Walk-Forward out-of-sample Surprise reduction + Sharpe improvement + MDL/BIC complexity penalty).
4. **Auditable Artifacts (`Report`)**: Output an offline interactive HTML dashboard (`causal_evolution_dashboard.html`), Markdown scientific report, versioned causal graph snapshots, and strict comparison against a non-evolving Static Baseline.

## Runtime & Execution Commands

### 1. Time-Machine Historical RSI Replay (PandaData Live)
Requires PandaData credentials via environment variables (`DEFAULT_USERNAME`, `DEFAULT_PASSWORD`, optional `JAVA_SERVICE_BASE_URL`) or `~/.pandadata/pandadata.env`:

```bash
python scripts/run_replay.py --source pandadata --start 20220101 --end 20261126 --output-dir outputs/pandadata_replay
```

### 2. Daily Pre-Market / Post-Close Scientist Run
```bash
python scripts/run_daily.py --source pandadata --as-of 20261126 --output-dir outputs/daily
```

### 3. Offline Verification & Contract Check (No Credentials Needed)
```bash
python scripts/run_replay.py --source synthetic --output-dir outputs/synthetic_demo
pytest -q
python scripts/validate_contract.py
```

## Non-Negotiable Agent Rules

1. **Zero Lookahead / Strict Timezone Alignment**:
   - Every feature used to predict China/Commodity trading day `T` MUST be strictly observable prior to market open on day `T`.
   - US market session `d_us` maps strictly to China trading day `T` where `d_us < T` (overnight prior close), never `d_us >= T`.
   - Trade execution uses next-session returns with explicit transaction cost and slippage deductions; never fill on signal-generation close.
2. **Fail-Closed Data Integrity**:
   - Never silently fabricate data when `--source pandadata` is requested and credentials or network calls fail; raise an explicit error with remediation steps.
   - `--source synthetic` is strictly isolated for unit testing and offline algorithmic verification and is clearly labeled as synthetic in all outputs.
3. **Zero Secret Leakage**:
   - Never commit or write credentials, passwords, tokens, or `user.json` into the repository, outputs, or logs.
4. **Research-Only Boundary**:
   - All forecasts, causal graphs, and shadow-portfolio curves are for quantitative research and educational inspection only. Never promise returns or issue live investment advice.

## References

- `references/source_boundary.md` — Data sources, timezone alignment rules, execution assumptions, and research limitations.
- `references/causal_methodology.md` — Mathematical formulation of the Executable SCM, Information/Structural Surprise, Edge Credit Assignment, and MDL Truth Court.
- `references/universe_config.yaml` — Representative US Equities, Commodities, and China A-Shares universe and causal node definitions.
