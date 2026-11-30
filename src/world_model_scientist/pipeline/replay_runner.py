"""Time-Machine Historical Rolling RSI Replay Engine.

Runs a strictly point-in-time day-by-day simulation comparing:
1. RSI World Model Scientist (Surprise-driven causal graph reconstruction + Epistemic Humility sizing)
2. Static Prior World Model (Fixed initial textbook causal graph, no structural RSI, no humility throttle)
3. Equal-Weight Cross-Market Benchmark (Same tradable targets)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from world_model_scientist.config import UniverseConfig
from world_model_scientist.data.feature_builder import CausalDataset
from world_model_scientist.model.portfolio import (
    PortfolioMetrics,
    compute_epistemic_weights,
    summarize_portfolio,
)
from world_model_scientist.model.schema import CausalEdge, EvolutionEvent, WorldModel
from world_model_scientist.model.scm_engine import SCMEngine
from world_model_scientist.model.scientist_rsi import ScientistRSIEngine


@dataclass
class ReplayResult:
    source_name: str
    start_date: str
    end_date: str
    targets: List[str]
    rsi_metrics: PortfolioMetrics
    static_metrics: PortfolioMetrics
    benchmark_metrics: PortfolioMetrics
    surprise_summary: Dict[str, Any]
    daily_log: pd.DataFrame
    evolution_events: List[EvolutionEvent]
    version_snapshots: List[Dict[str, Any]]
    final_model: WorldModel
    latest_predictions: Dict[str, Dict[str, Any]]
    latest_weights: Dict[str, float]


def build_initial_world_model(cfg: UniverseConfig, start_date: str) -> WorldModel:
    edges: List[CausalEdge] = []
    for idx, item in enumerate(cfg.initial_prior_edges, start=1):
        tgt = item["target"]
        if tgt not in cfg.targets:
            continue
        edges.append(
            CausalEdge(
                edge_id=f"e{idx:02d}_{item['source']}_to_{tgt}_l{item.get('lag', 0)}_{item.get('gate', 'all')}",
                source=item["source"],
                target=tgt,
                lag=int(item.get("lag", 0)),
                gate=str(item.get("gate", "all")),
                status="active",
                rationale=str(item.get("rationale", "Initial cross-market prior hypothesis")),
                born_version=1,
                born_date=start_date,
            )
        )
    return WorldModel(
        version=1,
        created_date=start_date,
        targets=list(cfg.targets),
        edges=edges,
        intercepts={t: 0.0 for t in cfg.targets},
        aleatoric_var={t: 1.5e-4 for t in cfg.targets},
        parent_version=None,
        creation_reason="Initial textbook cross-market prior causal graph (v1)",
    )


def run_time_machine_replay(
    dataset: CausalDataset,
    cfg: UniverseConfig,
) -> ReplayResult:
    """Execute strictly causal day-by-day RSI world-model evolution replay."""
    n_days = len(dataset.dates)
    warmup = min(cfg.rsi.warmup_days, max(40, n_days // 4))
    if n_days <= warmup + 20:
        raise ValueError(f"Dataset too short for replay: {n_days} rows (need > {warmup + 20}).")

    start_eval_date = str(dataset.dates[warmup].date())
    end_eval_date = str(dataset.dates[-1].date())

    # Initialize Scientist World Model + Static Control World Model with identical v1 priors
    rsi_model = build_initial_world_model(cfg, start_eval_date)
    static_model = rsi_model.clone()

    rsi_scm = SCMEngine(
        rsi_model,
        rls_forgetting=cfg.rsi.rls_forgetting_factor,
        surprise_ema_alpha=cfg.rsi.surprise_ema_alpha,
    )
    static_scm = SCMEngine(
        static_model,
        rls_forgetting=cfg.rsi.rls_forgetting_factor,
        surprise_ema_alpha=cfg.rsi.surprise_ema_alpha,
    )

    # Strictly calibrate on warmup window [0, warmup) before first out-of-sample trade
    rsi_scm.calibrate_on_history(dataset.features, dataset.regimes, dataset.target_returns, 0, warmup)
    static_scm.calibrate_on_history(dataset.features, dataset.regimes, dataset.target_returns, 0, warmup)

    scientist = ScientistRSIEngine(cfg.rsi)

    version_snapshots: List[Dict[str, Any]] = [rsi_model.to_dict()]
    evolution_events: List[EvolutionEvent] = []

    cost_rate = cfg.rsi.cost_bps_one_way / 10000.0
    prev_w_rsi = {t: 0.0 for t in cfg.targets}
    prev_w_static = {t: 0.0 for t in cfg.targets}
    eq_w = {t: 1.0 / len(cfg.targets) for t in cfg.targets}
    prev_w_bench = {t: 0.0 for t in cfg.targets}

    records: List[Dict[str, Any]] = []
    latest_preds: Dict[str, Dict[str, Any]] = {}
    latest_weights: Dict[str, float] = {}

    for idx in range(warmup, n_days):
        date_str = str(dataset.dates[idx].date())
        regime = str(dataset.regimes.iloc[idx])

        # --- Step 1: Pre-market falsifiable forecasts (strictly using features[idx], known BEFORE open) ---
        preds_rsi = rsi_scm.predict_day(dataset.features, dataset.regimes, idx, date_str)
        preds_static = static_scm.predict_day(dataset.features, dataset.regimes, idx, date_str)

        w_rsi, humility_map = compute_epistemic_weights(
            preds_rsi, rsi_scm.ema_surprise, cfg.rsi, use_epistemic_humility=True, prev_weights=prev_w_rsi
        )
        w_static, _ = compute_epistemic_weights(
            preds_static, static_scm.ema_surprise, cfg.rsi, use_epistemic_humility=False, prev_weights=prev_w_static
        )

        # --- Step 2: Realize day idx returns & deduct turnover costs ---
        realized = {t: float(dataset.target_returns.iloc[idx][t]) for t in cfg.targets}

        turn_rsi = sum(abs(w_rsi[t] - prev_w_rsi[t]) for t in cfg.targets)
        turn_static = sum(abs(w_static[t] - prev_w_static[t]) for t in cfg.targets)
        turn_bench = sum(abs(eq_w[t] - prev_w_bench[t]) for t in cfg.targets)

        cost_rsi = turn_rsi * cost_rate
        cost_static = turn_static * cost_rate
        cost_bench = turn_bench * cost_rate

        ret_rsi = sum(w_rsi[t] * realized[t] for t in cfg.targets) - cost_rsi
        ret_static = sum(w_static[t] * realized[t] for t in cfg.targets) - cost_static
        ret_bench = sum(eq_w[t] * realized[t] for t in cfg.targets) - cost_bench

        prev_w_rsi = w_rsi
        prev_w_static = w_static
        prev_w_bench = eq_w

        # --- Step 3: Post-close surprise audit & online Bayesian belief update ---
        audits_rsi = rsi_scm.observe_and_update(
            dataset.features, dataset.regimes, idx, preds_rsi, realized, update_beliefs=True
        )
        audits_static = static_scm.observe_and_update(
            dataset.features, dataset.regimes, idx, preds_static, realized, update_beliefs=False
        )

        # --- Step 4: Surprise-triggered Scientist RSI Causal Graph Reconstruction ---
        evolved_today: List[str] = []
        for tgt in cfg.targets:
            ema_s = audits_rsi[tgt].ema_surprise
            scientist.record_surprise(tgt, ema_s)
            if scientist.should_trigger_reconstruction(tgt, idx, ema_s):
                ev = scientist.attempt_evolution(
                    model=rsi_model,
                    target=tgt,
                    features=dataset.features,
                    regimes=dataset.regimes,
                    target_returns=dataset.target_returns,
                    current_idx=idx,
                    date_str=date_str,
                    trigger_surprise=ema_s,
                )
                if ev is not None:
                    # Re-calibrate newly promoted target structure on strictly past window <= idx
                    cal_start = max(0, idx + 1 - cfg.rsi.lookback_window)
                    rsi_scm.sync_target_structure(
                        tgt, dataset.features, dataset.regimes, dataset.target_returns, cal_start, idx + 1
                    )
                    evolution_events.append(ev)
                    version_snapshots.append(rsi_model.to_dict())
                    evolved_today.append(tgt)

        mean_s_rsi = float(np.mean([a.composite_surprise for a in audits_rsi.values()]))
        mean_s_static = float(np.mean([a.composite_surprise for a in audits_static.values()]))
        mean_ema_rsi = float(np.mean([a.ema_surprise for a in audits_rsi.values()]))
        mean_nll_rsi = float(np.mean([a.info_surprise for a in audits_rsi.values()]))
        mean_nll_static = float(np.mean([a.info_surprise for a in audits_static.values()]))
        mean_brier_rsi = float(np.mean([a.brier_score for a in audits_rsi.values()]))
        mean_brier_static = float(np.mean([a.brier_score for a in audits_static.values()]))
        hit_rsi = float(np.mean([1.0 if a.direction_hit else 0.0 for a in audits_rsi.values()]))
        hit_static = float(np.mean([1.0 if a.direction_hit else 0.0 for a in audits_static.values()]))

        row: Dict[str, Any] = {
            "date": date_str,
            "regime": regime,
            "model_version": rsi_model.version,
            "active_edges": len(rsi_model.all_active_edges()),
            "falsified_edges": len([e for e in rsi_model.edges if e.status == "falsified"]),
            "evolved_targets": ",".join(evolved_today),
            "rsi_ret": ret_rsi,
            "static_ret": ret_static,
            "bench_ret": ret_bench,
            "rsi_gross": sum(abs(v) for v in w_rsi.values()),
            "static_gross": sum(abs(v) for v in w_static.values()),
            "rsi_turnover": turn_rsi,
            "static_turnover": turn_static,
            "rsi_cost": cost_rsi,
            "static_cost": cost_static,
            "bench_cost": cost_bench,
            "bench_turnover": turn_bench,
            "rsi_surprise": mean_s_rsi,
            "static_surprise": mean_s_static,
            "rsi_ema_surprise": mean_ema_rsi,
            "rsi_nll": mean_nll_rsi,
            "static_nll": mean_nll_static,
            "rsi_brier": mean_brier_rsi,
            "static_brier": mean_brier_static,
            "rsi_hit": hit_rsi,
            "static_hit": hit_static,
            "mean_humility": float(np.mean(list(humility_map.values()))),
        }
        for tgt in cfg.targets:
            row[f"s_rsi_{tgt}"] = audits_rsi[tgt].composite_surprise
            row[f"s_static_{tgt}"] = audits_static[tgt].composite_surprise
            row[f"w_rsi_{tgt}"] = w_rsi[tgt]
        records.append(row)

        if idx == n_days - 1:
            latest_preds = {t: p.to_dict() for t, p in preds_rsi.items()}
            latest_weights = dict(w_rsi)

    log_df = pd.DataFrame(records)
    log_df["rsi_equity"] = (1.0 + log_df["rsi_ret"]).cumprod()
    log_df["static_equity"] = (1.0 + log_df["static_ret"]).cumprod()
    log_df["bench_equity"] = (1.0 + log_df["bench_ret"]).cumprod()

    rsi_metrics = summarize_portfolio(
        log_df["rsi_ret"], log_df["rsi_gross"], log_df["rsi_turnover"], log_df["rsi_cost"]
    )
    static_metrics = summarize_portfolio(
        log_df["static_ret"], log_df["static_gross"], log_df["static_turnover"], log_df["static_cost"]
    )
    bench_metrics = summarize_portfolio(
        log_df["bench_ret"],
        pd.Series(1.0, index=log_df.index),
        log_df["bench_turnover"],
        log_df["bench_cost"],
    )

    per_target_surprise = {}
    for tgt in cfg.targets:
        s_rsi_mean = float(log_df[f"s_rsi_{tgt}"].mean())
        s_sta_mean = float(log_df[f"s_static_{tgt}"].mean())
        per_target_surprise[tgt] = {
            "rsi_mean_surprise": round(s_rsi_mean, 4),
            "static_mean_surprise": round(s_sta_mean, 4),
            "surprise_reduction_pct": round((s_sta_mean - s_rsi_mean) / max(s_sta_mean, 1e-6) * 100.0, 2),
            "active_edges": len(rsi_model.active_edges_for(tgt)),
            "falsified_edges": len(rsi_model.falsified_edges_for(tgt)),
        }

    overall_rsi_s = float(log_df["rsi_surprise"].mean())
    overall_sta_s = float(log_df["static_surprise"].mean())
    surprise_summary = {
        "rsi_mean_surprise": round(overall_rsi_s, 4),
        "static_mean_surprise": round(overall_sta_s, 4),
        "surprise_reduction_pct": round((overall_sta_s - overall_rsi_s) / max(overall_sta_s, 1e-6) * 100.0, 2),
        "rsi_mean_nll": round(float(log_df["rsi_nll"].mean()), 4),
        "static_mean_nll": round(float(log_df["static_nll"].mean()), 4),
        "rsi_mean_brier": round(float(log_df["rsi_brier"].mean()), 4),
        "static_mean_brier": round(float(log_df["static_brier"].mean()), 4),
        "rsi_hit_rate": round(float(log_df["rsi_hit"].mean()), 4),
        "static_hit_rate": round(float(log_df["static_hit"].mean()), 4),
        "total_evolutions": len(evolution_events),
        "final_version": rsi_model.version,
        "per_target": per_target_surprise,
    }

    return ReplayResult(
        source_name=dataset.source_name,
        start_date=start_eval_date,
        end_date=end_eval_date,
        targets=list(cfg.targets),
        rsi_metrics=rsi_metrics,
        static_metrics=static_metrics,
        benchmark_metrics=bench_metrics,
        surprise_summary=surprise_summary,
        daily_log=log_df,
        evolution_events=evolution_events,
        version_snapshots=version_snapshots,
        final_model=rsi_model,
        latest_predictions=latest_preds,
        latest_weights=latest_weights,
    )
