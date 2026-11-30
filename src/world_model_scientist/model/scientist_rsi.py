"""Scientist RSI Engine: Surprise-Triggered Causal Graph Reconstruction + MDL Truth Court.

When cumulative prediction surprise spikes beyond the adaptive trigger threshold:
1. Anomaly Autopsy: compute unexplained residuals on the recent strictly-past window.
2. Propose 4 classes of structural mutations:
   - PRUNE_FALSIFIED_EDGE: drop edges with negative counterfactual credit.
   - ADD_CAUSAL_EDGE: scan unmodeled cross-market nodes x lags x regime gates against residuals.
   - SPLIT_REGIME_GATE: restrict an unstable global edge to high_vol or low_vol regime.
   - REPLACE_FALSIFIED_EDGE: atomically swap the worst edge for the best residual-explaining edge.
3. Truth Court Validation:
   Evaluate every candidate causal graph on a strictly chronological Purged Walk-Forward split
   (train_fold -> purge_gap -> val_fold, ALL strictly <= current_idx).
   Promote ONLY if the MDL-penalized Free Energy objective improves by at least `min_objective_improvement`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from world_model_scientist.config import RSIConfig
from world_model_scientist.data.feature_builder import FEATURE_METADATA
from world_model_scientist.model.schema import CausalEdge, EvolutionEvent, WorldModel
from world_model_scientist.model.scm_engine import build_design_matrix, fit_ridge_beliefs, gaussian_crps


@dataclass
class CourtVerdict:
    objective: float
    oos_surprise: float
    oos_nll: float
    oos_struct: float
    oos_sharpe: float
    mdl_cost: float


def evaluate_edges_in_truth_court(
    features: pd.DataFrame,
    regimes: pd.Series,
    target_returns: pd.Series,
    edges: Sequence[CausalEdge],
    train_start: int,
    train_end: int,
    val_start: int,
    val_end: int,
    cfg: RSIConfig,
) -> CourtVerdict:
    """Strictly purged chronological OOS evaluation with MDL complexity penalty."""
    b, w, pvar, sigma2 = fit_ridge_beliefs(
        features, regimes, target_returns, edges, train_start, train_end
    )
    X_val = build_design_matrix(features, regimes, edges, val_start, val_end)
    y_val = target_returns.iloc[val_start:val_end].to_numpy(dtype=float)

    beta = np.concatenate([[b], w])
    mu_val = X_val @ beta
    param_var_full = np.concatenate([[1e-5], pvar])
    epistemic_val = np.sum((X_val**2) * param_var_full[None, :], axis=1)
    std_val = np.sqrt(np.clip(sigma2 + epistemic_val, 1e-6, 0.05))

    z_val = np.clip(mu_val / std_val, -3.0, 3.0)
    p_up = np.clip(norm.cdf(z_val), 0.05, 0.95)
    y_up = (y_val > 0.0).astype(float)

    nll = float(np.mean(-(y_up * np.log(p_up) + (1.0 - y_up) * np.log(1.0 - p_up))))
    # Model-independent reference volatility scale from training returns
    y_tr = target_returns.iloc[train_start:train_end].to_numpy(dtype=float)
    mkt_std_ref = math.sqrt(float(np.clip(np.mean(y_tr**2), 1e-6, 0.04)))
    crps_vec = np.asarray(gaussian_crps(y_val, mu_val, std_val), dtype=float)
    struct_z = float(np.mean(np.minimum(math.sqrt(2.0) * crps_vec / max(mkt_std_ref, 1e-5), 4.0)))
    oos_surprise = 0.5 * nll + 0.5 * struct_z

    # Economic utility: OOS net directional Sharpe after proportional cost
    raw_pos = np.clip(mu_val / np.maximum(std_val**2, 1e-5) * 0.012, -1.0 if cfg.allow_short else 0.0, 1.0)
    turnover = np.abs(np.diff(raw_pos, prepend=0.0))
    net_ret = raw_pos * y_val - turnover * (cfg.cost_bps_one_way / 10000.0)
    ret_std = float(np.std(net_ret))
    oos_sharpe = float((np.mean(net_ret) / ret_std) * math.sqrt(252.0)) if ret_std > 1e-7 else 0.0
    oos_sharpe_clipped = float(np.clip(oos_sharpe, -3.0, 4.0))

    n_val = max(len(y_val), 1)
    mdl_cost = float(cfg.mdl_penalty * (len(edges) * math.log(max(n_val, 2)) / (2.0 * n_val)))
    objective = float(nll + 0.35 * struct_z - cfg.sharpe_weight * oos_sharpe_clipped + mdl_cost)

    return CourtVerdict(
        objective=objective,
        oos_surprise=oos_surprise,
        oos_nll=nll,
        oos_struct=struct_z,
        oos_sharpe=oos_sharpe,
        mdl_cost=mdl_cost,
    )


class ScientistRSIEngine:
    """Surprise-driven structural causal graph discovery and falsification engine."""

    def __init__(self, cfg: RSIConfig) -> None:
        self.cfg = cfg
        self._last_evolution_idx: Dict[str, int] = {}
        self._edge_counter: int = 100
        self._surprise_history: Dict[str, List[float]] = {}

    def _next_edge_id(self, source: str, target: str, lag: int, gate: str) -> str:
        self._edge_counter += 1
        return f"e{self._edge_counter}_{source}_to_{target}_l{lag}_{gate}"

    def record_surprise(self, target: str, ema_surprise: float) -> None:
        self._surprise_history.setdefault(target, []).append(ema_surprise)

    def should_trigger_reconstruction(self, target: str, current_idx: int, ema_surprise: float) -> bool:
        if current_idx < self.cfg.warmup_days:
            return False
        last_idx = self._last_evolution_idx.get(target, -10_000)
        if current_idx - last_idx < self.cfg.min_days_between_evolutions:
            return False

        hist = self._surprise_history.get(target, [])
        if len(hist) < 30:
            return False
        recent_ref = hist[-min(len(hist), 180) :]
        adaptive_thresh = max(
            float(np.quantile(recent_ref, self.cfg.surprise_trigger_quantile)),
            self.cfg.surprise_trigger_floor,
        )
        return ema_surprise >= adaptive_thresh

    def _scan_residual_candidates(
        self,
        features: pd.DataFrame,
        regimes: pd.Series,
        residuals: np.ndarray,
        train_start: int,
        train_end: int,
        existing_keys: set[tuple[str, str, int, str]],
        target: str,
        top_k: int = 6,
    ) -> List[Tuple[float, CausalEdge]]:
        """Scan unmodeled cross-market nodes x lags x gates that explain current residuals."""
        reg_vals = regimes.iloc[train_start:train_end].to_numpy()
        y_res = residuals - np.mean(residuals)
        y_norm = float(np.linalg.norm(y_res))
        if y_norm < 1e-8:
            return []

        n = len(y_res)
        scored: List[Tuple[float, CausalEdge]] = []

        for feat_name in features.columns:
            col = features[feat_name].to_numpy(dtype=float)
            for lag in (0, 1, 2):
                if lag == 0:
                    base_x = col[train_start:train_end]
                else:
                    idx_arr = np.arange(train_start, train_end) - lag
                    base_x = np.where(idx_arr >= 0, col[np.clip(idx_arr, 0, len(col) - 1)], 0.0)
                base_x = np.where(np.isfinite(base_x), base_x, 0.0)

                for gate in ("all", "high_vol", "low_vol", "pos_only", "neg_only"):
                    key = (feat_name, target, lag, gate)
                    if key in existing_keys:
                        continue
                    if gate == "all":
                        gx = base_x
                    elif gate == "high_vol":
                        gx = np.where(reg_vals == "high_vol", base_x, 0.0)
                    elif gate == "low_vol":
                        gx = np.where(reg_vals == "low_vol", base_x, 0.0)
                    elif gate == "pos_only":
                        gx = np.maximum(0.0, base_x)
                    else:
                        gx = np.minimum(0.0, base_x)

                    # Require minimum active support for gated edges
                    if np.count_nonzero(np.abs(gx) > 1e-6) < max(18, int(0.15 * n)):
                        continue
                    gx_c = gx - np.mean(gx)
                    gx_norm = float(np.linalg.norm(gx_c))
                    if gx_norm < 1e-8:
                        continue
                    corr = float(np.dot(gx_c, y_res) / (gx_norm * y_norm))
                    t_stat = abs(corr) * math.sqrt(max(n - 2, 1) / max(1.0 - corr**2, 1e-6))
                    if t_stat < 2.25:
                        continue

                    meta = FEATURE_METADATA.get(feat_name, {})
                    sign_txt = "positive" if corr > 0 else "negative"
                    rationale = (
                        f"Discovered via residual autopsy ({meta.get('domain', 'Macro')}): "
                        f"{feat_name} (lag={lag}, gate={gate}) exhibits {sign_txt} causal signal (|t|={t_stat:.2f})"
                    )
                    edge = CausalEdge(
                        edge_id=self._next_edge_id(feat_name, target, lag, gate),
                        source=feat_name,
                        target=target,
                        lag=lag,
                        gate=gate,
                        status="probation",
                        rationale=rationale,
                    )
                    scored.append((t_stat, edge))

        scored.sort(key=lambda item: item[0], reverse=True)
        # Diversify by source feature so one feature doesn't crowd all proposals
        unique_best: List[Tuple[float, CausalEdge]] = []
        seen_src: set[str] = set()
        for t_stat, edge in scored:
            if edge.source in seen_src:
                continue
            seen_src.add(edge.source)
            unique_best.append((t_stat, edge))
            if len(unique_best) >= top_k:
                break
        return unique_best

    def attempt_evolution(
        self,
        model: WorldModel,
        target: str,
        features: pd.DataFrame,
        regimes: pd.Series,
        target_returns: pd.DataFrame,
        current_idx: int,
        date_str: str,
        trigger_surprise: float,
    ) -> Optional[EvolutionEvent]:
        """Run Anomaly Autopsy -> Propose Mutations -> Purged OOS Truth Court -> Promote if passed."""
        # Strictly chronological purged split, ALL observations <= current_idx (inclusive of today's realized close)
        val_end = current_idx + 1
        val_start = val_end - self.cfg.val_window
        train_end = val_start - self.cfg.purge_gap
        train_start = max(0, train_end - self.cfg.lookback_window)
        if train_end - train_start < 45 or val_end - val_start < 20:
            return None

        curr_edges = model.active_edges_for(target)
        y_tgt = target_returns[target]

        baseline_verdict = evaluate_edges_in_truth_court(
            features, regimes, y_tgt, curr_edges, train_start, train_end, val_start, val_end, self.cfg
        )

        # Compute training residuals of current theory for Anomaly Autopsy
        b_tr, w_tr, _, _ = fit_ridge_beliefs(features, regimes, y_tgt, curr_edges, train_start, train_end)
        X_tr = build_design_matrix(features, regimes, curr_edges, train_start, train_end)
        residuals_tr = y_tgt.iloc[train_start:train_end].to_numpy(dtype=float) - X_tr @ np.concatenate([[b_tr], w_tr])

        existing_keys = {e.key() for e in curr_edges}
        residual_candidates = self._scan_residual_candidates(
            features, regimes, residuals_tr, train_start, train_end, existing_keys, target, top_k=5
        )

        # Assemble candidate structural mutations
        proposals: List[Tuple[str, List[CausalEdge], List[CausalEdge], List[CausalEdge], str]] = []

        # 1. PRUNE_FALSIFIED_EDGE: test pruning worst credit edge(s)
        if len(curr_edges) >= 1:
            sorted_by_credit = sorted(curr_edges, key=lambda e: (e.rolling_credit, e.cumulative_credit))
            for bad in sorted_by_credit[: min(2, len(sorted_by_credit))]:
                kept = [e for e in curr_edges if e.edge_id != bad.edge_id]
                proposals.append(
                    (
                        "PRUNE_FALSIFIED_EDGE",
                        kept,
                        [],
                        [bad],
                        f"Falsified & pruned `{bad.source}` -> `{target}` (rolling_credit={bad.rolling_credit:+.3f})",
                    )
                )

        # 2. ADD_CAUSAL_EDGE: add strongest residual-explaining cross-market edge
        if len(curr_edges) < self.cfg.max_edges_per_target:
            for t_stat, cand in residual_candidates:
                proposals.append(
                    (
                        "ADD_CAUSAL_EDGE",
                        list(curr_edges) + [cand],
                        [cand],
                        [],
                        f"Discovered new edge `{cand.source}` (lag={cand.lag}, gate={cand.gate}, |t|={t_stat:.2f}) -> `{target}`",
                    )
                )

        # 3. SPLIT_REGIME_GATE: turn an unconditional `all` edge into a regime-gated edge
        for edge in curr_edges:
            if edge.gate != "all":
                continue
            for new_gate in ("high_vol", "low_vol", "pos_only", "neg_only"):
                if (edge.source, target, edge.lag, new_gate) in existing_keys:
                    continue
                gated_edge = CausalEdge(
                    edge_id=self._next_edge_id(edge.source, target, edge.lag, new_gate),
                    source=edge.source,
                    target=target,
                    lag=edge.lag,
                    gate=new_gate,
                    status="probation",
                    rationale=f"Regime-gated refinement of `{edge.source}` -> `{target}` restricted to `{new_gate}`",
                )
                replaced = [gated_edge if e.edge_id == edge.edge_id else e for e in curr_edges]
                proposals.append(
                    (
                        "SPLIT_REGIME_GATE",
                        replaced,
                        [gated_edge],
                        [edge],
                        f"Refined `{edge.source}` -> `{target}` from `all` to regime gate `{new_gate}`",
                    )
                )

        # 4. REPLACE_FALSIFIED_EDGE: atomic prune worst + add best new residual edge
        if curr_edges and residual_candidates:
            worst = min(curr_edges, key=lambda e: (e.rolling_credit, e.cumulative_credit))
            for t_stat, cand in residual_candidates[:4]:
                swapped = [e for e in curr_edges if e.edge_id != worst.edge_id] + [cand]
                proposals.append(
                    (
                        "REPLACE_FALSIFIED_EDGE",
                        swapped,
                        [cand],
                        [worst],
                        f"Replaced falsified `{worst.source}` with `{cand.source}` (lag={cand.lag}, gate={cand.gate}, |t|={t_stat:.2f})",
                    )
                )

        # Truth Court adjudication: MUST strictly improve MDL objective AND strictly reduce OOS Surprise!
        best_choice = None
        best_verdict = baseline_verdict
        for mut_type, cand_edges, added, pruned, desc in proposals:
            verdict = evaluate_edges_in_truth_court(
                features, regimes, y_tgt, cand_edges, train_start, train_end, val_start, val_end, self.cfg
            )
            improves_surprise = verdict.oos_surprise <= baseline_verdict.oos_surprise - 0.008
            improves_objective = verdict.objective < best_verdict.objective - self.cfg.min_objective_improvement
            if improves_surprise and improves_objective:
                best_verdict = verdict
                best_choice = (mut_type, cand_edges, added, pruned, desc, verdict)

        self._last_evolution_idx[target] = current_idx
        if best_choice is None:
            return None

        mut_type, _, added, pruned, desc, verdict = best_choice
        old_version = model.version
        new_version = old_version + 1
        model.parent_version = old_version
        model.version = new_version
        model.created_date = date_str
        model.creation_reason = desc

        # Apply mutation to model edges (preserve falsified edges in archive with status="falsified"!)
        pruned_ids = {e.edge_id for e in pruned}
        for e in model.edges:
            if e.edge_id in pruned_ids:
                e.status = "falsified"
                e.falsified_version = new_version
                e.falsified_date = date_str

        for new_e in added:
            new_e.born_version = new_version
            new_e.born_date = date_str
            model.edges.append(new_e)

        return EvolutionEvent(
            date=date_str,
            target=target,
            from_version=old_version,
            to_version=new_version,
            trigger_surprise=float(trigger_surprise),
            mutation_type=mut_type,
            summary=desc,
            added_edges=[e.to_dict() for e in added],
            pruned_edges=[e.to_dict() for e in pruned],
            old_objective=baseline_verdict.objective,
            new_objective=verdict.objective,
            oos_surprise_before=baseline_verdict.oos_surprise,
            oos_surprise_after=verdict.oos_surprise,
            oos_sharpe_before=baseline_verdict.oos_sharpe,
            oos_sharpe_after=verdict.oos_sharpe,
            accepted=True,
        )
