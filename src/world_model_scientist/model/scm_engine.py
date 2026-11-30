"""Executable Structural Causal Model inference, dual surprise computation,
leave-one-edge-out credit assignment, and online Bayesian / RLS belief updating.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from world_model_scientist.model.schema import CausalEdge, TargetAudit, TargetPrediction, WorldModel


def evaluate_edge_feature(
    features: pd.DataFrame,
    regimes: pd.Series,
    idx: int,
    edge: CausalEdge,
) -> float:
    """Compute strictly causal gated feature value phi_e(x_{u, idx - lag}, R_{idx})."""
    src_idx = idx - edge.lag
    if src_idx < 0 or edge.source not in features.columns:
        return 0.0
    val = float(features.iloc[src_idx][edge.source])
    if not np.isfinite(val):
        return 0.0
    regime = str(regimes.iloc[idx])
    if edge.gate == "all":
        return val
    if edge.gate == "high_vol":
        return val if regime == "high_vol" else 0.0
    if edge.gate == "low_vol":
        return val if regime == "low_vol" else 0.0
    if edge.gate == "pos_only":
        return max(0.0, val)
    if edge.gate == "neg_only":
        return min(0.0, val)
    return val


def build_design_matrix(
    features: pd.DataFrame,
    regimes: pd.Series,
    edges: Sequence[CausalEdge],
    start_idx: int,
    end_idx: int,
) -> np.ndarray:
    """Construct design matrix [1, phi_1, ..., phi_k] for indices [start_idx, end_idx)."""
    n_rows = end_idx - start_idx
    n_cols = 1 + len(edges)
    X = np.zeros((n_rows, n_cols), dtype=float)
    X[:, 0] = 1.0
    reg_vals = regimes.iloc[start_idx:end_idx].to_numpy()
    for j, edge in enumerate(edges, start=1):
        if edge.source not in features.columns:
            continue
        col_series = features[edge.source].to_numpy(dtype=float)
        if edge.lag == 0:
            raw = col_series[start_idx:end_idx]
        else:
            raw = np.zeros(n_rows, dtype=float)
            for row_i, t in enumerate(range(start_idx, end_idx)):
                src_t = t - edge.lag
                if src_t >= 0:
                    raw[row_i] = col_series[src_t]
        raw = np.where(np.isfinite(raw), raw, 0.0)
        if edge.gate == "high_vol":
            raw = np.where(reg_vals == "high_vol", raw, 0.0)
        elif edge.gate == "low_vol":
            raw = np.where(reg_vals == "low_vol", raw, 0.0)
        elif edge.gate == "pos_only":
            raw = np.maximum(0.0, raw)
        elif edge.gate == "neg_only":
            raw = np.minimum(0.0, raw)
        X[:, j] = raw
    return X


def fit_ridge_beliefs(
    features: pd.DataFrame,
    regimes: pd.Series,
    target_returns: pd.Series,
    edges: Sequence[CausalEdge],
    start_idx: int,
    end_idx: int,
    ridge_alpha: float = 32.0,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Fit Bayesian Ridge posterior (intercept, weights, param_variances, aleatoric_var)."""
    y = target_returns.iloc[start_idx:end_idx].to_numpy(dtype=float)
    X = build_design_matrix(features, regimes, edges, start_idx, end_idx)
    n, k = X.shape
    reg = np.eye(k) * ridge_alpha
    reg[0, 0] = 4.0  # regularized drift intercept

    xtx = X.T @ X + reg
    xty = X.T @ y
    beta = np.linalg.solve(xtx, xty)
    resid = y - X @ beta
    dof = max(n - k, 1)
    sigma2 = float(np.sum(resid**2) / dof)
    sigma2 = float(np.clip(sigma2, 1e-6, 0.04))

    cov = sigma2 * np.linalg.inv(xtx)
    param_var = np.clip(np.diag(cov)[1:], 1e-8, 0.01)
    # Clip extreme weights for financial stability
    weights = np.clip(beta[1:], -0.015, 0.015)
    intercept = float(np.clip(beta[0], -0.003, 0.003))
    return intercept, weights, param_var, sigma2


def gaussian_crps(y: float | np.ndarray, mu: float | np.ndarray, sigma: float | np.ndarray) -> float | np.ndarray:
    """Strictly proper Continuous Ranked Probability Score (CRPS) for Gaussian forecasts N(mu, sigma^2)."""
    s = np.maximum(sigma, 1e-6)
    z = (y - mu) / s
    crps = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / math.sqrt(math.pi))
    return float(crps) if np.ndim(crps) == 0 else crps


class SCMEngine:
    """Online Bayesian / Kalman execution engine for a versioned WorldModel."""

    def __init__(
        self,
        model: WorldModel,
        rls_forgetting: float = 0.97,
        surprise_ema_alpha: float = 0.15,
    ) -> None:
        self.model = model
        self.rls_forgetting = rls_forgetting
        self.surprise_ema_alpha = surprise_ema_alpha
        self.ema_surprise: Dict[str, float] = {t: 0.75 for t in model.targets}
        self.mkt_var: Dict[str, float] = {t: 1.5e-4 for t in model.targets}
        self._cov: Dict[str, np.ndarray] = {}
        self._init_covariances()

    def _init_covariances(self) -> None:
        for tgt in self.model.targets:
            edges = self.model.active_edges_for(tgt)
            k = 1 + len(edges)
            diag = [1e-5] + [max(e.variance, 1e-6) for e in edges]
            self._cov[tgt] = np.diag(diag)

    def calibrate_on_history(
        self,
        features: pd.DataFrame,
        regimes: pd.Series,
        target_returns: pd.DataFrame,
        start_idx: int,
        end_idx: int,
        target: str | None = None,
    ) -> None:
        """Calibrate posterior edge weights on strictly past data [start_idx, end_idx)."""
        targets = [target] if target is not None else list(self.model.targets)
        for tgt in targets:
            edges = self.model.active_edges_for(tgt)
            b, w, pvar, sigma2 = fit_ridge_beliefs(
                features, regimes, target_returns[tgt], edges, start_idx, end_idx
            )
            self.model.intercepts[tgt] = b
            self.model.aleatoric_var[tgt] = sigma2
            if target is None:
                y_hist = target_returns[tgt].iloc[start_idx:end_idx].to_numpy(dtype=float)
                self.mkt_var[tgt] = float(np.clip(np.mean(y_hist**2), 1e-6, 0.04))
            for edge, wi, vi in zip(edges, w, pvar):
                edge.weight = float(wi)
                edge.variance = float(vi)
            self._cov[tgt] = np.diag([1e-5] + [float(v) for v in pvar])

    def sync_target_structure(
        self,
        target: str,
        features: pd.DataFrame,
        regimes: pd.Series,
        target_returns: pd.DataFrame,
        start_idx: int,
        end_idx: int,
    ) -> None:
        """Re-calibrate a target after structural graph mutation while preserving live EWMA volatility."""
        prev_aleatoric = self.model.aleatoric_var.get(target)
        self.calibrate_on_history(features, regimes, target_returns, start_idx, end_idx, target=target)
        if prev_aleatoric is not None:
            # Blend with live EWMA variance so a high-vol regime evolution never resets pred_std downward
            self.model.aleatoric_var[target] = float(max(prev_aleatoric, self.model.aleatoric_var[target]))

    def predict_day(
        self,
        features: pd.DataFrame,
        regimes: pd.Series,
        idx: int,
        date_str: str,
    ) -> Dict[str, TargetPrediction]:
        """Emit falsifiable probabilistic forecasts for every target BEFORE day idx open."""
        regime = str(regimes.iloc[idx])
        preds: Dict[str, TargetPrediction] = {}
        for tgt in self.model.targets:
            edges = self.model.active_edges_for(tgt)
            intercept = float(self.model.intercepts.get(tgt, 0.0))
            aleatoric_var = float(self.model.aleatoric_var.get(tgt, 1.5e-4))
            contribs: Dict[str, float] = {}
            phi_vec = [1.0]
            mu = intercept
            for edge in edges:
                phi = evaluate_edge_feature(features, regimes, idx, edge)
                c = edge.weight * phi
                contribs[edge.edge_id] = float(c)
                mu += c
                phi_vec.append(phi)

            x = np.array(phi_vec, dtype=float)
            P = self._cov.get(tgt)
            if P is None or P.shape[0] != len(x):
                P = np.diag([1e-5] + [max(e.variance, 1e-6) for e in edges])
                self._cov[tgt] = P
            epistemic_var = float(max(0.0, x @ P @ x))
            total_var = max(aleatoric_var + epistemic_var, 1e-6)
            pred_std = math.sqrt(total_var)
            z = float(np.clip(mu / pred_std, -3.0, 3.0))
            prob_up = float(np.clip(norm.cdf(z), 0.05, 0.95))

            preds[tgt] = TargetPrediction(
                date=date_str,
                target=tgt,
                model_version=self.model.version,
                regime=regime,
                pred_mean=float(mu),
                pred_std=pred_std,
                aleatoric_std=math.sqrt(max(aleatoric_var, 1e-8)),
                epistemic_std=math.sqrt(max(epistemic_var, 0.0)),
                prob_up=prob_up,
                edge_contributions=contribs,
            )
        return preds

    def observe_and_update(
        self,
        features: pd.DataFrame,
        regimes: pd.Series,
        idx: int,
        predictions: Dict[str, TargetPrediction],
        realized_returns: Dict[str, float],
        update_beliefs: bool = True,
    ) -> Dict[str, TargetAudit]:
        """Compute post-close surprise, assign edge credit, and run online Kalman belief update."""
        audits: Dict[str, TargetAudit] = {}
        for tgt, pred in predictions.items():
            r = float(realized_returns[tgt])
            y_up = 1.0 if r > 0.0 else 0.0
            p = float(np.clip(pred.prob_up, 0.02, 0.98))
            info_surprise = float(-(y_up * math.log(p) + (1.0 - y_up) * math.log(1.0 - p)))
            brier = float((p - y_up) ** 2)
            mkt_std = math.sqrt(max(self.mkt_var.get(tgt, 1.5e-4), 1e-6))
            crps_val = float(gaussian_crps(r, pred.pred_mean, pred.pred_std))
            struct_surprise = float(math.sqrt(2.0) * crps_val / max(mkt_std, 1e-5))
            composite = float(0.5 * info_surprise + 0.5 * min(struct_surprise, 4.0))

            prev_ema = self.ema_surprise.get(tgt, 0.75)
            new_ema = self.surprise_ema_alpha * composite + (1.0 - self.surprise_ema_alpha) * prev_ema
            self.ema_surprise[tgt] = float(new_ema)

            edges = self.model.active_edges_for(tgt)
            full_err_sq = (r - pred.pred_mean) ** 2
            edge_credits: Dict[str, float] = {}
            phi_vec = [1.0]
            for edge in edges:
                phi = evaluate_edge_feature(features, regimes, idx, edge)
                phi_vec.append(phi)
                c = pred.edge_contributions.get(edge.edge_id, 0.0)
                err_without = (r - (pred.pred_mean - c)) ** 2
                # Normalized counterfactual squared-error reduction
                credit = float((err_without - full_err_sq) / max(pred.pred_std**2, 1e-6))
                edge_credits[edge.edge_id] = credit
                if update_beliefs:
                    edge.observations += 1
                    edge.cumulative_credit += credit
                    edge.rolling_credit = 0.92 * edge.rolling_credit + 0.08 * credit
                    if c != 0.0 and (c * r > 0.0):
                        edge.hit_count += 1
                    if edge.status == "probation" and edge.observations >= 15 and edge.rolling_credit >= 0.0:
                        edge.status = "active"

            direction_hit = bool((pred.pred_mean >= 0.0 and r >= 0.0) or (pred.pred_mean < 0.0 and r < 0.0))

            # Bounded online Kalman belief update (only when update_beliefs=True)
            if update_beliefs:
                x = np.array(phi_vec, dtype=float)
                beta = np.array([self.model.intercepts.get(tgt, 0.0)] + [e.weight for e in edges], dtype=float)
                P = self._cov.get(tgt)
                if P is None or P.shape[0] != len(x):
                    P = np.diag([1e-5] + [max(e.variance, 1e-6) for e in edges])
                r_var = max(self.model.aleatoric_var.get(tgt, 1.5e-4), 1e-6)
                prior_var = float(np.clip(r_var / 32.0, 1e-7, 2.5e-5))
                q_drift = (1.0 - self.rls_forgetting) * prior_var
                P_pred = P + np.eye(len(x)) * q_drift
                # Cap covariance at Bayesian Ridge prior so dormant gated edges never diverge
                np.fill_diagonal(P_pred, np.minimum(np.diag(P_pred), prior_var))

                Px = P_pred @ x
                denom = r_var + float(x @ Px)
                k_gain = Px / max(denom, 1e-9)
                innov = float(np.clip(r - float(x @ beta), -3.5 * pred.pred_std, 3.5 * pred.pred_std))
                beta_new = beta + k_gain * innov
                P_new = P_pred - np.outer(k_gain, Px)
                diag_cap = np.clip(np.diag(P_new), 1e-8, prior_var)
                np.fill_diagonal(P_new, diag_cap)
                self._cov[tgt] = P_new

                self.model.intercepts[tgt] = float(np.clip(beta_new[0], -0.003, 0.003))
                for edge, wi, vi in zip(edges, beta_new[1:], diag_cap[1:]):
                    edge.weight = float(np.clip(wi, -0.015, 0.015))
                    edge.variance = float(vi)

            # Update causal EWMA variances strictly post-close
            r_var_curr = max(self.model.aleatoric_var.get(tgt, 1.5e-4), 1e-6)
            new_aleatoric = 0.94 * r_var_curr + 0.06 * min((r - pred.pred_mean) ** 2, 0.02)
            self.model.aleatoric_var[tgt] = float(np.clip(new_aleatoric, 1e-6, 0.04))

            mkt_var_curr = max(self.mkt_var.get(tgt, 1.5e-4), 1e-6)
            new_mkt_var = 0.94 * mkt_var_curr + 0.06 * min(r**2, 0.02)
            self.mkt_var[tgt] = float(np.clip(new_mkt_var, 1e-6, 0.04))

            audits[tgt] = TargetAudit(
                date=pred.date,
                target=tgt,
                model_version=pred.model_version,
                realized_return=r,
                pred_mean=pred.pred_mean,
                pred_std=pred.pred_std,
                prob_up=p,
                info_surprise=info_surprise,
                brier_score=brier,
                struct_surprise=struct_surprise,
                composite_surprise=composite,
                ema_surprise=float(new_ema),
                direction_hit=direction_hit,
                edge_credits=edge_credits,
            )
        return audits
