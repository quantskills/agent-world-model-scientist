"""Epistemic-Humility Position Sizing and Cost-Aware Shadow Portfolio Simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from world_model_scientist.config import RSIConfig
from world_model_scientist.model.schema import TargetPrediction


@dataclass
class PortfolioMetrics:
    total_return: float
    cagr: float
    annual_vol: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    win_rate: float
    avg_gross_exposure: float
    avg_daily_turnover: float
    total_cost_drag: float
    n_days: int

    def to_dict(self) -> Dict[str, float | int]:
        return {
            "total_return": round(self.total_return, 6),
            "cagr": round(self.cagr, 6),
            "annual_vol": round(self.annual_vol, 6),
            "sharpe": round(self.sharpe, 4),
            "sortino": round(self.sortino, 4),
            "calmar": round(self.calmar, 4),
            "max_drawdown": round(self.max_drawdown, 6),
            "win_rate": round(self.win_rate, 4),
            "avg_gross_exposure": round(self.avg_gross_exposure, 4),
            "avg_daily_turnover": round(self.avg_daily_turnover, 4),
            "total_cost_drag": round(self.total_cost_drag, 6),
            "n_days": self.n_days,
        }


def compute_epistemic_weights(
    predictions: Dict[str, TargetPrediction],
    ema_surprises: Dict[str, float],
    cfg: RSIConfig,
    use_epistemic_humility: bool = True,
    prev_weights: Dict[str, float] | None = None,
    rebalance_smoothing: float = 0.55,
    no_trade_buffer: float = 0.02,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Convert calibrated probabilistic forecasts to risk-budgeted weights with Epistemic Humility Throttle."""
    raw_weights: Dict[str, float] = {}
    humility_factors: Dict[str, float] = {}

    for tgt, pred in predictions.items():
        # Signal-to-noise scaled fractional Kelly weight
        var = max(pred.pred_std**2, 1e-5)
        kelly_raw = 0.011 * (pred.pred_mean / var)
        # Penalize high epistemic/aleatoric uncertainty ratio
        epistemic_penalty = 1.0 / (1.0 + 2.0 * (pred.epistemic_std / max(pred.aleatoric_std, 1e-5)))
        w = kelly_raw * epistemic_penalty

        # Epistemic Humility Throttle: shrink exposure smoothly when model surprise spikes
        ema_s = ema_surprises.get(tgt, cfg.humility_baseline)
        if use_epistemic_humility:
            excess_surprise = max(0.0, ema_s - cfg.humility_baseline)
            humility = math.exp(-cfg.humility_gamma * excess_surprise)
        else:
            humility = 1.0
        humility_factors[tgt] = float(humility)
        w *= humility

        if not cfg.allow_short:
            w = max(0.0, w)
        w = float(np.clip(w, -cfg.max_single_weight, cfg.max_single_weight))

        if prev_weights is not None and tgt in prev_weights:
            pw = prev_weights[tgt]
            blended = rebalance_smoothing * w + (1.0 - rebalance_smoothing) * pw
            if abs(blended - pw) < no_trade_buffer:
                blended = pw
            w = blended
        raw_weights[tgt] = w

    gross = sum(abs(v) for v in raw_weights.values())
    if gross > cfg.max_gross_leverage and gross > 1e-9:
        scale = cfg.max_gross_leverage / gross
        raw_weights = {k: v * scale for k, v in raw_weights.items()}

    return raw_weights, humility_factors


def summarize_portfolio(
    daily_returns: pd.Series,
    gross_exposures: pd.Series,
    turnovers: pd.Series,
    cost_drags: pd.Series,
) -> PortfolioMetrics:
    r = daily_returns.dropna().to_numpy(dtype=float)
    n = len(r)
    if n == 0:
        return PortfolioMetrics(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    equity = np.cumprod(1.0 + r)
    total_return = float(equity[-1] - 1.0)
    years = max(n / 252.0, 1.0 / 252.0)
    cagr = float(equity[-1] ** (1.0 / years) - 1.0) if equity[-1] > 0 else -1.0
    ann_vol = float(np.std(r, ddof=1) * math.sqrt(252.0)) if n > 1 else 0.0
    sharpe = float((np.mean(r) / np.std(r, ddof=1)) * math.sqrt(252.0)) if n > 1 and np.std(r, ddof=1) > 1e-9 else 0.0

    downside = r[r < 0.0]
    down_std = float(np.sqrt(np.mean(downside**2)) * math.sqrt(252.0)) if len(downside) > 0 else 0.0
    sortino = float((np.mean(r) * 252.0) / down_std) if down_std > 1e-9 else 0.0

    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0
    max_dd = float(np.min(dd))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    active_days = r[np.abs(r) > 1e-9]
    win_rate = float(np.mean(active_days > 0.0)) if len(active_days) > 0 else 0.0

    return PortfolioMetrics(
        total_return=total_return,
        cagr=cagr,
        annual_vol=ann_vol,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown=max_dd,
        win_rate=win_rate,
        avg_gross_exposure=float(gross_exposures.mean()),
        avg_daily_turnover=float(turnovers.mean()),
        total_cost_drag=float(cost_drags.sum()),
        n_days=n,
    )
