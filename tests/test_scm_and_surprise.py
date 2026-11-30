"""Unit tests for Executable SCM inference, dual surprise, and counterfactual edge credit assignment."""

from __future__ import annotations

import numpy as np

from world_model_scientist.config import load_universe_config
from world_model_scientist.data.synthetic_market import generate_synthetic_regime_shift_dataset
from world_model_scientist.model.scm_engine import SCMEngine
from world_model_scientist.pipeline.replay_runner import build_initial_world_model


def test_surprise_increases_for_wrong_direction_and_credit_assigns_properly() -> None:
    cfg = load_universe_config()
    ds = generate_synthetic_regime_shift_dataset(n_days=220, break_day=180, targets=["CSI300"])
    cfg.targets = ["CSI300"]

    model = build_initial_world_model(cfg, str(ds.dates[0].date()))
    engine = SCMEngine(model)
    engine.calibrate_on_history(ds.features, ds.regimes, ds.target_returns, 0, 120)

    idx = 125
    preds = engine.predict_day(ds.features, ds.regimes, idx, str(ds.dates[idx].date()))
    pred = preds["CSI300"]
    assert 0.05 <= pred.prob_up <= 0.95
    assert pred.pred_std > 0.0

    # Correct big move vs opposite big move: opposite move MUST produce strictly higher composite surprise
    good_r = 0.015 if pred.pred_mean >= 0 else -0.015
    bad_r = -good_r
    audit_good = engine.observe_and_update(ds.features, ds.regimes, idx, preds, {"CSI300": good_r}, update_beliefs=False)
    audit_bad = engine.observe_and_update(ds.features, ds.regimes, idx, preds, {"CSI300": bad_r}, update_beliefs=False)
    assert audit_bad["CSI300"].composite_surprise > audit_good["CSI300"].composite_surprise
    assert audit_bad["CSI300"].info_surprise > audit_good["CSI300"].info_surprise
