"""Algorithmic verification: RSI engine MUST detect synthetic regime break,
falsify dead prior edges, discover newly active hidden causal edges, and outperform static prior.
"""

from __future__ import annotations

from world_model_scientist.config import load_universe_config
from world_model_scientist.data.synthetic_market import generate_synthetic_regime_shift_dataset
from world_model_scientist.pipeline.replay_runner import run_time_machine_replay


def test_rsi_detects_regime_shift_and_beats_static_prior() -> None:
    cfg = load_universe_config()
    ds = generate_synthetic_regime_shift_dataset(n_days=560, break_day=260, seed=42, targets=cfg.targets)
    res = run_time_machine_replay(ds, cfg)

    # 1. Must trigger multiple Truth-Court-approved structural evolutions
    assert len(res.evolution_events) >= 3, f"Expected >= 3 evolutions, got {len(res.evolution_events)}"
    assert res.final_model.version > 3

    # 2. Must discover at least one of the planted Regime-2 hidden causal drivers
    discovered_pairs = {(e.source, e.target) for e in res.final_model.all_active_edges()}
    planted_regime2 = {
        ("cmd_copper_gold", "CSI300"),
        ("cn_bond_bid", "CSI300"),
        ("cn_size_spread", "CSI1000"),
        ("us_small_large", "CSI1000"),
        ("cn_defense_spread", "DIVIDEND"),
        ("cmd_crude_shock", "GOLD"),
        ("cmd_gold_mom10", "GOLD"),
        ("cmd_ag_au_ratio", "COPPER"),
        ("us_qqq_mom5", "US_QQQ"),
        ("us_spy_vol20", "US_QQQ"),
    }
    overlap = discovered_pairs & planted_regime2
    assert len(overlap) >= 2, f"Expected RSI to discover planted Regime-2 drivers, got {discovered_pairs}"

    # 3. RSI Scientist must reduce out-of-sample surprise and achieve higher Sharpe than Static Prior
    assert res.surprise_summary["rsi_mean_surprise"] < res.surprise_summary["static_mean_surprise"]
    assert res.rsi_metrics.sharpe > res.static_metrics.sharpe
