"""Synthetic regime-shifting causal market generator strictly for unit tests & offline verification.

Design:
- Regime 1 (days 0..279): Prior textbook causal drivers dominate (e.g. us_qqq_ret1 -> CSI300, us_uup_ret5 -> GOLD).
- Regime 2 (days 280..559): Structural regime break! Old edges flip or die; hidden cross-market drivers
  (cmd_copper_gold -> CSI300, cmd_crude_shock -> GOLD, cn_bond_bid -> CSI1000) take over with strong signal.
This allows unit tests to mathematically verify that the Scientist RSI engine:
  (a) detects the surprise spike after day 280,
  (b) falsifies and prunes dead edges,
  (c) discovers the newly active hidden causal edges under Purged OOS Truth Court validation.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from world_model_scientist.data.feature_builder import CausalDataset, FEATURE_METADATA


def generate_synthetic_regime_shift_dataset(
    n_days: int = 560,
    break_day: int = 280,
    seed: int = 42,
    targets: List[str] | None = None,
) -> CausalDataset:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-03", periods=n_days)
    target_list = targets or ["CSI300", "CSI1000", "DIVIDEND", "GOLD", "COPPER", "US_QQQ"]

    feat_names = list(FEATURE_METADATA.keys())
    raw_mat = rng.normal(0.0, 1.0, size=(n_days, len(feat_names)))
    # Add realistic AR(1) persistence on macro momentum nodes
    for j in range(len(feat_names)):
        phi = 0.25 if j % 2 == 0 else 0.10
        for t in range(1, n_days):
            raw_mat[t, j] = phi * raw_mat[t - 1, j] + np.sqrt(1 - phi**2) * raw_mat[t, j]

    features = pd.DataFrame(raw_mat, index=dates, columns=feat_names).clip(-3.5, 3.5)

    # Volatility regime (high_vol cluster around regime break)
    regimes = pd.Series("normal", index=dates, name="regime")
    regimes.iloc[break_day - 15 : break_day + 55] = "high_vol"
    regimes.iloc[60:140] = "low_vol"

    all_known = set(target_list) | {"CSI300", "CSI1000", "DIVIDEND", "GOLD", "COPPER", "US_QQQ"}
    ret_df = pd.DataFrame(index=dates, columns=target_list, dtype=float)
    eps = {tgt: rng.normal(0.0, 0.0085, size=n_days) for tgt in sorted(all_known)}

    for t in range(n_days):
        f = features.iloc[t]
        if t < break_day:
            # Regime 1: prior edges work
            r_300 = 0.0055 * f["us_qqq_ret1"] + 0.0040 * f["us_fxi_gap"] + eps["CSI300"][t]
            r_1000 = 0.0055 * f["cn_turnover_z"] + eps["CSI1000"][t]
            r_div = 0.0045 * f["cn_bond_bid"] + eps["DIVIDEND"][t]
            r_gold = -0.0050 * f["us_uup_ret5"] + 0.0040 * f["us_tlt_ret5"] + eps["GOLD"][t]
            r_cu = 0.0050 * f["cmd_ferrous_pulse"] + eps["COPPER"][t]
            r_qqq = 0.0045 * f["us_tlt_ret5"] + eps["US_QQQ"][t]
        else:
            # Regime 2: structural shift! Old edges die/invert; new hidden causal drivers dominate
            r_300 = -0.0020 * f["us_qqq_ret1"] + 0.0068 * f["cmd_copper_gold"] + 0.0048 * f["cn_bond_bid"] + eps["CSI300"][t]
            r_1000 = -0.0015 * f["cn_turnover_z"] + 0.0072 * f["cn_size_spread"] + 0.0045 * f["us_small_large"] + eps["CSI1000"][t]
            r_div = 0.0062 * f["cn_defense_spread"] - 0.0042 * f["us_qqq_mom5"] + eps["DIVIDEND"][t]
            r_gold = 0.0065 * f["cmd_crude_shock"] + 0.0055 * f["cmd_gold_mom10"] + eps["GOLD"][t]
            r_cu = 0.0068 * f["cmd_ag_au_ratio"] + 0.0048 * f["us_qqq_mom5"] + eps["COPPER"][t]
            r_qqq = 0.0065 * f["us_qqq_mom5"] - 0.0052 * f["us_spy_vol20"] + eps["US_QQQ"][t]

        mapping = {
            "CSI300": r_300,
            "CSI1000": r_1000,
            "DIVIDEND": r_div,
            "GOLD": r_gold,
            "COPPER": r_cu,
            "US_QQQ": r_qqq,
        }
        for tgt in target_list:
            ret_df.iloc[t, ret_df.columns.get_loc(tgt)] = mapping.get(tgt, eps[tgt][t])

    us_audit = pd.DataFrame(
        {"cn_date": dates, "visible_us_date": dates - pd.Timedelta(days=1)},
        index=dates,
    )
    return CausalDataset(
        dates=dates,
        features=features,
        raw_features=features.copy(),
        target_returns=ret_df.astype(float),
        regimes=regimes,
        source_name="synthetic_regime_shift",
        feature_meta=FEATURE_METADATA,
        us_alignment_audit=us_audit,
    )
