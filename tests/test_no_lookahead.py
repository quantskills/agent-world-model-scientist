"""Strict zero-lookahead and cross-timezone alignment tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from world_model_scientist.data.feature_builder import build_causal_dataset
from world_model_scientist.data.pandadata_client import RawMarketBundle


def _make_dummy_bundle(n_days: int = 140, seed: int = 7) -> RawMarketBundle:
    rng = np.random.default_rng(seed)
    cn_dates = pd.bdate_range("2024-01-02", periods=n_days)
    us_dates = pd.bdate_range("2024-01-02", periods=n_days)

    def prices(cols):
        rets = rng.normal(0.0002, 0.012, size=(n_days, len(cols)))
        px = 100.0 * np.cumprod(1.0 + rets, axis=0)
        return pd.DataFrame(px, index=cn_dates, columns=cols)

    cn_eq = prices(["CSI300", "CSI1000", "DIVIDEND", "CHINEXT", "CN_BOND"])
    cn_amt = pd.DataFrame(rng.uniform(1e9, 5e9, size=(n_days, 5)), index=cn_dates, columns=cn_eq.columns)
    cn_cmd = prices(["GOLD", "COPPER", "CRUDE", "REBAR", "IRON_ORE", "SILVER"])
    cn_oi = pd.DataFrame(rng.uniform(1e5, 3e5, size=(n_days, 6)), index=cn_dates, columns=cn_cmd.columns)
    us_px = prices(["US_SPY", "US_QQQ", "US_IWM", "US_TLT", "US_UUP", "US_GLD", "US_USO", "US_FXI"])
    us_px.index = us_dates
    us_vol = pd.DataFrame(rng.uniform(1e6, 5e6, size=(n_days, 8)), index=us_dates, columns=us_px.columns)

    return RawMarketBundle(
        cn_equity_close=cn_eq,
        cn_equity_amount=cn_amt,
        cn_commodity_close=cn_cmd,
        cn_commodity_oi=cn_oi,
        us_etf_close=us_px,
        us_etf_volume=us_vol,
        source_name="unit_test_bundle",
    )


def test_us_timezone_strictly_before_cn_date() -> None:
    bundle = _make_dummy_bundle()
    ds = build_causal_dataset(bundle, targets=["CSI300", "GOLD", "US_QQQ"])
    assert (ds.us_alignment_audit["visible_us_date"] < ds.us_alignment_audit["cn_date"]).all()


def test_mutating_future_prices_does_not_affect_past_features() -> None:
    """Zero-lookahead invariance test: shocking prices on day T+1..end must leave features[<=T] identical."""
    bundle_a = _make_dummy_bundle(n_days=140, seed=11)
    bundle_b = _make_dummy_bundle(n_days=140, seed=11)

    shock_idx = 110
    bundle_b.cn_equity_close.iloc[shock_idx:] *= 2.5
    bundle_b.cn_commodity_close.iloc[shock_idx:] *= 0.4
    bundle_b.us_etf_close.iloc[shock_idx:] *= 1.9

    ds_a = build_causal_dataset(bundle_a, targets=["CSI300", "GOLD", "US_QQQ"])
    ds_b = build_causal_dataset(bundle_b, targets=["CSI300", "GOLD", "US_QQQ"])

    cutoff_date = bundle_a.cn_equity_close.index[shock_idx]
    # On cutoff_date itself, features MUST NOT see the price shock on cutoff_date!
    mask = ds_a.dates <= cutoff_date
    np.testing.assert_allclose(
        ds_a.features.loc[mask].to_numpy(),
        ds_b.features.loc[mask].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )
    assert (ds_a.regimes.loc[mask] == ds_b.regimes.loc[mask]).all()
