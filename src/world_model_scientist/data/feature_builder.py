"""Strictly point-in-time cross-market feature builder with explicit US-to-CN timezone alignment.

Zero-Lookahead Contract:
- Master calendar is China trading days T.
- Every row `features.loc[T]` contains ONLY information observable BEFORE China market open on day T:
  1. China equity & commodity features are computed through close of T-1 (shifted by 1 CN trading day).
  2. US ETF features are aligned via backward merge_asof with `allow_exact_matches=False`,
     so US session `d_us` is mapped to CN day `T` iff `d_us < T`.
- Every row `target_returns.loc[T]` is strictly the realized return AFTER day T open:
  1. China equity & commodity targets: close(T) / close(T-1) - 1.
  2. US ETF targets (e.g., US_QQQ): next US session strictly AFTER the last visible US session
     `d_us < T`, i.e., close(d_us_next) / close(d_us_prev) - 1 where `d_us_next >= T` and `d_us_prev < T`.
     On US holidays where no new US session occurs on day T, US target return is 0.0 (no tradeable move).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from world_model_scientist.data.pandadata_client import RawMarketBundle


FEATURE_METADATA: Dict[str, Dict[str, str]] = {
    "us_qqq_ret1": {"domain": "US", "label_zh": "纳指100隔夜收益", "desc": "Prior US session QQQ 1d return"},
    "us_qqq_mom5": {"domain": "US", "label_zh": "纳指100五日动量", "desc": "Prior US QQQ 5d cumulative return"},
    "us_spy_vol20": {"domain": "US", "label_zh": "标普20日波动体制", "desc": "Prior US SPY 20d realized vol z-score"},
    "us_tlt_ret5": {"domain": "US", "label_zh": "20年美债五日动量", "desc": "Prior US TLT 5d return (falling yields = positive)"},
    "us_uup_ret5": {"domain": "US", "label_zh": "美元指数五日动量", "desc": "Prior US UUP 5d return (USD tightening)"},
    "us_fxi_gap": {"domain": "US", "label_zh": "海外中国FXI隔夜溢价", "desc": "Offshore FXI prior return minus onshore CSI300 prior return"},
    "us_small_large": {"domain": "US", "label_zh": "美股大小盘剪刀差", "desc": "Prior US IWM minus SPY 5d return"},
    "cmd_copper_gold": {"domain": "Commodity", "label_zh": "铜金比五日变动", "desc": "Copper minus Gold 5d return (global growth vs safe-haven)"},
    "cmd_crude_shock": {"domain": "Commodity", "label_zh": "原油五日通胀冲击", "desc": "INE Crude Oil 5d return"},
    "cmd_gold_mom10": {"domain": "Commodity", "label_zh": "沪金十日趋势动量", "desc": "SHFE Gold 10d trend momentum"},
    "cmd_ferrous_pulse": {"domain": "Commodity", "label_zh": "黑色系内需脉冲", "desc": "Average 5d return of Rebar and Iron Ore"},
    "cmd_ag_au_ratio": {"domain": "Commodity", "label_zh": "金银比弹性变动", "desc": "Silver minus Gold 5d return"},
    "cmd_oi_pressure": {"domain": "Commodity", "label_zh": "大宗持仓量情绪脉冲", "desc": "Copper+Gold open interest 5d change z-score"},
    "cn_size_spread": {"domain": "CN", "label_zh": "A股大小盘风格差", "desc": "CSI1000 minus CSI300 5d return"},
    "cn_defense_spread": {"domain": "CN", "label_zh": "红利vs创业板防御度", "desc": "Dividend minus ChiNext 5d return"},
    "cn_turnover_z": {"domain": "CN", "label_zh": "A股成交额流动性Z值", "desc": "20d z-score of CSI300+CSI1000 turnover"},
    "cn_vol_regime": {"domain": "CN", "label_zh": "A股内部波动体制", "desc": "CSI300 20d realized volatility z-score"},
    "cn_rsi_stretch": {"domain": "CN", "label_zh": "沪深300五日拉伸张力", "desc": "Short-term RSI-style mean-reversion tension on CSI300"},
    "cn_bond_bid": {"domain": "CN", "label_zh": "中国十年国债买盘动量", "desc": "China 10Y CGB ETF 5d return (equity-bond seesaw)"},
}


@dataclass
class CausalDataset:
    """Aligned strictly point-in-time feature matrix, forward target returns, and regime series."""

    dates: pd.DatetimeIndex
    features: pd.DataFrame  # standardized rolling causal features known BEFORE day T open
    raw_features: pd.DataFrame  # unstandardized causal features known BEFORE day T open
    target_returns: pd.DataFrame  # realized returns on day T (strictly AFTER features)
    regimes: pd.Series  # causal market volatility regime known BEFORE day T open: low_vol/normal/high_vol
    source_name: str
    feature_meta: Dict[str, Dict[str, str]]
    us_alignment_audit: pd.DataFrame  # maps CN date T -> visible_us_date (< T) for leakage audit


def _rolling_zscore(s: pd.Series, window: int = 60, clip: float = 3.5) -> pd.Series:
    mean = s.rolling(window, min_periods=20).mean()
    std = s.rolling(window, min_periods=20).std().replace(0.0, np.nan)
    z = (s - mean) / std
    return z.clip(-clip, clip)


def _wilder_rsi_centered(close: pd.Series, period: int = 5) -> pd.Series:
    diff = close.diff()
    up = diff.clip(lower=0.0)
    down = (-diff).clip(lower=0.0)
    avg_up = up.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_down = down.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_up / avg_down.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return (rsi - 50.0) / 25.0


def build_causal_dataset(
    bundle: RawMarketBundle,
    targets: List[str],
    zscore_window: int = 60,
) -> CausalDataset:
    """Build strictly causal cross-market features and next-session target returns."""
    cn_eq = bundle.cn_equity_close.sort_index().ffill()
    cn_amt = bundle.cn_equity_amount.sort_index().reindex(cn_eq.index).ffill()
    cn_cmd = bundle.cn_commodity_close.sort_index().reindex(cn_eq.index).ffill()
    cn_oi = bundle.cn_commodity_oi.sort_index().reindex(cn_eq.index).ffill()
    us_close = bundle.us_etf_close.sort_index().ffill()

    cn_dates = cn_eq.index

    # --- 1. Compute US features strictly on the US calendar first ---
    us_ret1 = us_close.pct_change(1)
    us_ret5 = us_close.pct_change(5)
    us_raw = pd.DataFrame(index=us_close.index)
    us_raw["us_qqq_ret1"] = us_ret1["US_QQQ"]
    us_raw["us_qqq_mom5"] = us_ret5["US_QQQ"]
    us_raw["us_spy_vol20"] = us_ret1["US_SPY"].rolling(20, min_periods=10).std() * np.sqrt(252.0)
    us_raw["us_tlt_ret5"] = us_ret5["US_TLT"]
    us_raw["us_uup_ret5"] = us_ret5["US_UUP"]
    us_raw["us_fxi_ret1"] = us_ret1["US_FXI"]
    us_raw["us_small_large"] = us_ret5["US_IWM"] - us_ret5["US_SPY"]
    us_raw["us_session_date"] = us_close.index

    # Strict cross-timezone backward alignment: visible US date MUST satisfy d_us < T
    cn_frame = pd.DataFrame({"cn_date": cn_dates})
    us_frame = us_raw.reset_index().rename(columns={"date": "us_date"})
    if "us_date" not in us_frame.columns:
        us_frame = us_frame.rename(columns={us_frame.columns[0]: "us_date"})
    aligned_us = pd.merge_asof(
        cn_frame.sort_values("cn_date"),
        us_frame.sort_values("us_date"),
        left_on="cn_date",
        right_on="us_date",
        direction="backward",
        allow_exact_matches=False,
    ).set_index("cn_date")

    us_audit = pd.DataFrame(
        {"cn_date": cn_dates, "visible_us_date": aligned_us["us_session_date"].values},
        index=cn_dates,
    )

    # --- 2. Compute China equity & commodity features on CN calendar, then shift(1) ---
    # Everything in `cn_raw_eod.loc[t]` is known at close of CN day `t`,
    # so `cn_raw_eod.shift(1).loc[T]` is strictly known before CN open on day `T`.
    cn_ret1 = cn_eq.pct_change(1)
    cn_ret5 = cn_eq.pct_change(5)
    cmd_ret5 = cn_cmd.pct_change(5)
    cmd_ret10 = cn_cmd.pct_change(10)

    cn_raw_eod = pd.DataFrame(index=cn_dates)
    cn_raw_eod["cmd_copper_gold"] = cmd_ret5["COPPER"] - cmd_ret5["GOLD"]
    cn_raw_eod["cmd_crude_shock"] = cmd_ret5["CRUDE"]
    cn_raw_eod["cmd_gold_mom10"] = cmd_ret10["GOLD"]
    cn_raw_eod["cmd_ferrous_pulse"] = 0.5 * (cmd_ret5["REBAR"] + cmd_ret5["IRON_ORE"])
    cn_raw_eod["cmd_ag_au_ratio"] = cmd_ret5["SILVER"] - cmd_ret5["GOLD"]

    oi_total = cn_oi[["COPPER", "GOLD"]].sum(axis=1)
    cn_raw_eod["cmd_oi_pressure"] = np.log1p(oi_total.clip(lower=0.0)).diff(5)

    cn_raw_eod["cn_size_spread"] = cn_ret5["CSI1000"] - cn_ret5["CSI300"]
    cn_raw_eod["cn_defense_spread"] = cn_ret5["DIVIDEND"] - cn_ret5["CHINEXT"]
    turnover_total = cn_amt[["CSI300", "CSI1000"]].sum(axis=1)
    cn_raw_eod["cn_turnover_z"] = np.log1p(turnover_total.clip(lower=0.0))
    cn_raw_eod["cn_vol_regime"] = cn_ret1["CSI300"].rolling(20, min_periods=10).std() * np.sqrt(252.0)
    cn_raw_eod["cn_rsi_stretch"] = _wilder_rsi_centered(cn_eq["CSI300"], period=5)
    cn_raw_eod["cn_bond_bid"] = cn_ret5["CN_BOND"] if "CN_BOND" in cn_ret5.columns else 0.0
    cn_raw_eod["cn_csi300_ret1"] = cn_ret1["CSI300"]

    cn_pre_open = cn_raw_eod.shift(1)

    # Combine pre-open features strictly visible BEFORE day T open
    raw_features = pd.DataFrame(index=cn_dates)
    for col in ("us_qqq_ret1", "us_qqq_mom5", "us_spy_vol20", "us_tlt_ret5", "us_uup_ret5", "us_small_large"):
        raw_features[col] = aligned_us[col]
    raw_features["us_fxi_gap"] = aligned_us["us_fxi_ret1"] - cn_pre_open["cn_csi300_ret1"]

    for col in (
        "cmd_copper_gold",
        "cmd_crude_shock",
        "cmd_gold_mom10",
        "cmd_ferrous_pulse",
        "cmd_ag_au_ratio",
        "cmd_oi_pressure",
        "cn_size_spread",
        "cn_defense_spread",
        "cn_turnover_z",
        "cn_vol_regime",
        "cn_rsi_stretch",
        "cn_bond_bid",
    ):
        raw_features[col] = cn_pre_open[col]

    # Causal rolling z-score standardization (no future info)
    features = pd.DataFrame(index=cn_dates)
    for col in raw_features.columns:
        features[col] = _rolling_zscore(raw_features[col], window=zscore_window, clip=3.5)

    # --- 3. Causal Market Volatility Regime (strictly pre-open) ---
    cross_vol = 0.5 * features["cn_vol_regime"].fillna(0.0) + 0.5 * features["us_spy_vol20"].fillna(0.0)
    regimes = pd.Series("normal", index=cn_dates, name="regime")
    regimes[cross_vol >= 0.75] = "high_vol"
    regimes[cross_vol <= -0.60] = "low_vol"

    # --- 4. Forward Target Returns strictly AFTER pre-open features ---
    target_returns = pd.DataFrame(index=cn_dates)
    all_cn_ret = pd.concat([cn_eq.pct_change(1), cn_cmd.pct_change(1)], axis=1)

    # For US targets (e.g., US_QQQ), day T return is the US session on date == T (which closes ~13h AFTER CN close T),
    # strictly AFTER visible_us_date (< T). If US market is closed on date T, realized return is 0.0.
    us_ret_exact = us_close.pct_change(1).reindex(cn_dates).fillna(0.0)

    for tgt in targets:
        if tgt in all_cn_ret.columns:
            target_returns[tgt] = all_cn_ret[tgt]
        elif tgt in us_ret_exact.columns:
            target_returns[tgt] = us_ret_exact[tgt]
        else:
            raise ValueError(f"Target asset `{tgt}` not found in loaded market bundle.")

    # Drop leading burn-in rows where features or targets are NaN
    valid_mask = features.notna().all(axis=1) & target_returns.notna().all(axis=1) & us_audit["visible_us_date"].notna()
    valid_dates = cn_dates[valid_mask]

    return CausalDataset(
        dates=valid_dates,
        features=features.loc[valid_dates].copy(),
        raw_features=raw_features.loc[valid_dates].copy(),
        target_returns=target_returns.loc[valid_dates].copy(),
        regimes=regimes.loc[valid_dates].copy(),
        source_name=bundle.source_name,
        feature_meta=FEATURE_METADATA,
        us_alignment_audit=us_audit.loc[valid_dates].copy(),
    )
