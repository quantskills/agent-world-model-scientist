"""PandaData multi-market data loader with chunking, local caching, and fail-closed auth.

Credentials are NEVER hardcoded. They are loaded exclusively from:
1. Environment variables: DEFAULT_USERNAME, DEFAULT_PASSWORD (optional JAVA_SERVICE_BASE_URL)
2. User home env file: ~/.pandadata/pandadata.env
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from world_model_scientist.config import UniverseConfig


@dataclass
class RawMarketBundle:
    """Raw daily close/volume panels grouped by market timezone."""

    cn_equity_close: pd.DataFrame  # index: CN trade date (Timestamp), cols: asset ids
    cn_equity_amount: pd.DataFrame
    cn_commodity_close: pd.DataFrame
    cn_commodity_oi: pd.DataFrame
    us_etf_close: pd.DataFrame  # index: US trade date (Timestamp), cols: asset ids
    us_etf_volume: pd.DataFrame
    source_name: str = "pandadata"
    metadata: Dict[str, object] = None


def _load_env_file_if_present(env_path: Optional[Path] = None) -> None:
    path = env_path or (Path.home() / ".pandadata" / "pandadata.env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def init_pandadata_client():
    """Import and authenticate panda_data using environment or ~/.pandadata/pandadata.env."""
    _load_env_file_if_present()
    try:
        import panda_data
    except ImportError as exc:
        raise RuntimeError(
            "panda_data SDK is not installed. Run `pip install -r requirements.txt` "
            "or use `--source synthetic` for offline algorithmic verification."
        ) from exc

    username = os.environ.get("DEFAULT_USERNAME") or os.environ.get("PANDADATA_USERNAME")
    password = os.environ.get("DEFAULT_PASSWORD") or os.environ.get("PANDADATA_PASSWORD")
    base_url = os.environ.get("JAVA_SERVICE_BASE_URL")

    if not username or not password:
        raise RuntimeError(
            "PandaData credentials not found. Set DEFAULT_USERNAME and DEFAULT_PASSWORD "
            "environment variables (or populate ~/.pandadata/pandadata.env) before running "
            "`--source pandadata`. Never commit credentials to the repository."
        )

    kwargs = {"username": username, "password": password}
    if base_url:
        kwargs["base_url"] = base_url
    panda_data.init_token(**kwargs)
    return panda_data


def _date_chunks(start_yyyymmdd: str, end_yyyymmdd: str, max_days: int = 350) -> List[Tuple[str, str]]:
    start_dt = datetime.strptime(start_yyyymmdd, "%Y%m%d")
    end_dt = datetime.strptime(end_yyyymmdd, "%Y%m%d")
    chunks: List[Tuple[str, str]] = []
    cur = start_dt
    while cur <= end_dt:
        nxt = min(cur + timedelta(days=max_days), end_dt)
        chunks.append((cur.strftime("%Y%m%d"), nxt.strftime("%Y%m%d")))
        cur = nxt + timedelta(days=1)
    return chunks


def _pivot_series(
    df: pd.DataFrame,
    sym_col: str,
    val_col: str,
    sym_to_id: Dict[str, str],
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"].astype(str), format="mixed")
    work["asset_id"] = work[sym_col].map(sym_to_id)
    work = work.dropna(subset=["asset_id", "date"])
    work[val_col] = pd.to_numeric(work[val_col], errors="coerce")
    work = work.sort_values("date").drop_duplicates(subset=["date", "asset_id"], keep="last")
    piv = work.pivot(index="date", columns="asset_id", values=val_col).sort_index()
    return piv


def fetch_pandadata_bundle(
    cfg: UniverseConfig,
    start_date: str,
    end_date: str,
    cache_dir: Optional[Path] = None,
    use_cache: bool = True,
) -> RawMarketBundle:
    """Fetch cross-market US + Commodity + China A-Share data from PandaData with disk cache."""
    cache_base = Path(cache_dir) if cache_dir is not None else None
    cache_key = f"bundle_{start_date}_{end_date}"
    cache_files = {}
    if cache_base is not None:
        cache_base.mkdir(parents=True, exist_ok=True)
        for name in (
            "cn_equity_close",
            "cn_equity_amount",
            "cn_commodity_close",
            "cn_commodity_oi",
            "us_etf_close",
            "us_etf_volume",
        ):
            cache_files[name] = cache_base / f"{cache_key}_{name}.csv"
        if use_cache and all(p.exists() for p in cache_files.values()):
            loaded = {
                name: pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
                for name, p in cache_files.items()
            }
            return RawMarketBundle(
                source_name="pandadata (cached)",
                metadata={"start_date": start_date, "end_date": end_date, "cached": True},
                **loaded,
            )

    pd_sdk = init_pandadata_client()

    # 1. A-Share Indices (max 5 yrs per call)
    idx_items = cfg.a_share_indices
    idx_syms = [x["symbol"] for x in idx_items]
    idx_map = {x["symbol"]: x["id"] for x in idx_items}
    idx_dfs = []
    for c_start, c_end in _date_chunks(start_date, end_date, max_days=1400):
        part = pd_sdk.get_index_daily(symbol=idx_syms, start_date=c_start, end_date=c_end)
        if part is not None and not part.empty:
            idx_dfs.append(part)
    idx_df = pd.concat(idx_dfs, ignore_index=True) if idx_dfs else pd.DataFrame()
    cn_idx_close = _pivot_series(idx_df, "symbol", "close", idx_map)
    cn_idx_amount = _pivot_series(idx_df, "symbol", "amount", idx_map)

    # 2. A-Share ETFs (get_fund_daily enforces <= 1 year per request -> auto chunk <= 350 days)
    etf_items = cfg.a_share_etfs
    cn_etf_close = pd.DataFrame()
    cn_etf_amount = pd.DataFrame()
    if etf_items:
        etf_syms = [x["symbol"] for x in etf_items]
        etf_map = {x["symbol"]: x["id"] for x in etf_items}
        etf_dfs = []
        for c_start, c_end in _date_chunks(start_date, end_date, max_days=350):
            part = pd_sdk.get_fund_daily(symbol=etf_syms, start_date=c_start, end_date=c_end)
            if part is not None and not part.empty:
                etf_dfs.append(part)
        if etf_dfs:
            etf_df = pd.concat(etf_dfs, ignore_index=True)
            # Use post-adjusted close = close * cum_adj_factor when available to avoid dividend drops
            if "cum_adj_factor" in etf_df.columns:
                adj = pd.to_numeric(etf_df["cum_adj_factor"], errors="coerce").fillna(1.0)
                etf_df["adj_close"] = pd.to_numeric(etf_df["close"], errors="coerce") * adj
            else:
                etf_df["adj_close"] = pd.to_numeric(etf_df["close"], errors="coerce")
            cn_etf_close = _pivot_series(etf_df, "symbol", "adj_close", etf_map)
            cn_etf_amount = _pivot_series(etf_df, "symbol", "amount", etf_map)

    cn_equity_close = pd.concat([cn_idx_close, cn_etf_close], axis=1).sort_index()
    cn_equity_amount = pd.concat([cn_idx_amount, cn_etf_amount], axis=1).sort_index()

    # 3. Commodity Futures (post-adjusted dominant continuous via close_pcs)
    fut_items = cfg.commodities_futures
    fut_syms = [x["underlying_symbol"] for x in fut_items]
    fut_map = {x["underlying_symbol"]: x["id"] for x in fut_items}
    fut_dfs = []
    for c_start, c_end in _date_chunks(start_date, end_date, max_days=1400):
        part = pd_sdk.get_future_daily_post(
            underlying_symbol=fut_syms,
            start_date=c_start,
            end_date=c_end,
            method="close_pcs",
        )
        if part is not None and not part.empty:
            fut_dfs.append(part)
    fut_df = pd.concat(fut_dfs, ignore_index=True) if fut_dfs else pd.DataFrame()
    cn_commodity_close = _pivot_series(fut_df, "underlying_symbol", "close", fut_map)
    cn_commodity_oi = _pivot_series(fut_df, "underlying_symbol", "open_interest", fut_map)

    # 4. US ETFs (global risk appetite, Treasury yields, USD, offshore China)
    us_items = cfg.us_etfs
    us_syms = [x["symbol"] for x in us_items]
    us_map = {x["symbol"]: x["id"] for x in us_items}
    us_dfs = []
    for c_start, c_end in _date_chunks(start_date, end_date, max_days=1400):
        part = pd_sdk.get_us_etf_daily(symbol=us_syms, start_date=c_start, end_date=c_end)
        if part is not None and not part.empty:
            us_dfs.append(part)
    us_df = pd.concat(us_dfs, ignore_index=True) if us_dfs else pd.DataFrame()
    us_etf_close = _pivot_series(us_df, "symbol", "close", us_map)
    us_etf_volume = _pivot_series(us_df, "symbol", "volume", us_map)

    if cn_equity_close.empty or cn_commodity_close.empty or us_etf_close.empty:
        raise RuntimeError(
            "Incomplete cross-market data returned from PandaData. "
            f"Shapes: cn_eq={cn_equity_close.shape}, cmd={cn_commodity_close.shape}, us={us_etf_close.shape}"
        )

    bundle = RawMarketBundle(
        cn_equity_close=cn_equity_close,
        cn_equity_amount=cn_equity_amount,
        cn_commodity_close=cn_commodity_close,
        cn_commodity_oi=cn_commodity_oi,
        us_etf_close=us_etf_close,
        us_etf_volume=us_etf_volume,
        source_name="pandadata",
        metadata={
            "start_date": start_date,
            "end_date": end_date,
            "cn_rows": int(len(cn_equity_close)),
            "us_rows": int(len(us_etf_close)),
            "cached": False,
        },
    )

    if cache_base is not None:
        bundle.cn_equity_close.to_csv(cache_files["cn_equity_close"])
        bundle.cn_equity_amount.to_csv(cache_files["cn_equity_amount"])
        bundle.cn_commodity_close.to_csv(cache_files["cn_commodity_close"])
        bundle.cn_commodity_oi.to_csv(cache_files["cn_commodity_oi"])
        bundle.us_etf_close.to_csv(cache_files["us_etf_close"])
        bundle.us_etf_volume.to_csv(cache_files["us_etf_volume"])

    return bundle
