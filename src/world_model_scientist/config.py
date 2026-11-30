"""Configuration dataclasses and YAML loader for agent-world-model-scientist."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UNIVERSE_CONFIG = REPO_ROOT / "references" / "universe_config.yaml"


@dataclass
class RSIConfig:
    warmup_days: int = 120
    lookback_window: int = 160
    val_window: int = 40
    purge_gap: int = 3
    surprise_ema_alpha: float = 0.15
    surprise_trigger_quantile: float = 0.78
    surprise_trigger_floor: float = 0.92
    min_days_between_evolutions: int = 15
    max_edges_per_target: int = 5
    mdl_penalty: float = 0.045
    sharpe_weight: float = 0.08
    min_objective_improvement: float = 0.012
    rls_forgetting_factor: float = 0.97
    cost_bps_one_way: float = 10.0
    max_single_weight: float = 0.35
    max_gross_leverage: float = 1.0
    humility_gamma: float = 1.35
    humility_baseline: float = 0.85
    allow_short: bool = False


@dataclass
class UniverseConfig:
    raw: Dict[str, Any] = field(default_factory=dict)
    targets: List[str] = field(default_factory=list)
    initial_prior_edges: List[Dict[str, Any]] = field(default_factory=list)
    rsi: RSIConfig = field(default_factory=RSIConfig)

    @property
    def a_share_indices(self) -> List[Dict[str, Any]]:
        return list(self.raw.get("universe", {}).get("a_share_indices", []))

    @property
    def a_share_etfs(self) -> List[Dict[str, Any]]:
        return list(self.raw.get("universe", {}).get("a_share_etfs", []))

    @property
    def commodities_futures(self) -> List[Dict[str, Any]]:
        return list(self.raw.get("universe", {}).get("commodities_futures", []))

    @property
    def us_etfs(self) -> List[Dict[str, Any]]:
        return list(self.raw.get("universe", {}).get("us_etfs", []))

    def asset_labels(self) -> Dict[str, str]:
        labels: Dict[str, str] = {}
        for group in ("a_share_indices", "a_share_etfs", "commodities_futures", "us_etfs"):
            for item in self.raw.get("universe", {}).get(group, []):
                labels[item["id"]] = f"{item['id']} ({item.get('name_zh', item['id'])})"
        return labels


def load_universe_config(path: Path | str | None = None) -> UniverseConfig:
    cfg_path = Path(path) if path is not None else DEFAULT_UNIVERSE_CONFIG
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    rsi_raw = raw.get("rsi_config", {})
    valid_fields = set(RSIConfig.__dataclass_fields__.keys())
    rsi = RSIConfig(**{k: v for k, v in rsi_raw.items() if k in valid_fields})
    return UniverseConfig(
        raw=raw,
        targets=list(raw.get("targets", [])),
        initial_prior_edges=list(raw.get("initial_prior_edges", [])),
        rsi=rsi,
    )
