"""CLI entrypoint: Daily Pre-Market Scientist Forecast & Post-Close Audit Briefing."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from world_model_scientist.config import load_universe_config
from world_model_scientist.data.feature_builder import build_causal_dataset
from world_model_scientist.data.pandadata_client import fetch_pandadata_bundle
from world_model_scientist.data.synthetic_market import generate_synthetic_regime_shift_dataset
from world_model_scientist.pipeline.daily_scientist import run_daily_briefing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Daily Market World Model Scientist Briefing")
    parser.add_argument("--source", choices=["pandadata", "synthetic"], default="pandadata")
    parser.add_argument("--as-of", default="20261126", help="As-of date YYYYMMDD")
    parser.add_argument("--start", default=None, help="Optional explicit start date YYYYMMDD (overrides --lookback-years)")
    parser.add_argument("--lookback-years", type=int, default=3, help="History window in years for causal state")
    parser.add_argument("--cache-dir", default=str(REPO_ROOT / "data_cache"))
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "outputs" / "daily"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_universe_config()
    if args.source == "pandadata":
        if args.start:
            start_date = args.start
        else:
            end_dt = datetime.strptime(args.as_of, "%Y%m%d")
            start_date = (end_dt - timedelta(days=365 * args.lookback_years)).strftime("%Y%m%d")
        bundle = fetch_pandadata_bundle(
            cfg=cfg,
            start_date=start_date,
            end_date=args.as_of,
            cache_dir=Path(args.cache_dir),
            use_cache=True,
        )
        dataset = build_causal_dataset(bundle, targets=cfg.targets)
    else:
        dataset = generate_synthetic_regime_shift_dataset(targets=cfg.targets)

    briefing = run_daily_briefing(dataset, cfg, Path(args.output_dir))
    print(f"[Daily Scientist] as_of={briefing['as_of_date']} | theory=v{briefing['model_version']} | regime={briefing['regime']}")
    print(f"Humility Throttle={briefing['mean_humility_throttle']:.2%} | Weights={briefing['epistemic_target_weights']}")
    print(f"Written to: {Path(args.output_dir) / 'daily_briefing.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
