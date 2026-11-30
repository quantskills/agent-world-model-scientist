"""CLI entrypoint: Time-Machine Historical RSI Causal World Model Replay.

Examples:
  # Live PandaData cross-market replay (US Equities + Commodities + China A-Shares)
  python scripts/run_replay.py --source pandadata --start 20220101 --end 20261126 --output-dir outputs/pandadata_replay

  # Offline synthetic regime-shift verification (no credentials required)
  python scripts/run_replay.py --source synthetic --output-dir outputs/synthetic_demo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from world_model_scientist.config import load_universe_config
from world_model_scientist.data.feature_builder import build_causal_dataset
from world_model_scientist.data.pandadata_client import fetch_pandadata_bundle
from world_model_scientist.data.synthetic_market import generate_synthetic_regime_shift_dataset
from world_model_scientist.pipeline.replay_runner import run_time_machine_replay
from world_model_scientist.reporting.html_dashboard import write_html_dashboard
from world_model_scientist.reporting.markdown_report import write_replay_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RSI Market Causal World Model Time-Machine Replay")
    parser.add_argument("--source", choices=["pandadata", "synthetic"], default="pandadata")
    parser.add_argument("--start", default="20220101", help="Start date YYYYMMDD (for pandadata)")
    parser.add_argument("--end", default="20261126", help="End date YYYYMMDD (for pandadata)")
    parser.add_argument("--config", default=None, help="Optional path to custom universe_config.yaml")
    parser.add_argument("--cache-dir", default=str(REPO_ROOT / "data_cache"), help="Local CSV cache directory")
    parser.add_argument("--no-cache", action="store_true", help="Force fresh fetch from PandaData")
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "outputs" / "replay"))
    parser.add_argument("--allow-short", action="store_true", help="Enable long-short shadow positions")
    parser.add_argument("--cost-bps", type=float, default=None, help="Override one-way transaction cost in bps")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_universe_config(args.config)
    if args.allow_short:
        cfg.rsi.allow_short = True
    if args.cost_bps is not None:
        cfg.rsi.cost_bps_one_way = args.cost_bps

    if args.source == "pandadata":
        bundle = fetch_pandadata_bundle(
            cfg=cfg,
            start_date=args.start,
            end_date=args.end,
            cache_dir=Path(args.cache_dir),
            use_cache=not args.no_cache,
        )
        dataset = build_causal_dataset(bundle, targets=cfg.targets)
    else:
        dataset = generate_synthetic_regime_shift_dataset(targets=cfg.targets)

    result = run_time_machine_replay(dataset, cfg)
    out_dir = Path(args.output_dir)
    artifacts = write_replay_artifacts(result, out_dir)
    html_path = write_html_dashboard(result, out_dir)

    print("=" * 72)
    print("AGENT WORLD MODEL SCIENTIST — REPLAY COMPLETE")
    print("=" * 72)
    print(f"Source        : {result.source_name}")
    print(f"Window        : {result.start_date} -> {result.end_date} ({result.rsi_metrics.n_days} OOS days)")
    print(f"Final Theory  : v{result.final_model.version} ({len(result.evolution_events)} Truth-Court evolutions)")
    print(
        f"RSI Scientist : Return={result.rsi_metrics.total_return*100:+.2f}% | "
        f"CAGR={result.rsi_metrics.cagr*100:+.2f}% | Sharpe={result.rsi_metrics.sharpe:.2f} | "
        f"MaxDD={result.rsi_metrics.max_drawdown*100:.2f}%"
    )
    print(
        f"Static Prior  : Return={result.static_metrics.total_return*100:+.2f}% | "
        f"CAGR={result.static_metrics.cagr*100:+.2f}% | Sharpe={result.static_metrics.sharpe:.2f} | "
        f"MaxDD={result.static_metrics.max_drawdown*100:.2f}%"
    )
    print(
        f"Equal-Weight  : Return={result.benchmark_metrics.total_return*100:+.2f}% | "
        f"CAGR={result.benchmark_metrics.cagr*100:+.2f}% | Sharpe={result.benchmark_metrics.sharpe:.2f} | "
        f"MaxDD={result.benchmark_metrics.max_drawdown*100:.2f}%"
    )
    ss = result.surprise_summary
    print(
        f"Surprise Audit: RSI={ss['rsi_mean_surprise']:.4f} vs Static={ss['static_mean_surprise']:.4f} "
        f"(Reduction={ss['surprise_reduction_pct']:+.2f}%) | HitRate={ss['rsi_hit_rate']*100:.2f}%"
    )
    print(f"HTML Dashboard: {html_path}")
    print(f"Report MD     : {artifacts['report_md']}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
