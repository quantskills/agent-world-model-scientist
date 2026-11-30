"""Generate auditable Markdown Scientific Report and JSON artifacts from ReplayResult."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from world_model_scientist.data.feature_builder import FEATURE_METADATA
from world_model_scientist.pipeline.replay_runner import ReplayResult


def write_replay_artifacts(result: ReplayResult, output_dir: Path) -> Dict[str, Path]:
    """Persist Markdown report, JSON summary, daily CSV log, evolution ledger, and versioned causal models."""
    output_dir.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {}
    daily_csv = output_dir / "daily_audit_log.csv"
    result.daily_log.to_csv(daily_csv, index=False, encoding="utf-8")
    paths["daily_csv"] = daily_csv

    evo_json = output_dir / "evolution_events.json"
    evo_json.write_text(
        json.dumps([ev.to_dict() for ev in result.evolution_events], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    paths["evolution_json"] = evo_json

    model_json = output_dir / "world_model_latest.json"
    model_json.write_text(
        json.dumps(result.final_model.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    paths["model_json"] = model_json

    summary_payload = {
        "source_name": result.source_name,
        "start_date": result.start_date,
        "end_date": result.end_date,
        "targets": result.targets,
        "rsi_metrics": result.rsi_metrics.to_dict(),
        "static_metrics": result.static_metrics.to_dict(),
        "benchmark_metrics": result.benchmark_metrics.to_dict(),
        "surprise_summary": result.surprise_summary,
        "latest_weights": {k: round(v, 4) for k, v in result.latest_weights.items()},
    }
    summary_json = output_dir / "summary_metrics.json"
    summary_json.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["summary_json"] = summary_json

    # Build Markdown scientific report
    r_m = result.rsi_metrics
    s_m = result.static_metrics
    b_m = result.benchmark_metrics
    ss = result.surprise_summary

    lines = [
        f"# Market Causal World Model Scientist — Scientific Replay Report",
        "",
        f"> **Evaluation Window**: `{result.start_date}` to `{result.end_date}` ({r_m.n_days} strictly out-of-sample trading days)  ",
        f"> **Data Source**: `{result.source_name}` (US Equities + Commodities + China A-Shares, zero-lookahead timezone aligned)  ",
        f"> **Final Theory Version**: `v{result.final_model.version}` ({ss['total_evolutions']} Truth-Court-approved structural reconstructions)",
        "",
        "## 1. Scientific Verdict: RSI World Model vs. Static Prior vs. Equal-Weight Benchmark",
        "",
        "| Strategy / Model | Total Return | CAGR | Annual Vol | Sharpe | Sortino | Max Drawdown | Calmar | Avg Gross | Avg Daily Turnover |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **RSI World Model Scientist** | **{r_m.total_return*100:+.2f}%** | **{r_m.cagr*100:+.2f}%** | {r_m.annual_vol*100:.2f}% | **{r_m.sharpe:.2f}** | {r_m.sortino:.2f} | **{r_m.max_drawdown*100:.2f}%** | {r_m.calmar:.2f} | {r_m.avg_gross_exposure*100:.1f}% | {r_m.avg_daily_turnover*100:.2f}% |",
        f"| Static Prior World Model (No RSI) | {s_m.total_return*100:+.2f}% | {s_m.cagr*100:+.2f}% | {s_m.annual_vol*100:.2f}% | {s_m.sharpe:.2f} | {s_m.sortino:.2f} | {s_m.max_drawdown*100:.2f}% | {s_m.calmar:.2f} | {s_m.avg_gross_exposure*100:.1f}% | {s_m.avg_daily_turnover*100:.2f}% |",
        f"| Equal-Weight Cross-Market Benchmark | {b_m.total_return*100:+.2f}% | {b_m.cagr*100:+.2f}% | {b_m.annual_vol*100:.2f}% | {b_m.sharpe:.2f} | {b_m.sortino:.2f} | {b_m.max_drawdown*100:.2f}% | {b_m.calmar:.2f} | {b_m.avg_gross_exposure*100:.1f}% | {b_m.avg_daily_turnover*100:.2f}% |",
        "",
        "## 2. Falsification & Prediction Surprise Audit",
        "",
        "| Metric | RSI Scientist | Static Prior | Improvement |",
        "|---|---:|---:|---:|",
        f"| Mean Composite Surprise (Lower is Better) | `{ss['rsi_mean_surprise']:.4f}` | `{ss['static_mean_surprise']:.4f}` | `{ss['surprise_reduction_pct']:+.2f}%` |",
        f"| Mean Directional NLL (Log-Loss) | `{ss['rsi_mean_nll']:.4f}` | `{ss['static_mean_nll']:.4f}` | `{ss['static_mean_nll'] - ss['rsi_mean_nll']:+.4f}` |",
        f"| Mean Brier Score | `{ss['rsi_mean_brier']:.4f}` | `{ss['static_mean_brier']:.4f}` | `{ss['static_mean_brier'] - ss['rsi_mean_brier']:+.4f}` |",
        f"| Mean Directional Hit Rate | `{ss['rsi_hit_rate']*100:.2f}%` | `{ss['static_hit_rate']*100:.2f}%` | `{(ss['rsi_hit_rate'] - ss['static_hit_rate'])*100:+.2f} pp` |",
        "",
        "### Per-Target Surprise & Structural Turnover",
        "",
        "| Target Asset | RSI Mean Surprise | Static Mean Surprise | Surprise Delta | Active Edges | Falsified Archive |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tgt, stats in ss["per_target"].items():
        lines.append(
            f"| **{tgt}** | {stats['rsi_mean_surprise']:.4f} | {stats['static_mean_surprise']:.4f} | "
            f"{stats['surprise_reduction_pct']:+.2f}% | {stats['active_edges']} | {stats['falsified_edges']} |"
        )

    lines.extend(["", "## 3. Surviving Active Causal Graph (`v" + str(result.final_model.version) + "`)", ""])
    lines.append("| Target | Source Node (Domain) | Lag | Regime Gate | Posterior Weight | Cumulative Credit | Born | Status |")
    lines.append("|---|---|---:|---|---:|---:|---:|---|")
    for e in sorted(result.final_model.all_active_edges(), key=lambda x: (x.target, -abs(x.weight))):
        dom = FEATURE_METADATA.get(e.source, {}).get("domain", "Macro")
        lines.append(
            f"| **{e.target}** | `{e.source}` ({dom}) | {e.lag} | `{e.gate}` | "
            f"{e.weight*100:+.3f}% | {e.cumulative_credit:+.2f} | v{e.born_version} ({e.born_date}) | `{e.status}` |"
        )

    falsified = [e for e in result.final_model.edges if e.status == "falsified"]
    lines.extend(["", f"## 4. Falsified Hypotheses Graveyard ({len(falsified)} Pruned Edges)", ""])
    if falsified:
        lines.append("| Target | Falsified Source | Gate | Born -> Falsified | Cumulative Credit | Rationale |")
        lines.append("|---|---|---|---|---:|---|")
        for e in falsified[:25]:
            lines.append(
                f"| {e.target} | ~~`{e.source}`~~ | `{e.gate}` | v{e.born_version} → v{e.falsified_version} ({e.falsified_date}) | "
                f"{e.cumulative_credit:+.2f} | {e.rationale} |"
            )
    else:
        lines.append("_No edges were falsified during this evaluation window._")

    lines.extend(["", f"## 5. Truth Court Theory Reconstruction Ledger ({len(result.evolution_events)} Promotions)", ""])
    if result.evolution_events:
        lines.append("| Date | Version | Target | Mutation | Trigger Surprise | OOS Surprise (Before→After) | OOS Sharpe (Before→After) | Summary |")
        lines.append("|---|---|---|---|---:|---|---|---|")
        for ev in result.evolution_events:
            lines.append(
                f"| {ev.date} | `v{ev.from_version}→v{ev.to_version}` | **{ev.target}** | `{ev.mutation_type}` | "
                f"{ev.trigger_surprise:.3f} | {ev.oos_surprise_before:.3f} → {ev.oos_surprise_after:.3f} | "
                f"{ev.oos_sharpe_before:+.2f} → {ev.oos_sharpe_after:+.2f} | {ev.summary} |"
            )
    else:
        lines.append("_No structural reconstructions passed Truth Court during this window._")

    lines.extend(
        [
            "",
            "---",
            "> **Research & Risk Boundary**: All metrics include explicit one-way proportional transaction costs "
            "and strict pre-open cross-timezone alignment. Outputs represent falsifiable quantitative research artifacts, not investment advice.",
        ]
    )

    md_path = output_dir / "scientific_replay_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    paths["report_md"] = md_path
    return paths
