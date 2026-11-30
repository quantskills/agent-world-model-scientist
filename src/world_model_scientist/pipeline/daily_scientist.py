"""Daily Pre-Market Scientist Briefing & Post-Close Audit Pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from world_model_scientist.config import UniverseConfig
from world_model_scientist.data.feature_builder import CausalDataset
from world_model_scientist.pipeline.replay_runner import ReplayResult, run_time_machine_replay


def run_daily_briefing(
    dataset: CausalDataset,
    cfg: UniverseConfig,
    output_dir: Path,
) -> Dict[str, Any]:
    """Run causal evolution through the latest available session and emit a daily briefing artifact."""
    result: ReplayResult = run_time_machine_replay(dataset, cfg)
    output_dir.mkdir(parents=True, exist_ok=True)

    latest_row = result.daily_log.iloc[-1].to_dict()
    recent_events = [ev.to_dict() for ev in result.evolution_events[-5:]]

    briefing = {
        "as_of_date": result.end_date,
        "source": result.source_name,
        "model_version": result.final_model.version,
        "regime": latest_row["regime"],
        "mean_humility_throttle": round(float(latest_row["mean_humility"]), 4),
        "latest_surprise": round(float(latest_row["rsi_surprise"]), 4),
        "latest_ema_surprise": round(float(latest_row["rsi_ema_surprise"]), 4),
        "active_edges_count": len(result.final_model.all_active_edges()),
        "falsified_edges_count": len([e for e in result.final_model.edges if e.status == "falsified"]),
        "forecasts": result.latest_predictions,
        "epistemic_target_weights": {k: round(v, 4) for k, v in result.latest_weights.items()},
        "recent_theory_evolutions": recent_events,
    }

    (output_dir / "daily_briefing.json").write_text(
        json.dumps(briefing, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "world_model_latest.json").write_text(
        json.dumps(result.final_model.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        f"# Daily Market World Model Scientist Briefing ({result.end_date})",
        "",
        f"- **Data Source**: `{result.source_name}`",
        f"- **Active Theory Version**: `v{result.final_model.version}` (Active Edges: `{briefing['active_edges_count']}`, Falsified Archive: `{briefing['falsified_edges_count']}`)",
        f"- **Volatility Regime**: `{briefing['regime']}` | **Epistemic Humility Throttle**: `{briefing['mean_humility_throttle']:.2%}`",
        f"- **Latest Composite Surprise**: `{briefing['latest_surprise']:.4f}` (EMA: `{briefing['latest_ema_surprise']:.4f}`)",
        "",
        "## Falsifiable Forecasts & Epistemic Weights",
        "",
        "| Target | Pred Mean | Pred Std | Epistemic Std | P(Up) | Target Weight | Top Driving Causal Edges |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    edge_lookup = {e.edge_id: e for e in result.final_model.edges}
    for tgt in result.targets:
        pred = result.latest_predictions[tgt]
        w = result.latest_weights.get(tgt, 0.0)
        contribs = sorted(pred["edge_contributions"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:2]
        drivers = ", ".join(
            f"`{edge_lookup[eid].source}`({edge_lookup[eid].gate}): {val*100:+.2f}%"
            for eid, val in contribs
            if eid in edge_lookup
        ) or "—"
        lines.append(
            f"| **{tgt}** | {pred['pred_mean']*100:+.3f}% | {pred['pred_std']*100:.2f}% | "
            f"{pred['epistemic_std']*100:.3f}% | {pred['prob_up']*100:.1f}% | {w*100:.1f}% | {drivers} |"
        )

    lines.extend(["", "## Recent Theory Evolutions (RSI Audit)", ""])
    if recent_events:
        for ev in recent_events:
            lines.append(
                f"- **{ev['date']}** (`v{ev['from_version']} -> v{ev['to_version']}`, `{ev['mutation_type']}`): "
                f"{ev['summary']} | OOS Surprise: `{ev['oos_surprise_before']:.3f} -> {ev['oos_surprise_after']:.3f}`"
            )
    else:
        lines.append("- No recent structural reconstruction triggered; model operating in online Bayesian update mode.")

    lines.extend(
        [
            "",
            "> **Research-Only Notice**: Generated strictly for quantitative research and causal hypothesis auditing. Not investment advice.",
        ]
    )
    (output_dir / "daily_briefing.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return briefing
