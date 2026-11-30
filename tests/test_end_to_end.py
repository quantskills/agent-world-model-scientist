"""End-to-end pipeline and artifact integrity test."""

from __future__ import annotations

import json
from pathlib import Path

from world_model_scientist.config import load_universe_config
from world_model_scientist.data.synthetic_market import generate_synthetic_regime_shift_dataset
from world_model_scientist.pipeline.daily_scientist import run_daily_briefing
from world_model_scientist.pipeline.replay_runner import run_time_machine_replay
from world_model_scientist.reporting.html_dashboard import write_html_dashboard
from world_model_scientist.reporting.markdown_report import write_replay_artifacts


def test_end_to_end_replay_and_daily_artifacts(tmp_path: Path) -> None:
    cfg = load_universe_config()
    ds = generate_synthetic_regime_shift_dataset(n_days=320, break_day=180, seed=9, targets=cfg.targets)

    res = run_time_machine_replay(ds, cfg)
    out_replay = tmp_path / "replay"
    arts = write_replay_artifacts(res, out_replay)
    html_path = write_html_dashboard(res, out_replay)

    assert arts["report_md"].exists()
    assert arts["summary_json"].exists()
    assert arts["model_json"].exists()
    assert html_path.exists()
    html_text = html_path.read_text(encoding="utf-8")
    assert "Agent World Model Scientist" in html_text
    assert "DATA =" in html_text

    summary = json.loads(arts["summary_json"].read_text(encoding="utf-8"))
    assert "rsi_metrics" in summary and "static_metrics" in summary

    out_daily = tmp_path / "daily"
    briefing = run_daily_briefing(ds, cfg, out_daily)
    assert (out_daily / "daily_briefing.md").exists()
    assert (out_daily / "daily_briefing.json").exists()
    assert briefing["model_version"] >= 1
