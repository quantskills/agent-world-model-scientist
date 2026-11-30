"""Validate QuantSkills catalog-contract v2 compliance, runtime adapters, and zero-secret hygiene."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = [
    "AGENTS.md",
    "CLAUDE.md",
    ".cursor/rules/quantskills-agent.mdc",
    "agents/openai.yaml",
    "agents/portable-loader.md",
    "LICENSE",
    "README.md",
    "README.en.md",
    "requirements.txt",
    "references/source_boundary.md",
    "references/causal_methodology.md",
    "references/universe_config.yaml",
]

SECRET_PATTERNS = [
    re.compile(r"DEFAULT_PASSWORD\s*=\s*['\"][^'\"]+['\"]"),
    re.compile(r"password\s*=\s*['\"][A-Za-z0-9_!@#$%^&*]{6,}['\"]"),
    re.compile(r"\b1[3-9]\d{9}\b"),  # Chinese mobile phone literal check
]


def parse_frontmatter(md_path: Path) -> dict:
    text = md_path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError("AGENTS.md missing YAML frontmatter")
    _, fm_block, _ = text.split("---\n", 2)
    return yaml.safe_load(fm_block)


def main() -> int:
    errors: list[str] = []

    for rel in REQUIRED_FILES:
        if not (REPO_ROOT / rel).exists():
            errors.append(f"Missing required file: {rel}")

    if not errors:
        fm = parse_frontmatter(REPO_ROOT / "AGENTS.md")
        qs = fm.get("quantSkills", {})
        if qs.get("schema_version") != "2.0.0":
            errors.append(f"Expected quantSkills.schema_version == 2.0.0, got {qs.get('schema_version')}")
        if qs.get("project_type") != "agent":
            errors.append(f"Expected quantSkills.project_type == agent, got {qs.get('project_type')}")
        if qs.get("license") != "GPL-3.0-only":
            errors.append(f"Expected quantSkills.license == GPL-3.0-only, got {qs.get('license')}")
        required_platforms = {"cursor", "claude-code", "codex", "hermes", "openclaw"}
        missing_p = required_platforms - set(qs.get("platforms", []))
        if missing_p:
            errors.append(f"Missing platforms in AGENTS.md: {missing_p}")

    # Secret hygiene scan across all tracked source/doc/output files
    skip_dirs = {".git", "__pycache__", "data_cache", ".pytest_cache"}
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.name == "validate_contract.py":
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".ico", ".parquet", ".duckdb"}:
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for pat in SECRET_PATTERNS:
            if pat.search(content):
                errors.append(f"Potential secret/credential pattern found in {path.relative_to(REPO_ROOT)}")

    if errors:
        print("CONTRACT VALIDATION FAILED:")
        for e in errors:
            print("  -", e)
        return 1

    print("CONTRACT VALIDATION PASSED: catalog-contract v2, 5-runtime adapters, and zero-secret hygiene verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
