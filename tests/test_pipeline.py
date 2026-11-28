"""End-to-end check with the free mock model, in a temporary data folder."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def cli(*args, data_dir):
    env = {**os.environ, "ANALOGY_DATA_DIR": str(data_dir)}
    result = subprocess.run([sys.executable, "-m", "analogy", *args], cwd=ROOT, env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_mock_pipeline(tmp_path):
    for model in ("mock-a", "mock-b"):
        cli("run", "--provider", "mock", "--model", model, "--n", "6", data_dir=tmp_path)
        cli("score", "--provider", "mock", "--model", model, data_dir=tmp_path)
    cli("summary", "--provider", "mock", "--model", "mock-a", data_dir=tmp_path)
    out = cli("analyze", "--provider", "mock", "--model", "mock-a", "mock-b", data_dir=tmp_path)
    assert "P2:" in out

    results = tmp_path / "results"
    for name in ("analysis.md", "stats_mock-a.csv", "stats_model_comparison.csv",
                 "figures/solve_rates_mock-a.png", "figures/per_problem_mock-b.png", "figures/hint_gain.png"):
        assert (results / name).stat().st_size > 0, name
    assert "## Comparing models" in (results / "analysis.md").read_text()
