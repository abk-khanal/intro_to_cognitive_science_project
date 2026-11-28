"""Paths and settings, including loading the API key from a .env file."""

import os
from pathlib import Path

# Project root = the folder that contains this package.
ROOT = Path(__file__).resolve().parent.parent
STIMULI_PATH = ROOT / "stimuli.json"
# ANALOGY_DATA_DIR lets you test in a scratch folder without touching the real data/.
DATA_DIR = Path(os.environ.get("ANALOGY_DATA_DIR") or ROOT / "data")
RAW_DIR = DATA_DIR / "raw"          # one JSONL file of answers per model
SCORED_DIR = DATA_DIR / "scored"    # the same answers plus scores
RESULTS_DIR = DATA_DIR / "results"  # summary tables and hand-check files

# Human solve rates commonly cited for Gick & Holyoak (1980, 1983).
# VERIFY these against the original papers before citing them in your report.
HUMAN_RATES = {"control": 0.10, "no_hint": 0.30, "hint": 0.75}

# A new problem is dropped if the model solves it this often without the story.
PILOT_CONTROL_LIMIT = 0.20


def load_env(path: Path = ROOT / ".env") -> None:
    """Read KEY=VALUE lines from .env into the environment.

    Values already set in the environment are not overwritten, so you can
    also export OPENAI_API_KEY in your shell instead of using .env.
    """
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or default


def model_slug(model: str) -> str:
    """Make a model name safe to use as a file name."""
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in model)
