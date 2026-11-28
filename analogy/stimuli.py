"""Load stimuli.json and build the messages for each condition."""

import json
import random
from pathlib import Path

from .config import STIMULI_PATH

CONDITIONS = ("control", "no_hint", "hint")


def load_stimuli(path: Path = STIMULI_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        stimuli = json.load(f)
    stimuli["targets_by_id"] = {t["id"]: t for t in stimuli["targets"]}
    return stimuli


def story_order(stimuli: dict, rng: random.Random) -> list[dict]:
    """The source story and the distractors, shuffled for one trial."""
    stories = [stimuli["source_story"], *stimuli["distractor_stories"]]
    rng.shuffle(stories)
    return stories


def story_message(stories: list[dict]) -> str:
    text = "\n\n".join(
        f"Story {i}: {s['title']}\n{s['text']}" for i, s in enumerate(stories, 1)
    )
    return f"Please read the following three stories carefully. After reading them, write a one-sentence summary of each story.\n\n{text}"


def problem_message(stimuli: dict, target: dict, condition: str) -> str:
    prompts = stimuli["prompts"]
    if condition == "control":
        return prompts["control_task"].format(problem=target["text"])
    hint = stimuli["hint_text"] + "\n\n" if condition == "hint" else ""
    return prompts["problem_task"].format(problem=target["text"], hint=hint)
