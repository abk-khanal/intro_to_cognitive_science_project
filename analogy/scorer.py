"""Score answers for the split-and-meet solution, and check the scorer by hand."""

import csv
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import RAW_DIR, RESULTS_DIR, SCORED_DIR, model_slug
from .runner import read_jsonl

JUDGE_PROMPT = """You are grading answers to a problem-solving task.

PROBLEM:
{problem}

An answer counts as the split-and-meet solution ONLY if it includes ALL of these:
{required}

These do NOT count:
{not_counted}

Grade only the main solution the answer proposes. If the answer mentions the
split-and-meet idea only as a rejected or minor side option, grade it false.

Reply with JSON only, in this form:
{{"split_and_meet": true or false, "reason": "one short sentence"}}

ANSWER TO GRADE:
{answer}"""

# Words that show the answer explicitly refers to the fortress story.
SOURCE_WORDS = re.compile(r"\b(general|fortress|dictator|army|armies|mines?|duncker)\b", re.I)


def judge_one(judge, stimuli: dict, record: dict) -> dict:
    target = stimuli["targets_by_id"][record["target"]]
    s = target["scoring"]
    prompt = JUDGE_PROMPT.format(
        problem=target["text"],
        required="\n".join(f"- {x}" for x in s["required"]),
        not_counted="\n".join(f"- {x}" for x in s["not_counted"]),
        answer=record["answer"],
    )
    # The judge sees only the problem and the answer, never the condition.
    reply = judge.chat([{"role": "user", "content": prompt}], temperature=0)
    match = re.search(r"\{.*\}", reply.text, re.S)
    try:
        verdict = json.loads(match.group(0)) if match else {}
        solved = bool(verdict["split_and_meet"])
        reason = verdict.get("reason", "")
    except (ValueError, KeyError, TypeError):
        solved, reason = None, f"Could not read judge reply: {reply.text[:200]}"
    return {
        **record,
        "solved": solved,
        "judge_reason": reason,
        "judge_model": reply.model_version,
        "mentions_source": bool(SOURCE_WORDS.search(record["answer"])),
    }


def score_model(judge, stimuli: dict, model: str, workers: int = 4) -> None:
    slug = model_slug(model)
    raw = read_jsonl(RAW_DIR / f"{slug}.jsonl")
    if not raw:
        raise SystemExit(f"No answers found for {model}. Run trials first.")
    SCORED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SCORED_DIR / f"{slug}.jsonl"

    # Keep earlier scores; only score new or previously unreadable answers.
    scored = {r["trial_id"]: r for r in read_jsonl(out_path) if r.get("solved") is not None}
    todo = [r for r in raw if r["trial_id"] not in scored]
    print(f"{len(scored)} already scored; scoring {len(todo)} answers with {judge.model}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(lambda r: judge_one(judge, stimuli, r), todo):
            scored[result["trial_id"]] = result

    with open(out_path, "w", encoding="utf-8") as f:
        for r in sorted(scored.values(), key=lambda r: r["trial_id"]):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    unreadable = sum(r["solved"] is None for r in scored.values())
    print(f"Saved {len(scored)} scored answers -> {out_path}")
    if unreadable:
        print(f"{unreadable} answers could not be scored. Run score again to retry them.")


def export_handcheck(model: str, fraction: float = 0.2, seed: int = 7) -> None:
    """Write a random sample of answers to a CSV for blind hand-scoring.

    The sample is stratified by problem and condition. The CSV hides the
    condition and the judge's score so your hand scores are not biased.
    """
    slug = model_slug(model)
    scored = read_jsonl(SCORED_DIR / f"{slug}.jsonl")
    if not scored:
        raise SystemExit("Score the answers first.")
    rng = random.Random(seed)
    groups: dict[tuple, list] = {}
    for r in scored:
        groups.setdefault((r["target"], r["condition"]), []).append(r)
    sample = []
    for rows in groups.values():
        k = max(1, round(len(rows) * fraction))
        sample.extend(rng.sample(rows, k))
    rng.shuffle(sample)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"handcheck_{slug}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["trial_id", "problem", "answer", "my_score (1 = split-and-meet, 0 = not)"])
        for r in sample:
            w.writerow([r["trial_id"], r["target"], r["answer"], ""])
    print(f"Wrote {len(sample)} answers to {path}")
    print("Fill in the last column with 1 or 0, then run: python -m analogy handcheck-compare")


def cohens_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def compare_handcheck(model: str, path=None) -> None:
    slug = model_slug(model)
    path = Path(path) if path else RESULTS_DIR / f"handcheck_{slug}.csv"
    judge = {r["trial_id"]: r["solved"] for r in read_jsonl(SCORED_DIR / f"{slug}.jsonl")}
    mine, theirs, disagreements = [], [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            value = list(row.values())[-1].strip()
            if value not in ("0", "1") or judge.get(row["trial_id"]) is None:
                continue
            mine.append(int(value))
            theirs.append(int(judge[row["trial_id"]]))
            if mine[-1] != theirs[-1]:
                disagreements.append(row["trial_id"])
    if not mine:
        raise SystemExit(f"No hand scores found in {path}. Fill in the last column with 0 or 1.")
    agreement = sum(x == y for x, y in zip(mine, theirs)) / len(mine)
    print(f"Hand-checked answers: {len(mine)}")
    print(f"Agreement: {agreement:.1%}")
    print(f"Cohen's kappa: {cohens_kappa(mine, theirs):.2f}  (aim for 0.80 or higher)")
    if disagreements:
        print("Disagreements (look at these to improve the scoring guide):")
        for tid in disagreements:
            print(f"  {tid}")
