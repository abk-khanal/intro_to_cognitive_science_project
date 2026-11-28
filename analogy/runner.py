"""Run trials: give each problem to the model in each condition and save the answers."""

import hashlib
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from .config import RAW_DIR, model_slug
from .stimuli import problem_message, story_message, story_order


def trial_id(model: str, target: str, condition: str, rep: int) -> str:
    return f"{model}|{target}|{condition}|{rep:03d}"


def trial_seed(base_seed: int, tid: str) -> int:
    """A fixed seed per trial, so story orders can be reproduced."""
    return int(hashlib.sha256(f"{base_seed}|{tid}".encode()).hexdigest()[:8], 16)


def read_jsonl(path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_one(client, stimuli: dict, target_id: str, condition: str, rep: int, base_seed: int) -> dict:
    target = stimuli["targets_by_id"][target_id]
    tid = trial_id(client.model, target_id, condition, rep)
    seed = trial_seed(base_seed, tid)
    rng = random.Random(seed)

    messages = []
    record = {
        "trial_id": tid,
        "provider": client.provider,
        "model_requested": client.model,
        "target": target_id,
        "target_type": target["type"],
        "condition": condition,
        "rep": rep,
        "seed": seed,
        "story_order": None,
        "story_summary": None,
    }

    # Turn 1 (story conditions only): read and summarize the three stories.
    if condition != "control":
        stories = story_order(stimuli, rng)
        record["story_order"] = [s["id"] for s in stories]
        messages.append({"role": "user", "content": story_message(stories)})
        reply = client.chat(messages)
        messages.append({"role": "assistant", "content": reply.text})
        record["story_summary"] = reply.text

    # Final turn: the target problem.
    messages.append({"role": "user", "content": problem_message(stimuli, target, condition)})
    reply = client.chat(messages)
    messages.append({"role": "assistant", "content": reply.text})

    record.update(
        answer=reply.text,
        model_version=reply.model_version,
        temperature=client.temperature_used,
        usage=reply.usage,
        messages=messages,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    return record


def run_trials(client, stimuli: dict, targets: list[str], conditions: list[str], n: int,
               base_seed: int = 2026, workers: int = 4) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"{model_slug(client.model)}.jsonl"

    # Resume: skip trials that are already saved.
    done = {r["trial_id"] for r in read_jsonl(out_path)}
    todo = [(t, c, r) for t in targets for c in conditions for r in range(n)
            if trial_id(client.model, t, c, r) not in done]
    print(f"{len(done)} trials already saved; {len(todo)} to run -> {out_path}")
    if not todo:
        return

    lock = threading.Lock()
    failures = 0
    with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, client, stimuli, t, c, r, base_seed): (t, c, r) for t, c, r in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            t, c, r = futures[fut]
            try:
                record = fut.result()
            except Exception as e:  # keep going; failed trials are retried on the next run
                failures += 1
                print(f"  [error] {t}/{c}/{r}: {type(e).__name__}: {e}")
                continue
            with lock:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done")
    if failures:
        print(f"{failures} trials failed. Run the same command again to retry them.")
