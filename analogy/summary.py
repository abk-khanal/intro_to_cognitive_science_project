"""Turn scored answers into solve rates, transfer, and hint benefit."""

import csv

from .config import HUMAN_RATES, PILOT_CONTROL_LIMIT, RESULTS_DIR, SCORED_DIR, model_slug
from .runner import read_jsonl
from .stimuli import CONDITIONS


def rate(rows):
    valid = [r["solved"] for r in rows if r.get("solved") is not None]
    return (sum(valid) / len(valid) if valid else None), len(valid)


def fmt(x):
    return "  -  " if x is None else f"{x:5.0%}"


def fmt_diff(a, b):
    return "  -  " if a is None or b is None else f"{a - b:+5.0%}"


def summarize(model: str) -> None:
    slug = model_slug(model)
    rows = read_jsonl(SCORED_DIR / f"{slug}.jsonl")
    if not rows:
        raise SystemExit("No scored answers yet. Run: python -m analogy score")

    targets = list(dict.fromkeys(r["target"] for r in rows))
    types = {r["target"]: r["target_type"] for r in rows}
    groups = [(t, [r for r in rows if r["target"] == t]) for t in targets]
    for kind in ("classic", "new"):
        subset = [r for r in rows if r["target_type"] == kind]
        if subset and sum(1 for t in targets if types[t] == kind) > 1:
            groups.append((f"ALL {kind}", subset))

    table = []
    print(f"\nModel: {model}   (solve rate = share of answers using split-and-meet)\n")
    print(f"{'problem':<14}{'n/cond':>7}{'control':>9}{'no hint':>9}{'hint':>9}{'transfer':>10}{'hint gain':>11}{'cites story':>13}")
    for name, group in groups:
        rates, ns = {}, []
        for c in CONDITIONS:
            rates[c], n = rate([r for r in group if r["condition"] == c])
            ns.append(n)
        story_rows = [r for r in group if r["condition"] != "control"]
        cites = sum(r["mentions_source"] for r in story_rows) / len(story_rows) if story_rows else None
        print(f"{name:<14}{max(ns):>7}{fmt(rates['control']):>9}{fmt(rates['no_hint']):>9}{fmt(rates['hint']):>9}"
              f"{fmt_diff(rates['no_hint'], rates['control']):>10}{fmt_diff(rates['hint'], rates['no_hint']):>11}{fmt(cites):>13}")
        table.append({"problem": name, **{f"rate_{c}": rates[c] for c in CONDITIONS},
                      "transfer": None if None in (rates["no_hint"], rates["control"]) else rates["no_hint"] - rates["control"],
                      "hint_gain": None if None in (rates["hint"], rates["no_hint"]) else rates["hint"] - rates["no_hint"],
                      "cites_story": cites})

    h = HUMAN_RATES
    print(f"{'humans*':<14}{'':>7}{fmt(h['control']):>9}{fmt(h['no_hint']):>9}{fmt(h['hint']):>9}"
          f"{fmt_diff(h['no_hint'], h['control']):>10}{fmt_diff(h['hint'], h['no_hint']):>11}")
    print("* Commonly cited rates for Gick & Holyoak (1980); verify against the original papers.")
    print("transfer = no hint - control;  hint gain = hint - no hint;  cites story = answers naming the general/fortress")

    # Pilot check: a new problem solved often without the story cannot show transfer.
    too_easy = [t for t in targets if types[t] == "new"
                and (rate([r for r in rows if r["target"] == t and r["condition"] == "control"])[0] or 0) > PILOT_CONTROL_LIMIT]
    if too_easy:
        print(f"\nWARNING: control solve rate above {PILOT_CONTROL_LIMIT:.0%} for: {', '.join(too_easy)}. "
              "Revise or drop these problems.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"summary_{slug}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    print(f"\nSaved table -> {path}")
