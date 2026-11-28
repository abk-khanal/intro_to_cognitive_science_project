"""Chi-square tests for the three predictions, plus figures for the report.

P1 (memorization): without the story, the model solves the classic radiation
    problem far more often than people do, but rarely solves the new problems.
P2 (transfer): on the new problems, the no-hint rate is higher than the control rate.
P3 (hint gap): the hint helps the model less than it helps people.

Run with: python -m analogy analyze --model <model> [<second model> ...]
"""

import csv
import math

from .config import HUMAN_RATES, PILOT_CONTROL_LIMIT, RESULTS_DIR, SCORED_DIR, model_slug
from .runner import read_jsonl
from .stimuli import CONDITIONS

ALPHA = 0.05
Z95 = 1.959964
CONDITION_LABELS = {"control": "Control", "no_hint": "No hint", "hint": "Hint"}


# ---------------------------------------------------------------- basic counts

def count(rows: list[dict]) -> tuple[int, int]:
    """(number solved, number of answers that could be scored)."""
    valid = [r["solved"] for r in rows if r.get("solved") is not None]
    return sum(bool(v) for v in valid), len(valid)


def pick(rows: list[dict], condition: str | None = None, target_type: str | None = None,
         target: str | None = None) -> list[dict]:
    return [r for r in rows
            if (condition is None or r["condition"] == condition)
            and (target_type is None or r["target_type"] == target_type)
            and (target is None or r["target"] == target)]


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson 95% confidence interval for a proportion k/n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def newcombe_diff(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Difference p2 - p1 with Newcombe's 95% interval (built from two Wilson intervals)."""
    if n1 == 0 or n2 == 0:
        return (math.nan, math.nan, math.nan)
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p2 - p1
    lo = d - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    hi = d + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    return (d, lo, hi)


# ---------------------------------------------------------------- tests

def compare_two(label_a: str, a: tuple[int, int], label_b: str, b: tuple[int, int]) -> dict:
    """2x2 test of solve rate in group A vs group B.

    Uses a chi-square test (with Yates' correction). If any expected count is
    below 5, it uses Fisher's exact test instead, which is accurate for small counts.
    """
    from scipy.stats import chi2_contingency, fisher_exact

    (ka, na), (kb, nb) = a, b
    d, lo, hi = newcombe_diff(ka, na, kb, nb)
    out = {"a_label": label_a, "a_solved": ka, "a_n": na, "a_rate": ka / na if na else math.nan,
           "b_label": label_b, "b_solved": kb, "b_n": nb, "b_rate": kb / nb if nb else math.nan,
           "diff": d, "ci_low": lo, "ci_high": hi,
           "method": "", "statistic": math.nan, "df": math.nan, "p": math.nan,
           "effect_name": "phi", "effect": math.nan, "note": ""}
    if na == 0 or nb == 0:
        out.update(method="none", note="no data for one group")
        return out
    table = [[ka, na - ka], [kb, nb - kb]]
    solved_total, failed_total = ka + kb, (na - ka) + (nb - kb)
    if solved_total == 0 or failed_total == 0:
        out.update(method="none", p=1.0, effect=0.0,
                   note="every answer had the same score, so the groups cannot differ")
        return out

    # Signed phi: positive means group B has the higher solve rate.
    phi = (table[1][0] * table[0][1] - table[1][1] * table[0][0]) / math.sqrt(
        na * nb * solved_total * failed_total)
    chi2, p, df, expected = chi2_contingency(table, correction=True)
    if (expected < 5).any():
        _, p_fisher = fisher_exact(table)
        out.update(method="Fisher exact", p=float(p_fisher),
                   note="some expected counts below 5, so Fisher's exact test was used")
    else:
        out.update(method="chi-square (Yates)", statistic=float(chi2), df=int(df), p=float(p))
    out["effect"] = phi
    return out


def compare_conditions(rows: list[dict]) -> dict:
    """3x2 chi-square test: does the solve rate differ across the three conditions?"""
    from scipy.stats import chi2_contingency

    counts = {c: count(pick(rows, condition=c)) for c in CONDITIONS}
    present = {c: kn for c, kn in counts.items() if kn[1] > 0}
    out = {"counts": counts, "method": "chi-square", "statistic": math.nan, "df": math.nan,
           "p": math.nan, "effect_name": "Cramer's V", "effect": math.nan, "note": ""}
    if len(present) < 2:
        out.update(method="none", note="fewer than two conditions have data")
        return out
    table = [[k, n - k] for k, n in present.values()]
    if sum(r[0] for r in table) == 0 or sum(r[1] for r in table) == 0:
        out.update(method="none", p=1.0, effect=0.0, note="every answer had the same score")
        return out
    chi2, p, df, expected = chi2_contingency(table, correction=False)
    n = sum(r[0] + r[1] for r in table)
    out.update(statistic=float(chi2), df=int(df), p=float(p), effect=math.sqrt(chi2 / n))
    if (expected < 5).any():
        out["note"] = "some expected counts below 5; treat this p-value as approximate"
    return out


def compare_to_human(k: int, n: int, human_rate: float) -> dict:
    """Two-sided exact binomial test of the model's rate against a published human rate."""
    from scipy.stats import binomtest

    if n == 0:
        return {"rate": math.nan, "human": human_rate, "p": math.nan, "ci_low": math.nan, "ci_high": math.nan}
    lo, hi = wilson(k, n)
    return {"rate": k / n, "human": human_rate, "p": float(binomtest(k, n, human_rate).pvalue),
            "ci_low": lo, "ci_high": hi, "solved": k, "n": n}


# ---------------------------------------------------------------- one model

def analyze_model(rows: list[dict]) -> dict:
    """Run every test for one model. Returns a dict used for printing, CSV, and markdown."""
    types = {r["target"]: r["target_type"] for r in rows}
    # Classic problem first, then the new problems.
    targets = sorted(dict.fromkeys(r["target"] for r in rows), key=lambda t: types[t] != "classic")
    new_targets = [t for t in targets if types[t] == "new"]
    classic_targets = [t for t in targets if types[t] == "classic"]
    new = pick(rows, target_type="new")
    classic = pick(rows, target_type="classic")

    def by(cond, subset):
        return count(pick(subset, condition=cond))

    tests = []  # flat list of 2x2 results, one per CSV row

    def add(prediction, group, result):
        tests.append({"prediction": prediction, "group": group, **result})
        return result

    # P1: memorization
    p1_human = compare_to_human(*by("control", classic), HUMAN_RATES["control"]) if classic else None
    p1_vs_new = add("P1", "control condition",
                    compare_two("new problems", by("control", new), "radiation", by("control", classic)))

    # P2: transfer (control -> no hint)
    p2_pooled = add("P2", "new problems (pooled)",
                    compare_two("control", by("control", new), "no hint", by("no_hint", new)))
    p2_each = {t: add("P2", t, compare_two("control", by("control", pick(rows, target=t)),
                                           "no hint", by("no_hint", pick(rows, target=t))))
               for t in new_targets + classic_targets}

    # P3: hint gain (no hint -> hint)
    p3_pooled = add("P3", "new problems (pooled)",
                    compare_two("no hint", by("no_hint", new), "hint", by("hint", new)))
    p3_classic = add("P3", "radiation",
                     compare_two("no hint", by("no_hint", classic), "hint", by("hint", classic))) if classic else None

    overall = {name: compare_conditions(subset) for name, subset in
               [("radiation", classic), ("new problems (pooled)", new)] if subset}

    return {"targets": targets, "types": types, "new_targets": new_targets,
            "rates": {t: {c: count(pick(rows, condition=c, target=t)) for c in CONDITIONS} for t in targets},
            "pooled_new": {c: by(c, new) for c in CONDITIONS},
            "pooled_classic": {c: by(c, classic) for c in CONDITIONS},
            "p1_human": p1_human, "p1_vs_new": p1_vs_new,
            "p2_pooled": p2_pooled, "p2_each": p2_each,
            "p3_pooled": p3_pooled, "p3_classic": p3_classic,
            "overall": overall, "tests": tests}


def compare_models(results: dict[str, dict]) -> list[dict]:
    """For each condition, compare the first model with each other model on the pooled new problems."""
    names = list(results)
    out = []
    for other in names[1:]:
        for c in CONDITIONS:
            r = compare_two(names[0], results[names[0]]["pooled_new"][c],
                            other, results[other]["pooled_new"][c])
            out.append({"prediction": "models", "group": f"new problems, {CONDITION_LABELS[c].lower()}", **r})
    return out


# ---------------------------------------------------------------- verdicts (plain language)

def pct(x: float) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.0%}"


def pval(p: float) -> str:
    if p is None or math.isnan(p):
        return "p = n/a"
    return "p < .001" if p < 0.001 else f"p = {p:.3f}"


def test_text(r: dict) -> str:
    if r["method"] == "none":
        return f"no test ({r['note']})"
    stat = f"χ²({r['df']}) = {r['statistic']:.2f}, " if r["method"].startswith("chi") else "Fisher exact, "
    return f"{stat}{pval(r['p'])}, φ = {r['effect']:+.2f}"


def significant_increase(r: dict) -> bool:
    return r["method"] != "none" and r["p"] < ALPHA and r["diff"] > 0


def verdicts(res: dict) -> dict[str, tuple[str, str]]:
    """(label, explanation) for each prediction."""
    out = {}

    # P1
    h, vs_new = res["p1_human"], res["p1_vs_new"]
    if h is None:
        out["P1"] = ("not tested", "No radiation (classic) answers were found.")
    else:
        new_rate = vs_new["a_rate"]
        parts = [h["rate"] > h["human"] and h["p"] < ALPHA,
                 not math.isnan(new_rate) and new_rate < PILOT_CONTROL_LIMIT,
                 significant_increase(vs_new)]
        label = "supported" if all(parts) else ("partly supported" if any(parts) else "not supported")
        out["P1"] = (label,
                     f"Without the story, the model solved the radiation problem {pct(h['rate'])} of the time "
                     f"({h['solved']}/{h['n']}), compared with about {pct(h['human'])} for people "
                     f"(binomial test, {pval(h['p'])}). On the new look-alike problems the control rate was "
                     f"{pct(new_rate)} ({vs_new['a_solved']}/{vs_new['a_n']}). Radiation vs new: {test_text(vs_new)}.")

    # P2
    r = res["p2_pooled"]
    each = [t for t in res["new_targets"] if significant_increase(res["p2_each"][t])]
    label = "supported" if significant_increase(r) else "not supported"
    out["P2"] = (label,
                 f"On the new look-alike problems (pooled), the solve rate went from {pct(r['a_rate'])} in control "
                 f"to {pct(r['b_rate'])} in the no-hint condition: transfer = {r['diff']:+.0%} "
                 f"(95% CI {r['ci_low']:+.0%} to {r['ci_high']:+.0%}); {test_text(r)}. "
                 f"The increase was significant on {len(each)} of {len(res['new_targets'])} new problems"
                 + (f" ({', '.join(each)})." if each else "."))

    # P3
    r = res["p3_pooled"]
    human_gain = HUMAN_RATES["hint"] - HUMAN_RATES["no_hint"]
    if math.isnan(r["diff"]):
        out["P3"] = ("not tested", "The no-hint or hint condition has no answers.")
    else:
        if r["ci_high"] < human_gain:
            label = "supported"
            why = "The human gain is above the model's whole confidence interval, so the hint helped the model less."
        elif r["ci_low"] > human_gain:
            label = "not supported (opposite)"
            why = "The model's whole confidence interval is above the human gain, so the hint helped the model more."
        else:
            label = "not supported"
            why = "The human gain lies inside the model's confidence interval, so the two cannot be told apart."
        room = 1 - r["a_rate"]
        ceiling = ""
        if room < human_gain:
            ceiling = (f" Caution: the no-hint rate was already {pct(r['a_rate'])}, so the largest possible gain was "
                       f"{room:.0%}, less than the human gain. A smaller gain is partly a ceiling effect.")
        out["P3"] = (label,
                     f"On the new look-alike problems (pooled), the hint changed the solve rate from {pct(r['a_rate'])} "
                     f"to {pct(r['b_rate'])}: hint gain = {r['diff']:+.0%} (95% CI {r['ci_low']:+.0%} to "
                     f"{r['ci_high']:+.0%}); {test_text(r)}. People gained about {human_gain:+.0%} "
                     f"({pct(HUMAN_RATES['no_hint'])} to {pct(HUMAN_RATES['hint'])}). {why}{ceiling}")
    return out


# ---------------------------------------------------------------- output

def print_model(model: str, res: dict) -> None:
    print(f"\n=== {model} ===")
    print(f"{'group':<26}{'compare':<22}{'rates':<16}{'diff [95% CI]':<24}test")
    for t in res["tests"]:
        rates = f"{pct(t['a_rate'])} -> {pct(t['b_rate'])}"
        diff = "n/a" if math.isnan(t["diff"]) else f"{t['diff']:+.0%} [{t['ci_low']:+.0%}, {t['ci_high']:+.0%}]"
        print(f"{t['prediction'] + ' ' + t['group']:<26}{t['a_label'] + ' vs ' + t['b_label']:<22}"
              f"{rates:<16}{diff:<24}{test_text(t)}")
    for name, o in res["overall"].items():
        if o["method"] == "none":
            print(f"All 3 conditions, {name}: no test ({o['note']})")
        else:
            print(f"All 3 conditions, {name}: χ²({o['df']}) = {o['statistic']:.2f}, {pval(o['p'])}, "
                  f"Cramér's V = {o['effect']:.2f}" + (f"  [{o['note']}]" if o["note"] else ""))
    print()
    for p, (label, text) in verdicts(res).items():
        print(f"{p}: {label.upper()}")
    for t in res["tests"]:
        if t["note"] and t["method"] != "none":
            print("Note: Fisher's exact test was used where expected counts were below 5.")
            break


CSV_FIELDS = ["prediction", "group", "a_label", "a_solved", "a_n", "a_rate", "b_label", "b_solved", "b_n",
              "b_rate", "diff", "ci_low", "ci_high", "method", "statistic", "df", "p", "effect_name", "effect", "note"]


def write_csv(path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def markdown(results: dict[str, dict], model_tests: list[dict], figures: list[str]) -> str:
    lines = ["# Analysis results", "",
             "Solve rate = share of answers that use the split-and-meet solution. "
             f"Tests are two-sided with α = {ALPHA}. Several tests are run, so treat a single p-value "
             "just under .05 with care. All results are reported, including ones with no difference.", "",
             f"Human rates used: control {pct(HUMAN_RATES['control'])}, no hint {pct(HUMAN_RATES['no_hint'])}, "
             f"hint {pct(HUMAN_RATES['hint'])} (Gick & Holyoak, 1980, 1983; verify before citing).", ""]
    for model, res in results.items():
        lines += [f"## {model}", "", "### Solve rates", "",
                  "| Problem | Type | Control | No hint | Hint | Transfer | Hint gain |",
                  "|---|---|---|---|---|---|---|"]
        rows = [(t, res["types"][t], res["rates"][t]) for t in res["targets"]]
        if len(res["new_targets"]) > 1:
            rows.append(("**All new (pooled)**", "new", res["pooled_new"]))
        rows.append(("*Humans*", "published", None))
        for name, kind, rates in rows:
            if rates is None:
                h = HUMAN_RATES
                cells = [pct(h[c]) for c in CONDITIONS]
                tr, hg = h["no_hint"] - h["control"], h["hint"] - h["no_hint"]
            else:
                r = {c: (k / n if n else math.nan) for c, (k, n) in rates.items()}
                cells = [f"{pct(r[c])} ({rates[c][0]}/{rates[c][1]})" for c in CONDITIONS]
                tr, hg = r["no_hint"] - r["control"], r["hint"] - r["no_hint"]
            fmt = lambda x: "n/a" if math.isnan(x) else f"{x:+.0%}"
            lines.append(f"| {name} | {kind} | " + " | ".join(cells) + f" | {fmt(tr)} | {fmt(hg)} |")
        lines += ["", "### Predictions", ""]
        for p, (label, text) in verdicts(res).items():
            lines += [f"**{p}: {label}.** {text}", ""]
        lines += ["### Tests per problem (P2: control vs no hint)", "",
                  "| Problem | Control | No hint | Transfer [95% CI] | Test |", "|---|---|---|---|---|"]
        for t, r in res["p2_each"].items():
            lines.append(f"| {t} | {pct(r['a_rate'])} | {pct(r['b_rate'])} | "
                         f"{r['diff']:+.0%} [{r['ci_low']:+.0%}, {r['ci_high']:+.0%}] | {test_text(r)} |")
        lines += ["", "### All three conditions together", ""]
        for name, o in res["overall"].items():
            if o["method"] == "none":
                lines.append(f"- {name}: no test ({o['note']})")
            else:
                lines.append(f"- {name}: χ²({o['df']}) = {o['statistic']:.2f}, {pval(o['p'])}, "
                             f"Cramér's V = {o['effect']:.2f}" + (f" ({o['note']})" if o["note"] else ""))
        lines.append("")
    if model_tests:
        lines += ["## Comparing models (new problems, pooled)", "",
                  "| Condition | Model A | Model B | Difference (B - A) [95% CI] | Test |", "|---|---|---|---|---|"]
        for r in model_tests:
            lines.append(f"| {r['group'].split(', ')[-1]} | {r['a_label']}: {pct(r['a_rate'])} | "
                         f"{r['b_label']}: {pct(r['b_rate'])} | {r['diff']:+.0%} [{r['ci_low']:+.0%}, "
                         f"{r['ci_high']:+.0%}] | {test_text(r)} |")
        lines.append("")
    if figures:
        lines += ["## Figures", ""] + [f"- `{f}`" for f in figures] + [""]
    return "\n".join(lines)


# ---------------------------------------------------------------- figures

# Colorblind-checked categorical slots (blue, orange, aqua), one per condition.
COLORS = {"control": "#2a78d6", "no_hint": "#eb6834", "hint": "#1baf7a"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _bars(ax, groups: list[tuple[str, dict | None]], show_values: bool = True):
    """Grouped bars: one group per entry, one bar per condition. A None dict means humans."""
    width = 0.26
    for i, c in enumerate(CONDITIONS):
        for g, (name, counts) in enumerate(groups):
            x = g + (i - 1) * width
            if counts is None:
                rate, err = HUMAN_RATES[c], None
                ax.bar(x, rate, width * 0.92, color="white", edgecolor=COLORS[c], hatch="///", linewidth=1.2)
            else:
                k, n = counts[c]
                if n == 0:
                    continue
                rate = k / n
                lo, hi = wilson(k, n)
                err = [[rate - lo], [hi - rate]]
                ax.bar(x, rate, width * 0.92, color=COLORS[c],
                       label=CONDITION_LABELS[c] if g == 0 else None)
                ax.errorbar(x, rate, yerr=err, color=INK, capsize=3, linewidth=1)
            if show_values:
                ax.text(x, rate + 0.02 if err is None else min(rate + err[1][0], 1) + 0.02,
                        f"{rate:.0%}", ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([name for name, _ in groups])
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylabel("Solve rate (split-and-meet)", color=INK)
    _style(ax)


def make_figures(results: dict[str, dict], out_dir) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
    paths = []
    human_patch = Patch(facecolor="white", edgecolor=MUTED, hatch="///", label="Humans (published)")

    for model, res in results.items():
        slug = model_slug(model)
        # 1. Radiation vs pooled new problems vs humans
        groups = []
        if any(n for _, n in res["pooled_classic"].values()):
            groups.append(("Radiation\n(classic)", res["pooled_classic"]))
        if any(n for _, n in res["pooled_new"].values()):
            groups.append(("New look-alike\nproblems (pooled)", res["pooled_new"]))
        groups.append(("Humans\n(Gick & Holyoak)", None))
        fig, ax = plt.subplots(figsize=(6.5, 4))
        _bars(ax, groups)
        handles, _ = ax.get_legend_handles_labels()
        ax.legend(handles=handles + [human_patch], frameon=False, ncol=4, loc="upper center",
                  bbox_to_anchor=(0.5, -0.15))
        ax.set_title(f"Solve rate by condition: {model}", color=INK)
        fig.tight_layout()
        path = out_dir / f"solve_rates_{slug}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        paths.append(path)

        # 2. Each problem
        fig, ax = plt.subplots(figsize=(max(6.5, 1.4 * len(res["targets"])), 4))
        _bars(ax, [(t, res["rates"][t]) for t in res["targets"]], show_values=False)
        ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
        ax.set_title(f"Solve rate per problem: {model}  (error bars = 95% CI)", color=INK)
        fig.tight_layout()
        path = out_dir / f"per_problem_{slug}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        paths.append(path)

    # 3. Transfer and hint gain per model, next to the human values
    human = {"Transfer\n(no hint - control)": HUMAN_RATES["no_hint"] - HUMAN_RATES["control"],
             "Hint gain\n(hint - no hint)": HUMAN_RATES["hint"] - HUMAN_RATES["no_hint"]}
    models = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(8, 1.4 + 0.6 * len(models)), sharey=True)
    for ax, (name, key) in zip(axes, [(list(human)[0], "p2_pooled"), (list(human)[1], "p3_pooled")]):
        for y, model in enumerate(models):
            r = results[model][key]
            if math.isnan(r["diff"]):
                continue
            ax.errorbar(r["diff"], y, xerr=[[r["diff"] - r["ci_low"]], [r["ci_high"] - r["diff"]]],
                        fmt="o", color=COLORS["control"], markersize=8, capsize=4, linewidth=2)
            ax.text(r["diff"], y + 0.3, f"{r['diff']:+.0%}", ha="center", fontsize=8, color=MUTED)
        ax.axvline(human[name], color=COLORS["no_hint"], linestyle="--", linewidth=2)
        ax.text(human[name], len(models) - 0.45, f" humans {human[name]:+.0%}", color=INK, fontsize=8)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_xlim(-1, 1)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0%}")
        ax.set_title(name + ", new problems", color=INK)
        ax.set_ylim(-0.6, len(models) - 0.2)
        _style(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels(models)
    fig.text(0.5, 0.01, "Dots = model (95% CI); dashed line = people", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path = out_dir / "hint_gain.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    paths.append(path)
    return paths


# ---------------------------------------------------------------- entry point

def analyze(models: list[str], figures: bool = True) -> dict[str, dict]:
    results = {}
    for model in models:
        rows = read_jsonl(SCORED_DIR / f"{model_slug(model)}.jsonl")
        if not rows:
            raise SystemExit(f"No scored answers for {model}. Run: python -m analogy score --model {model}")
        results[model] = analyze_model(rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for model, res in results.items():
        print_model(model, res)
        write_csv(RESULTS_DIR / f"stats_{model_slug(model)}.csv", res["tests"])

    model_tests = compare_models(results) if len(results) > 1 else []
    if model_tests:
        print("\n=== Comparing models (new problems, pooled) ===")
        for r in model_tests:
            print(f"{r['group']:<28}{r['a_label']} {pct(r['a_rate'])} vs {r['b_label']} {pct(r['b_rate'])}: "
                  f"{test_text(r)}")
        write_csv(RESULTS_DIR / "stats_model_comparison.csv", model_tests)

    paths = make_figures(results, RESULTS_DIR / "figures") if figures else []
    rel = [str(p.relative_to(RESULTS_DIR)) for p in paths]
    (RESULTS_DIR / "analysis.md").write_text(markdown(results, model_tests, rel), encoding="utf-8")
    print(f"\nSaved stats, figures, and analysis.md -> {RESULTS_DIR}")
    return results
