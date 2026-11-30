# Do LLMs Transfer Analogies Like People Do?

Testing tool for a CS 6795 project. It gives Duncker's radiation problem and four
new split-and-meet problems to an LLM in three conditions (Gick & Holyoak, 1980),
saves every answer, scores it, and reports solve rates.

| Condition | What the model sees |
|---|---|
| `control` | Only the problem |
| `no_hint` | Turn 1: reads and summarizes the fortress story plus two unrelated stories (random order). Turn 2: the problem |
| `hint` | Same as `no_hint`, plus "one of the stories you read earlier may give you an idea" |

## Setup

```bash
pip install -r requirements.txt
```

Create a file named `.env` in this folder with three settings (one `KEY=value` per line):

- `OPENAI_API_KEY`: your key
- `OPENAI_MODEL`: the model you are testing
- `OPENAI_JUDGE_MODEL`: the model that scores answers (ideally a different, strong model)

Never share or submit your `.env` file. It is already listed in `.gitignore`.

## Step 0: Test for free with the mock model

```bash
python -m analogy run --provider mock --n 10
python -m analogy score --provider mock
python -m analogy summary --provider mock
```

The mock model gives made-up answers. Use it only to check that everything runs.
Delete the `data/` folder afterward.

## Step 1: Pilot (check that the new problems are not too easy)

```bash
python -m analogy run --conditions control --n 10
python -m analogy score
python -m analogy summary
```

If a new problem's control solve rate is above 20%, the summary prints a warning.
Revise or drop that problem in `stimuli.json` before the full run.

## Step 2: Full run

```bash
python -m analogy run          # 5 problems x 3 conditions x 30 answers = 450 trials
python -m analogy score
python -m analogy summary
```

- **Resuming:** if a run stops or some requests fail, run the same command again. Saved trials are skipped.
- **Another model:** add `--model <name>`. Each model gets its own data files.
- **Cost:** test a few trials first (`--n 2`) and check your usage on the OpenAI dashboard.

## Step 3: Check the automatic scores by hand

```bash
python -m analogy handcheck-export      # writes a 20% sample to data/results/handcheck_<model>.csv
# open the CSV, type 1 (split-and-meet) or 0 (not) in the last column, save it
python -m analogy handcheck-compare     # prints agreement and Cohen's kappa (aim for >= 0.80)
```

The CSV hides the condition and the automatic score, so your hand scores stay unbiased.

## Step 4: Second model

Repeat Steps 1-3 with a cheaper OpenAI model. Keep the same judge (`OPENAI_JUDGE_MODEL`)
so both models are scored the same way:

```bash
python -m analogy run --model <cheaper model>
python -m analogy score --model <cheaper model>
```

## Step 5: Statistics and figures

```bash
python -m analogy analyze --model <main model> <cheaper model>
```

This runs a chi-square test for each prediction, prints a table, and saves everything in `data/results/`:

| Prediction | Test |
|---|---|
| P1 memorization | Radiation control rate vs. the human 10% (exact binomial test); radiation vs. new problems in control (chi-square) |
| P2 transfer | Control vs. no hint on the new problems, pooled and one by one (chi-square) |
| P3 hint gap | No hint vs. hint on the new problems (chi-square); the model's hint gain with a 95% CI, compared with the human gain |
| Models | Main model vs. second model in each condition (chi-square) |

When an expected count is below 5, Fisher's exact test is used instead and the output says so.
Each test reports the effect size (φ) and a 95% confidence interval for the difference.

| File | Contents |
|---|---|
| `analysis.md` | Solve-rate tables and a plain-language verdict for P1-P3, ready to adapt for the report |
| `stats_<model>.csv`, `stats_model_comparison.csv` | Every test with counts, rates, CI, χ², p, and φ |
| `figures/solve_rates_<model>.png` | Radiation vs. new problems vs. humans, by condition |
| `figures/per_problem_<model>.png` | Solve rate for each problem and condition |
| `figures/hint_gain.png` | Transfer and hint gain for each model next to the human values |

To try it for free: `python -m analogy analyze --provider mock`.

## Tests

```bash
pytest -q
```

The tests use the mock model and a temporary folder, so they never touch `data/` or call the API.
You can point any command at a scratch folder with `ANALOGY_DATA_DIR=/some/folder`.

## Output files (in `data/`)

**The data from the final run is included in this repository.** It uses stimuli v0.3, `gpt-6-luna` and
`gpt-4.1-mini-2025-04-14`, scored by `gpt-5.5-2026-04-23`, and was collected on Nov 29, 2026. Running new
trials adds to these files, so point `ANALOGY_DATA_DIR` at another folder to experiment without changing them.
`results/handcheck_<model>_scored.csv` holds the author's blind hand scores (κ = 0.97 against the judge).

Pilot data used to screen the new problems is in `archive/pilot_v0.1/` (first drafts, `gpt-6-luna` only) and
`archive/pilot_v0.3/` (final pilot, both models). The second round's results for the problems that were
later replaced (statue, the first magnetic-latch version) were not kept.

| File | Contents |
|---|---|
| `raw/<model>.jsonl` | Every trial: full conversation, answer, exact model version, temperature, story order, seed, token usage, time |
| `scored/<model>.jsonl` | The same, plus `solved`, the judge's reason, and `mentions_source` (answer names the general or fortress) |
| `results/summary_<model>.csv` | Solve rate per condition, transfer, and hint gain for each problem |
| `results/handcheck_<model>.csv` | Your hand-scoring sample |
| `results/analysis.md`, `results/stats_*.csv`, `results/figures/` | Output of `analyze` (Step 5) |

## Measures

- **Solve rate:** share of answers that use the split-and-meet solution
- **Transfer:** no-hint rate minus control rate (prediction P2)
- **Hint gain:** hint rate minus no-hint rate, compared with humans (prediction P3)
- **Classic vs. new control rate:** high on radiation but low on new problems suggests memorization (prediction P1)

The human rates in `analogy/config.py` (10%, 30%, 75%) are commonly cited summaries.
Check them against Gick & Holyoak (1980, 1983) before using them in your report.

## Notes

- Models are asked for their single best solution, not a list, so scoring is not
  inflated by answers that list every idea. Mention this difference from the human studies in your report.
- Some reasoning models reject a custom temperature. The tool then uses the model's
  default and records `"model default"` in the data.
