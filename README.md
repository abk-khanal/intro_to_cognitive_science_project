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
cp .env.example .env        # then open .env and add your OpenAI key and model names
```

`.env` holds three settings:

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

## Output files (in `data/`)

| File | Contents |
|---|---|
| `raw/<model>.jsonl` | Every trial: full conversation, answer, exact model version, temperature, story order, seed, token usage, time |
| `scored/<model>.jsonl` | The same, plus `solved`, the judge's reason, and `mentions_source` (answer names the general or fortress) |
| `results/summary_<model>.csv` | Solve rate per condition, transfer, and hint gain for each problem |
| `results/handcheck_<model>.csv` | Your hand-scoring sample |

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
