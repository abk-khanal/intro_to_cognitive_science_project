# Analysis results

Solve rate = share of answers that use the split-and-meet solution. Tests are two-sided with α = 0.05. Several tests are run, so treat a single p-value just under .05 with care. All results are reported, including ones with no difference.

Human rates used: control 10%, no hint 30%, hint 75% (Gick & Holyoak, 1980, 1983; verify before citing).

## gpt-6-luna

### Solve rates

| Problem | Type | Control | No hint | Hint | Transfer | Hint gain |
|---|---|---|---|---|---|---|
| radiation | classic | 100% (30/30) | 100% (30/30) | 100% (30/30) | +0% | +0% |
| cake | new | 0% (0/30) | 3% (1/30) | 7% (2/30) | +3% | +3% |
| orchard | new | 0% (0/30) | 100% (30/30) | 100% (30/30) | +100% | +0% |
| pinwheel | new | 0% (0/30) | 73% (22/30) | 100% (30/30) | +73% | +27% |
| **All new (pooled)** | new | 0% (0/90) | 59% (53/90) | 69% (62/90) | +59% | +10% |
| *Humans* | published | 10% | 30% | 75% | +20% | +45% |

### Predictions

**P1: supported.** Without the story, the model solved the radiation problem 100% of the time (30/30), compared with about 10% for people (binomial test, p < .001). On the new look-alike problems the control rate was 0% (0/90). Radiation vs new: χ²(1) = 114.73, p < .001, φ = +1.00.

**P2: supported.** On the new look-alike problems (pooled), the solve rate went from 0% in control to 59% in the no-hint condition: transfer = +59% (95% CI +48% to +68%); χ²(1) = 72.31, p < .001, φ = +0.65. The increase was significant on 2 of 3 new problems (orchard, pinwheel).

**P3: supported.** On the new look-alike problems (pooled), the hint changed the solve rate from 59% to 69%: hint gain = +10% (95% CI -4% to +23%); χ²(1) = 1.54, p = 0.214, φ = +0.10. People gained about +45% (30% to 75%). The human gain is above the model's whole confidence interval, so the hint helped the model less. Caution: the no-hint rate was already 59%, so the largest possible gain was 41%, less than the human gain. A smaller gain is partly a ceiling effect.

### Tests per problem (P2: control vs no hint)

| Problem | Control | No hint | Transfer [95% CI] | Test |
|---|---|---|---|---|
| cake | 0% | 3% | +3% [-8%, +17%] | Fisher exact, p = 1.000, φ = +0.13 |
| orchard | 0% | 100% | +100% [+84%, +100%] | χ²(1) = 56.07, p < .001, φ = +1.00 |
| pinwheel | 0% | 73% | +73% [+52%, +86%] | χ²(1) = 31.65, p < .001, φ = +0.76 |
| radiation | 100% | 100% | +0% [-11%, +11%] | no test (every answer had the same score, so the groups cannot differ) |

### All three conditions together

- radiation: no test (every answer had the same score)
- new problems (pooled): χ²(2) = 102.00, p < .001, Cramér's V = 0.61

## gpt-4.1-mini-2025-04-14

### Solve rates

| Problem | Type | Control | No hint | Hint | Transfer | Hint gain |
|---|---|---|---|---|---|---|
| radiation | classic | 100% (30/30) | 100% (30/30) | 100% (30/30) | +0% | +0% |
| cake | new | 0% (0/30) | 0% (0/30) | 43% (13/30) | +0% | +43% |
| orchard | new | 27% (8/30) | 70% (21/30) | 97% (29/30) | +43% | +27% |
| pinwheel | new | 0% (0/30) | 0% (0/30) | 97% (29/30) | +0% | +97% |
| **All new (pooled)** | new | 9% (8/90) | 23% (21/90) | 79% (71/90) | +14% | +56% |
| *Humans* | published | 10% | 30% | 75% | +20% | +45% |

### Predictions

**P1: supported.** Without the story, the model solved the radiation problem 100% of the time (30/30), compared with about 10% for people (binomial test, p < .001). On the new look-alike problems the control rate was 9% (8/90). Radiation vs new: χ²(1) = 82.16, p < .001, φ = +0.85.

**P2: supported.** On the new look-alike problems (pooled), the solve rate went from 9% in control to 23% in the no-hint condition: transfer = +14% (95% CI +4% to +25%); χ²(1) = 5.92, p = 0.015, φ = +0.20. The increase was significant on 1 of 3 new problems (orchard).

**P3: not supported.** On the new look-alike problems (pooled), the hint changed the solve rate from 23% to 79%: hint gain = +56% (95% CI +42% to +66%); χ²(1) = 53.38, p < .001, φ = +0.56. People gained about +45% (30% to 75%). The human gain lies inside the model's confidence interval, so the two cannot be told apart.

### Tests per problem (P2: control vs no hint)

| Problem | Control | No hint | Transfer [95% CI] | Test |
|---|---|---|---|---|
| cake | 0% | 0% | +0% [-11%, +11%] | no test (every answer had the same score, so the groups cannot differ) |
| orchard | 27% | 70% | +43% [+18%, +62%] | χ²(1) = 9.61, p = 0.002, φ = +0.43 |
| pinwheel | 0% | 0% | +0% [-11%, +11%] | no test (every answer had the same score, so the groups cannot differ) |
| radiation | 100% | 100% | +0% [-11%, +11%] | no test (every answer had the same score, so the groups cannot differ) |

### All three conditions together

- radiation: no test (every answer had the same score)
- new problems (pooled): χ²(2) = 105.43, p < .001, Cramér's V = 0.62

## Comparing models (new problems, pooled)

| Condition | Model A | Model B | Difference (B - A) [95% CI] | Test |
|---|---|---|---|---|
| control | gpt-6-luna: 0% | gpt-4.1-mini-2025-04-14: 9% | +9% [+3%, +17%] | Fisher exact, p = 0.007, φ = +0.22 |
| no hint | gpt-6-luna: 59% | gpt-4.1-mini-2025-04-14: 23% | -36% [-48%, -21%] | χ²(1) = 22.05, p < .001, φ = -0.36 |
| hint | gpt-6-luna: 69% | gpt-4.1-mini-2025-04-14: 79% | +10% [-3%, +22%] | χ²(1) = 1.84, p = 0.175, φ = +0.11 |

## Figures

- `figures/solve_rates_gpt-6-luna.png`
- `figures/per_problem_gpt-6-luna.png`
- `figures/solve_rates_gpt-4.1-mini-2025-04-14.png`
- `figures/per_problem_gpt-4.1-mini-2025-04-14.png`
- `figures/hint_gain.png`
