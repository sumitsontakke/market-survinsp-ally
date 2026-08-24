# C3 — Paired v1-vs-v4 per-run recall analysis

* Runs paired: **50**
* v1 mean per-run recall: **0.4060 ± 0.1020**
* v4 mean per-run recall: **0.7528 ± 0.2815**

## Paired difference (v4 − v1)

* Mean paired difference: **+0.3468**
* SD of paired differences: 0.2346
* 95% CI (t-distribution): **[+0.2801, +0.4134]**
* 95% CI (bootstrap, n=10000 iters, seed=42): **[+0.2802, +0.4085]**

## Wilcoxon signed-rank test (two-sided)

* Statistic: 46.0000
* p-value: 3.404e-11

## Sign test

* v4 better than v1 in **45 / 50** runs
* v1 better than v4 in 5 runs
* Ties: 0

## Per-family breakdown

| Family | N | v1 mean | v4 mean | Δ mean | Δ SD | v4 wins |
|---|---:|---:|---:|---:|---:|---:|
| clique | 18 | 0.3856 | 0.7081 | +0.3225 | 0.3491 | 13/18 |
| mixed | 21 | 0.3936 | 0.7060 | +0.3124 | 0.1384 | 21/21 |
| ring | 11 | 0.4631 | 0.9153 | +0.4522 | 0.0912 | 11/11 |

## Audit reference (from AUDIT.md § 6)

Expected values:
* v1 per-run recall: 0.406 ± 0.102
* v4 per-run recall: 0.753 ± 0.282
* Paired diff: +0.347, 95% CI [0.282, 0.412]
* v4 better in 45/50 runs

If the numbers above differ from what this script produces,
the discrepancy is itself a finding — either the artefact
changed since the audit or the audit computed something
slightly different (e.g., a subset of runs).
