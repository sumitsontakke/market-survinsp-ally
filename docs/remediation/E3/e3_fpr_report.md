# Workstream E3 - benign-only FPR final

Status: final result from the pre-registered E3 benign cohort.
This is the intended final benign-only FPR denominator for E3.
The cohort was generated before scoring from PREREGISTRATION.json.

## Cohort

- Benign runs scored: 50.
- Benign traders scored by v1: 75000.
- Benign traders scored by v4: 75000.
- Selection rule: all synthesized `E3_BENIGN_RUN*` directories from the pre-registered final cohort.
- Re-running the scorer uses all synthesized final runs and cached graphs.

## FPR Results

| Variant | Threshold policy | Threshold | False positives | Benign traders | FPR | 95% CI |
|---|---|---:|---:|---:|---:|---:|
| v1 | locked_cv_threshold | 0.3 | 70381 | 75000 | 0.938413 | [0.93667, 0.940111] |
| v1 | ood_p95_precision_threshold | 0.41 | 0 | 75000 | 0.0 | [0.0, 5.1e-05] |
| v1 | ood_p99_precision_threshold | 0.42 | 0 | 75000 | 0.0 | [0.0, 5.1e-05] |
| v1 | fixed_0.50 | 0.5 | 0 | 75000 | 0.0 | [0.0, 5.1e-05] |
| v4 | locked_cv_threshold | 0.6 | 182 | 75000 | 0.002427 | [0.002099, 0.002805] |
| v4 | ood_p95_precision_threshold | n/a | n/a | 75000 | n/a | n/a |
| v4 | ood_p99_precision_threshold | n/a | n/a | 75000 | n/a | n/a |
| v4 | fixed_0.50 | 0.5 | 6891 | 75000 | 0.09188 | [0.089834, 0.093968] |

## Threshold Calibration

| Variant | OOD P99 threshold | OOD precision | OOD recall |
|---|---:|---:|---:|
| v1 | 0.42 | 1.0 | 0.0721 |
| v4 | n/a | n/a | 0.0 |

## Submission Use

- Safe to cite as the final E3 benign-only FPR measurement.
- Keep PREREGISTRATION.json, SYNTHESIS_STATUS.json, and this report together.
- Remaining reviewer judgement: whether thresholds should be locked, OOD-P95, or OOD-P99.


