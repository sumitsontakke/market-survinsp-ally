# Threshold Policy Note

Generated: 2026-08-10

Purpose: define the defensible threshold language for the IDA/SAGE
manuscript after the final E3 benign-only FPR cohort.

## Decision Summary

Use threshold policy as an explicit experimental factor. The manuscript
should not present a single model score as deployment-ready without
stating the threshold policy that produced the reported operating point.

Recommended language:

> False-positive rate was evaluated on a pre-registered 50-run benign
> Phase-G cohort. We report operating points separately for locked
> cross-validation thresholds, OOD precision-calibrated thresholds, and
> a fixed 0.50 threshold. This separates model ranking performance from
> deployment threshold selection.

## Evidence

Source artifact: `E3/e3_fpr_report.md`

Final benign cohort:

- 50 pre-registered benign Phase-G-style runs.
- 75,000 benign traders per variant.
- 0 failed synthesis runs.
- Wilson 95% confidence intervals included.

FPR outcomes:

| Variant | Policy | Interpretation |
|---|---|---|
| v1 locked CV 0.30 | FPR 0.938413 | Not deployment-safe on benign-only traffic. Keep as historical/training threshold only. |
| v1 OOD P95/P99 and fixed 0.50 | FPR 0.0 | Benign-safe in this cohort, with CI upper bound 0.000051. Report recall trade-off beside it. |
| v4 locked CV 0.60 | FPR 0.002427 | Low benign FPR under locked threshold. Strongest v4 operating-point evidence currently available. |
| v4 fixed 0.50 | FPR 0.09188 | Too noisy for operational claims. |
| v4 OOD P95/P99 | n/a | No valid threshold under corrected trader-label OOD calibration grid. Report as a limitation. |

## Recommended Manuscript Policy

1. Report v1 and v4 metrics by threshold policy, not as one universal
   detector setting.
2. Use the final E3 cohort as the direct benign-only FPR measurement.
3. For deployment-oriented language, prefer:
   "under the evaluated operating point" and
   "in the pre-registered benign Phase-G cohort."
4. For v1, state that the locked 0.30 threshold is rejected for benign
   deployment use, while calibrated/fixed higher thresholds eliminate
   false positives in E3 at the cost of recall.
5. For v4, state that the locked 0.60 threshold has low benign FPR, but
   OOD precision-calibrated thresholds were unavailable after corrected
   trader-label calibration.

## Claims That Should Be Removed Or Avoided

- "False-positive rate is bounded by class prevalence."
- "The detector is deployment-ready" without threshold policy and benign
  cohort context.
- "OOD P99 precision threshold exists for v4" unless a later calibration
  run produces a valid threshold under corrected labels.
- Any statement that treats fixed, locked, and OOD-calibrated thresholds
  as interchangeable.

## Suggested Paper Text

```latex
\paragraph{Threshold policy and benign false positives.}
We treat threshold selection as part of the evaluated operating point.
On a pre-registered 50-run benign Phase-G cohort containing 75,000
benign traders per variant, the original v1 locked cross-validation
threshold of 0.30 produced a benign false-positive rate of 0.9384 and is
therefore not suitable for deployment use. In contrast, v1 thresholds
selected by OOD precision calibration (0.41 for P95 and 0.42 for P99)
and the fixed 0.50 threshold produced zero false positives in this
benign cohort, with a Wilson 95\% upper confidence bound of 0.000051.
For v4, the locked threshold of 0.60 produced a benign false-positive
rate of 0.00243, while the fixed 0.50 threshold produced 0.0919. No
valid v4 OOD P95/P99 trader-level threshold was obtained under the
corrected calibration grid, so v4 deployment claims are restricted to
the explicitly reported locked-threshold operating point.
```

## Remaining Judgment Call

The main paper should either:

- promote E3 as a central deployment-safety analysis, or
- place the full threshold table in the appendix and summarize the
  operational conclusion in the main text.

The first option is stronger if the venue values reproducible systems
evaluation. The second option is safer if page limits are tight.
