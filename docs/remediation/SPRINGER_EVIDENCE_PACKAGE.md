# Springer Evidence Package

Generated: 2026-08-10

Purpose: provide a single submission-facing map from audit risks to
verified remediation artifacts. This file is the recommended starting
point for manuscript integration, reviewer response drafting, and
release-readiness review.

## Current Status

The project is materially stronger than the audited main-branch version.
The largest completed upgrade is Workstream E3: a final pre-registered
50-run benign Phase-G cohort was generated, synthesized, scored, and
verified. This replaces the earlier sentinel/pilot false-positive-rate
evidence with a real benign-only denominator.

Submission readiness is not yet final. The remaining high-risk gates are
matched v4 family-disjoint evaluation, manuscript FIXME cleanup, exact
Springer venue/template confirmation, and final claim-to-evidence review.

## Evidence Inventory

| Workstream | Status | Primary artifact | Submission use |
|---|---:|---|---|
| A. Bibliography and audit integrity | Done | `../AUDIT.md`, `../REMEDIATION_PLAN.md` | Supports reference hygiene and withdrawal/citation cleanup. |
| B0/B2. Family-disjoint controls | Partial | `B/b_matched_family_disjoint_report.md` | Shows tabular/MLP controls transfer under matched trader-level semantics; keep v4 claim conservative until matched v4 rerun. |
| B1. Existing v4 checkpoint post-mortem | Done | `B/b1_v4_no_family_score_diagnostics.md` | Documents flag-most/flag-all signature in existing v4 no-family checkpoints. |
| C. Statistical rigor | Done | `C/C_STATS_REPORT.md` | Supplies class prior, AUC CI wording, bootstrap CIs, Wilcoxon paired tests, and pooled-vs-mean guidance. |
| D. Manuscript numerical corrections | Partial | local remediation artifact, not included here | Corrects audited numbers while preserving visible FIXME markers for unresolved manuscript risks. |
| E3. Benign-only FPR | Done final | `E3/e3_fpr_report.md` | Final benign-only FPR denominator from pre-registered 50-run benign Phase-G cohort. |
| E4. Figures | Done, selection pending | `E4/E4_FIGURES_REPORT.md` | Provides LaTeX-ready diagnostic figures; decide main vs appendix placement. |
| E5. Failure analysis | Draft ready | `E5/clique_failure_section.tex` | Replaces unsupported case-study claims with observed low-intensity clique failure analysis. |

## Final E3 Result

The E3 final cohort was pre-registered before synthesis:

- `E3/PREREGISTRATION.json`
- `E3/SYNTHESIS_STATUS.json`
- `E3/e3_benign_cohort_manifest.json`
- `E3/e3_fpr_report.md`
- `E3/e3_fpr_report.json`

Verification:

- 50 expected runs.
- 50 completed runs.
- 0 failed runs.
- 75,000 benign traders scored per model variant.
- `E3/verify_E3.ps1` passed in the remediation workspace.

Headline false-positive rates:

| Variant | Threshold policy | FPR | 95% CI |
|---|---|---:|---:|
| v1 | locked CV threshold 0.30 | 0.938413 | [0.93667, 0.940111] |
| v1 | OOD P95 precision threshold 0.41 | 0.0 | [0.0, 0.000051] |
| v1 | OOD P99 precision threshold 0.42 | 0.0 | [0.0, 0.000051] |
| v1 | fixed 0.50 | 0.0 | [0.0, 0.000051] |
| v4 | locked CV threshold 0.60 | 0.002427 | [0.002099, 0.002805] |
| v4 | fixed 0.50 | 0.09188 | [0.089834, 0.093968] |

The v4 OOD P95/P99 threshold entries are unavailable under the corrected
trader-label calibration grid. Treat this as a threshold-policy finding,
not as a missing run.

## Manuscript Claim Boundaries

Safe claims:

- The original audit identified threshold sensitivity, class-prior/FPR
  confusion risk, and unmatched family-disjoint comparison risk.
- Remediation added matched tabular controls, deterministic statistical
  reports, corrected figures, a supported failure-analysis section, and
  a final pre-registered benign-only FPR cohort.
- The final benign cohort provides direct benign false-positive-rate
  evidence, not an inference from manipulation prevalence.
- v1 can be made benign-safe under calibrated/fixed higher thresholds in
  the final E3 cohort, but its locked 0.30 threshold is not benign-safe.
- v4 has low benign FPR at its locked 0.60 threshold, but threshold
  calibration should be reported conservatively because OOD P95/P99
  trader-level policies were unavailable.

Claims to avoid until more evidence exists:

- Do not claim universal deployment readiness across thresholds.
- Do not claim class prevalence bounds false-positive rate.
- Do not claim v4's old family-disjoint behavior proves structural
  message-passing failure without a matched v4 rerun.
- Do not keep the old successful ring case study if it conflicts with
  pooled statistics or cohort attribution.

## Next Gate

Recommended next action: integrate this package into the manuscript
workflow by writing the threshold-policy paragraph/table and then closing
the matched v4 family-disjoint gate or explicitly demoting it as a
limitation for initial submission.
