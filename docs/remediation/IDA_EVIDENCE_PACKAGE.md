# IDA Evidence Package

Generated: 2026-08-20

Purpose: provide the current submission-facing map from audit risks to
verified remediation artifacts for Intelligent Data Analysis (IDA),
published by SAGE / IOS Press.

The original audit was performed while a Springer/MLJ target was being
considered. The scientific remediation remains valid, but the active
venue is now IDA. This file is the recommended public starting point
for reviewer-readiness review, manuscript integration, and release
readiness.

## Current Status

The project is materially stronger than the audited main-branch
version. The largest completed upgrade is Workstream E3: a final
pre-registered 50-run benign Phase-G cohort was generated, synthesized,
scored, and verified. This replaces the earlier sentinel/pilot
false-positive-rate evidence with a real benign-only denominator.

The IDA submission package is assembled under:

- `../../submissions/ida_2026/`

Current package status is not yet `SUBMISSION READY`. Remaining gates
are tracked in:

- `../../submissions/ida_2026/reports/IDA_REQUIREMENTS_CHECKLIST.md`
- `../../submissions/ida_2026/reports/SCIENTIFIC_AUDIT_IDA.md`

## Evidence Inventory

| Workstream | Status | Primary artifact | Submission use |
|---|---:|---|---|
| A. Bibliography and audit integrity | Done | `../AUDIT.md`, `../REMEDIATION_PLAN.md` | Historical audit context and reference-hygiene record. |
| B0/B2. Family-disjoint controls | Partial | `B/b_matched_family_disjoint_report.md` | Shows tabular/MLP controls transfer under matched trader-level semantics; keep v4 claim conservative until matched v4 rerun. |
| B1. Existing v4 checkpoint post-mortem | Done | `B/b1_v4_no_family_score_diagnostics.md` | Documents flag-most/flag-all signature in existing v4 no-family checkpoints. |
| C. Statistical rigor | Done | `C/C_STATS_REPORT.md`, `C/DELONG_TABLE.md`, `C/WILCOXON_PAIRED.md` | Supplies class prior, approximate AUC intervals, paired recall analysis, and pooled-vs-mean guidance. |
| E3. Benign-only FPR | Done final | `E3/e3_fpr_report.md` | Final benign-only FPR denominator from pre-registered 50-run benign Phase-G cohort. |
| E4. Figures | Done, selection pending | `E4/E4_FIGURES_REPORT.md` | Provides figure-generation status; final IDA manuscript currently uses tables/schematic boxes rather than external image figures. |
| E5. Failure analysis | Draft integrated | `E5/clique_failure_section.tex` and IDA manuscript | Replaces unsupported case-study claims with observed low-intensity clique failure analysis. |
| IDA package | Draft assembled | `../../submissions/ida_2026/` | Anonymous manuscript, title page, cover letter draft, declarations draft, supplementary evidence, and audits. |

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

The v4 OOD P95/P99 threshold entries are unavailable under the
corrected trader-label calibration grid. Treat this as a
threshold-policy finding, not as a missing run.

## Manuscript Claim Boundaries

Safe claims:

- The original audit identified threshold sensitivity, class-prior/FPR
  confusion risk, and unmatched family-disjoint comparison risk.
- Remediation added matched tabular controls, deterministic statistical
  reports, corrected figures, a supported failure-analysis section, and
  a final pre-registered benign-only FPR cohort.
- The final benign cohort provides direct benign false-positive-rate
  evidence, not an inference from manipulation prevalence.
- v1 can be made benign-safe under calibrated/fixed higher thresholds
  in the final E3 cohort, but its locked 0.30 threshold is not
  benign-safe.
- v4 has low benign FPR at its locked 0.60 threshold, but threshold
  calibration should be reported conservatively because OOD P95/P99
  trader-level policies were unavailable.

Claims to avoid until more evidence exists:

- Do not claim universal deployment readiness across thresholds.
- Do not claim class prevalence bounds false-positive rate.
- Do not claim v4's old family-disjoint behavior proves structural
  message-passing failure without a matched v4 rerun.
- Do not claim end-to-end dominance within-distribution unless a true
  in-distribution experiment is added.

## Remaining Gates Before IDA Submission

The package should not be marked `SUBMISSION READY` until:

- funding declaration is confirmed;
- competing-interest declaration is confirmed;
- AI/LLM-use disclosure is approved by the authors;
- Dr. Milan Joshi's ORCID is supplied or intentionally omitted;
- author contribution wording is confirmed;
- blinded-review repository handling is decided;
- bibliography entries are verified against authoritative DOI/source
  records.

