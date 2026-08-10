# Next Docker experiments - post-E3 execution plan

This file is the post-cleanup handoff for the experiments that still
block Springer/MLJ readiness. It assumes Workstreams A, C, D, E3, E4,
and E5 cleanup have landed, and it keeps the next runs focused on the
remaining scientific gates.

## Priority order

1. **B-matched family-disjoint rerun**
2. **E1 external baselines: GAT and GIN**
3. **Manuscript integration and threshold-policy cleanup**

Do not spend GPU days on external baselines before resolving the
family-disjoint comparison semantics. Table 7 is currently the largest
scientific blocker because v4 and tier-2 were not trained/evaluated
under matched leave-one-family-out semantics.

## Completed since the pilot plan

**E3 benign-only FPR is now final, not pilot.** The pre-registered
50-run benign Phase-G cohort was generated, synthesized, scored, and
verified.

Primary artifacts:

- `outputs/e3_benign_final/PREREGISTRATION.json`
- `outputs/e3_benign_final/SYNTHESIS_STATUS.json`
- `outputs/remediation/E3/e3_benign_cohort_manifest.json`
- `outputs/remediation/E3/e3_fpr_report.md`
- `outputs/remediation/E3/e3_fpr_report.json`
- `outputs/remediation/THRESHOLD_POLICY_NOTE.md`

Verified status:

- 50 expected runs.
- 50 completed runs.
- 0 failed runs.
- 75,000 benign traders scored per variant.
- `outputs/remediation/E3/verify_E3.ps1` passes.

## B1/B3 - matched family-disjoint gate

**Goal.** Produce a fair comparison in which v4, tier-2, and the MLP
control share:

- the same source cohort,
- the same held-out family,
- the same train/validation/test split definition,
- the same test population for each held-out family, and
- metrics labelled by level: edge-level vs trader-level.

**Minimum outputs.**

- `outputs/remediation/B/b3_matched_family_disjoint_metrics.json`
- `outputs/remediation/B/b3_matched_family_disjoint_report.md`
- One row per model x held-out family.
- Columns: train cohort, test cohort, metric level, AUC, recall,
  precision/purity, FPR if available, n_pos, n_neg, seed.

**Decision gate.**

- If v4 still degenerates to precision near edge prevalence with high
  recall, report it as operating-point degeneracy, not proven structural
  message-passing failure.
- If MLP transfers while v4 degenerates, the architecture-specific
  failure claim becomes plausible.
- If both transfer, demote the old family-disjoint claim to a limitation
  about an earlier unmatched/training-bug experiment.

## B4 - MLP-on-features control

**Goal.** Separate feature information from graph message passing.

**Inputs.** The same six engineered features used by v4/tier-2.

**Minimum outputs.**

- `outputs/remediation/B/b4_mlp_control_metrics.json`
- `outputs/remediation/B/b4_mlp_control_report.md`

**Required comparison.** MLP vs v4 on the same held-out-family test
population. Do not compare trader-level MLP AUC against edge-level v4
AUC without an explicit level conversion.

## E3 - benign-only FPR

**Status.** Complete. The original goal was to replace every
`locked_benign_alarm = -1.0` sentinel with a real false-positive-rate
measurement. That gate is now closed by the final pre-registered cohort.

**Final outputs.**

- `outputs/remediation/E3/e3_benign_cohort_manifest.json`
- `outputs/remediation/E3/e3_fpr_report.json`
- `outputs/remediation/E3/e3_fpr_report.md`

**Reported columns.**

- model variant,
- threshold policy,
- benign runs,
- benign traders/edges scored,
- false positives,
- FPR,
- alert rate,
- Wilson 95% confidence interval.

**Manuscript rule.** Do not state or imply that class prevalence bounds
FPR. Prevalence is a precision baseline; FPR must be measured on benign
examples. Use `outputs/remediation/THRESHOLD_POLICY_NOTE.md` for the
recommended threshold wording.

## E1 - external baselines

**Goal.** Meet the MLJ baseline bar with at least one published method
family beyond internal variants. Pilot target: GAT and GIN, plus a
non-graph tabular baseline if cheap.

**Minimum outputs.**

- `outputs/remediation/E1/e1_gat_metrics.json`
- `outputs/remediation/E1/e1_gin_metrics.json`
- `outputs/remediation/E1/e1_baselines_report.md`

**Required comparison.**

- Within-generator OOD and cross-generator ABIDES.
- Matched seeds or a clear seed table.
- Same metric level and threshold policy as v4.
- Run-level uncertainty, not only pooled edge-level CIs.

## Docker conventions

Use one compose file per workstream:

- `outputs/remediation/B/docker-compose.yml`
- `outputs/remediation/E1/docker-compose.yml`
- `outputs/remediation/E3/docker-compose.yml`

Each service should:

- mount the repo at `/work`,
- write only under its own `outputs/remediation/<workstream>/` folder,
- emit a compact Markdown report and a machine-readable JSON,
- fail nonzero if required output files are missing,
- record Docker image tag, git commit, CUDA availability, and seed list.

## Stop condition before manuscript rewrite

Proceed to Workstream F only when these exist:

- matched family-disjoint report,
- MLP control report,
- final benign-only FPR report,
- at least GAT or GIN external-baseline report,
- updated figure/report set with no invalid recall chance baselines,
- bibliography verification pass with zero corrupted records.
