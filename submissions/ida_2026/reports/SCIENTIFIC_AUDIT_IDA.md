# Scientific Audit - IDA Submission Package

Date: 2026-08-12

## Status Key

- PASS: claim is supported by available artifact(s).
- WARNING: claim is bounded correctly, but further experiment or verification would strengthen it.
- BLOCKER: do not submit with this unresolved.

## Findings

| Claim / issue | Status | Evidence / action |
|---|---|---|
| Within-generator edge AUC improves from v1 0.638 to v4 0.984 | PASS | `supplementary/DELONG_TABLE.md` reports v1 0.6385 and v4 0.9843 |
| Tier-2 bolt-on pooled trader AUC is 0.968 | PASS | `supplementary/DELONG_TABLE.md` reports tier2 0.9677 |
| Cross-generator ABIDES v4 AUC is 0.842 while v1 is near chance | PASS | `supplementary/DELONG_TABLE.md` reports v4 ABIDES expanded 0.8417 and v1 0.5180 |
| Paired OOD recall improvement v4 - v1 is +0.347, 95% CI [0.282, 0.412], v4 better in 45/50 runs | PASS | `supplementary/WILCOXON_PAIRED.md` reports +0.3468, t CI [+0.2801,+0.4134], bootstrap CI [+0.2802,+0.4085], 45/50 wins; manuscript rounds to audit-approved wording |
| Benign-only FPR measured on final pre-registered 50-run benign cohort | PASS | `supplementary/e3_fpr_report.md` reports 75,000 benign traders per variant |
| v1 locked 0.30 threshold is deployment-unsafe on benign cohort | PASS | FPR 0.938413 in `supplementary/e3_fpr_report.md` |
| v1 calibrated/fixed higher thresholds have zero benign false positives in this cohort | PASS | OOD P95/P99/fixed 0.50 rows in `supplementary/e3_fpr_report.md` |
| v4 locked 0.60 threshold has low benign FPR; v4 fixed 0.50 is too noisy | PASS | FPR 0.002427 at 0.60 and 0.091880 at 0.50 in `supplementary/e3_fpr_report.md` |
| Old v4 leave-one-family-out result is not treated as definitive proof of message-passing failure | PASS | Manuscript marks rows as diagnostic and calls for matched v4 rerun |
| Clique-family heterogeneity/failure mode is preserved | PASS | Manuscript includes five clique runs where v4 underperforms v1 and discusses concealment/family context |
| Unsupported within-distribution "v4 wins" language removed | PASS | Manuscript uses "within-generator out-of-distribution" and "within-generator ranking" language |
| Corrected retained cohort size propagated | PASS | Manuscript now reports approximately 201 retained traders/run for primary evaluation cohorts, while benign E3 denominator remains 75,000 scored benign traders |
| Precision/purity placed in prevalence context | PASS | Benign-FPR section separates prevalence-driven purity from benign false-positive rate |
| External GAT/GIN baselines | WARNING | Manuscript states these are not yet run and avoids architecture-superiority claims |
| Matched v4 family-disjoint rerun | WARNING | Manuscript explicitly treats old v4 checkpoints as diagnostic and requires rerun for stronger claim |
| Reference-by-reference DOI/source verification | BLOCKER | Bibliography is narrowed but still needs final verification against authoritative bibliographic sources before upload |
| Final author/declaration consistency with scientific contribution | WARNING | Author list is now supplied; contribution allocation and AI-use disclosure still require author confirmation |

## Overall Scientific Finding

The main numerical remediation is preserved and the manuscript no longer overclaims the flagged weak points. The remaining scientific blocker is final bibliographic verification. Declaration items still require author confirmation before upload.
