# Workstream B - matched family-disjoint control pilot

Status: CPU pilot completed from cached Phase-G OOD trader-level artifacts.
This report does not complete the v4 retraining gate; it completes the
cheap matched tabular control that separates feature signal from message
passing.

## Protocol

- Cohort: `outputs/phase_g_test_ood`.
- Split: leave one manipulation family out; train on the other two families.
- Metric level: trader-level for GBM, MLP, and logistic controls.
- Features: v1 trader score plus the six engineered features.
- Seeds: 42, 43, 44, 45, 46.

## Matched Control Summary

| Model | Held-out family | n pos | AUC mean | AUC sd | Rec@P95 mean | Rec@P99 mean | Best F1 mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic_control | clique | 372 | 0.9000 | 0.0000 | 0.2070 | 0.1855 | 0.6320 |
| logistic_control | ring | 220 | 0.9724 | 0.0000 | 0.6864 | 0.6182 | 0.8194 |
| logistic_control | mixed | 421 | 0.7656 | 0.0000 | 0.1425 | 0.0000 | 0.4641 |
| mlp_control | clique | 372 | 0.9468 | 0.0085 | 0.5285 | 0.3651 | 0.7566 |
| mlp_control | ring | 220 | 0.9862 | 0.0020 | 0.8200 | 0.7536 | 0.8881 |
| mlp_control | mixed | 421 | 0.7883 | 0.0545 | 0.2314 | 0.0257 | 0.5286 |
| tier2_gbm | clique | 372 | 0.9731 | 0.0011 | 0.6795 | 0.4908 | 0.8335 |
| tier2_gbm | ring | 220 | 0.9944 | 0.0004 | 0.7918 | 0.7055 | 0.8995 |
| tier2_gbm | mixed | 421 | 0.9067 | 0.0022 | 0.4081 | 0.2751 | 0.6763 |

## Existing v4 Diagnostics

These rows are intentionally not mixed into the matched-control table.
They are the original audit artifacts: v4 was trained on a different
cohort and its AUC is edge-level over the full OOD set.

| Existing artifact | Held-out family | Full-OOD edge AUC | Full-OOD edge precision | Full-OOD edge recall | Held-out trader recall | Held-out trader purity |
|---|---:|---:|---:|---:|---:|---:|
| v4_no_clique | clique | 0.5328 | 0.0359 | 0.8679 | 0.8902 | 0.2242 |
| v4_no_ring | ring | 0.4801 | 0.0348 | 0.8746 | 0.8641 | 0.2188 |
| v4_no_mixed | mixed | 0.3737 | 0.0336 | 0.9735 | 0.9779 | 0.1907 |

## Decision Notes

- If the MLP control transfers while retrained v4 still degenerates under
  a truly matched protocol, the architecture-specific failure claim becomes
  more plausible.
- If both MLP and tier-2 transfer strongly, the old family-disjoint result
  should stay demoted until v4 is rerun under matched semantics.
- The next GPU step is a matched v4 retrain/eval, not another manuscript
  rewrite.

## Reproducibility

- Git commit: `53cc301`.
- Python: `3.11.15`.
- Platform: `Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.41`.
- Wall time seconds: `22.12`.
