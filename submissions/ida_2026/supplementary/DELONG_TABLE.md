# C1 - Hanley-McNeil approximate 95% CIs on reported AUCs

Method: Hanley-McNeil summary-statistic approximation, because
the current eval artefacts persist pooled AUC and class counts
but not per-sample scores. These intervals treat observations as
independent and should be read as approximate; graph/run-level
bootstrap intervals are preferable for final manuscript claims
where per-run scores are available or can be regenerated.

For the paired v1-vs-v4 headline, see `WILCOXON_PAIRED.md`; that
analysis uses per-run recall, which is persisted on disk.

Rows: **13**

| Scope | AUC | 95% CI | Width | N_pos | N_neg | Source |
|---|---:|---|---:|---:|---:|---|
| v1 / cv_auc (edge, pooled) | 0.6385 | [0.6349, 0.6421] | 0.0072 | 27304 | 783888 | `_phase_g_eval_results_v1.json` |
| v1_abides_expanded_v1 / cv_auc (edge, pooled) | 0.5180 | [0.5046, 0.5314] | 0.0268 | 2011 | 18817 | `_phase_g_eval_results_v1_abides_expanded_v1.json` |
| v1_abides_pilot_v1 / cv_auc (edge, pooled) | 0.5039 | [0.4750, 0.5329] | 0.0579 | 421 | 4308 | `_phase_g_eval_results_v1_abides_pilot_v1.json` |
| v2 / cv_auc (edge, pooled) | 0.3594 | [0.3564, 0.3624] | 0.0060 | 27304 | 783888 | `_phase_g_eval_results_v2.json` |
| v3 / cv_auc (edge, pooled) | 0.4837 | [0.4803, 0.4872] | 0.0069 | 27304 | 783888 | `_phase_g_eval_results_v3.json` |
| v4 / cv_auc (edge, pooled) | 0.9843 | [0.9833, 0.9853] | 0.0021 | 27304 | 783888 | `_phase_g_eval_results_v4.json` |
| v4_abides_expanded_v1 / cv_auc (edge, pooled) | 0.8417 | [0.8307, 0.8526] | 0.0219 | 2011 | 18817 | `_phase_g_eval_results_v4_abides_expanded_v1.json` |
| v4_abides_pilot_v1 / cv_auc (edge, pooled) | 0.7954 | [0.7693, 0.8215] | 0.0523 | 421 | 4308 | `_phase_g_eval_results_v4_abides_pilot_v1.json` |
| v4_no_clique / cv_auc (edge, pooled) | 0.5328 | [0.5293, 0.5364] | 0.0071 | 27304 | 783888 | `_phase_g_eval_results_v4_no_clique.json` |
| v4_no_mixed / cv_auc (edge, pooled) | 0.3737 | [0.3706, 0.3768] | 0.0061 | 27304 | 783888 | `_phase_g_eval_results_v4_no_mixed.json` |
| v4_no_ring / cv_auc (edge, pooled) | 0.4801 | [0.4767, 0.4835] | 0.0069 | 27304 | 783888 | `_phase_g_eval_results_v4_no_ring.json` |
| tier2 / baseline_auc (trader, pooled) | 0.7933 | [0.7764, 0.8102] | 0.0339 | 1013 | 9024 | `_phase_g_tier2_metrics.json` |
| tier2 / tier2_auc (trader, pooled) | 0.9677 | [0.9601, 0.9754] | 0.0153 | 1013 | 9024 | `_phase_g_tier2_metrics.json` |
