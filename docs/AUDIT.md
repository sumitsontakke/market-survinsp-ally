# Pre-submission audit — Paper 1 (feature-augmented GNN / OOD)

**Date:** 6 August 2026
**Manuscript audited:** `outputs/springer_mlj/mlj_manuscript.tex` (reframed for Springer *Machine Learning*), and its source `outputs/arxiv_uploads/paper_v1/model_journey_paper.tex`
**Target venue at time of audit:** Springer, *Machine Learning* (MLJ)
**Outcome:** **Submission halted.** Do not submit to any venue until the BLOCKING items below are resolved.

---

## 1. Why this document exists

The manuscript was prepared for submission to MLJ and had reached the upload stage. A pre-submission audit was run against MLJ's published methodological guidelines *and*, critically, against the released result artifacts in `outputs/` (`_phase_g_*.json`, `_auc_sweep_results.json`).

That cross-check — manuscript claims versus the JSON files the paper's own Data Availability statement points reviewers to — is what stopped the submission. Several headline numbers do not reproduce from the artifacts, and the paper's central claim has an alternative explanation that the released data actively supports.

This is a record of what was found, so that the decision is documented and the remediation is traceable.

---

## 2. Method

- Full read of the manuscript source.
- Every quantitative claim in the abstract, results, discussion and conclusion extracted and cross-checked against `outputs/_phase_g_*.json`.
- Independent re-verification of all BLOCKING findings by direct inspection of the JSON artifacts (not taken on trust from the first pass).
- Compliance check against MLJ's stated guidelines for experimental papers: general-reader significance, SOTA + naive baseline comparison, mandatory uncertainty measures, replication sufficiency, clear conclusions, detailed limitations.
- Reference list spot-checked for existence and attribution.

---

## 3. BLOCKING findings

### B1 — The family-disjoint "collapse" is a degenerate flag-everything model, not a transfer failure

This is the paper's central claim (title, abstract, Discussion).

From the artifacts, against an **edge prevalence of 0.0337**:

| Fold | `cv_auc` | `cv_precision` | `cv_recall` | Held-out family recall |
|---|---|---|---|---|
| `v4_no_ring` | 0.480 | **0.0348** | 0.875 | ring 0.864 |
| `v4_no_clique` | 0.533 | **0.0359** | 0.868 | clique 0.890 |
| `v4_no_mixed` | 0.374 | **0.0336** | 0.974 | mixed 0.978 |

Precision equals the base rate to three decimals while recall is 87–97%. These models flag essentially every edge; their scores are near-constant, which is *why* AUC lands near 0.5.

This is the same signature as **v3**, which the paper itself attributes to a bad patience setting (`_phase_g_eval_results_v3.json`: `cv_precision` 0.0336, `cv_recall` 0.9992).

**Consequences:**

1. The mechanism claimed in the abstract and Discussion — message passing encoding family-specific structural neighbourhoods with no analogue in the held-out family — has no supporting evidence. No probe, no message-passing ablation, and no MLP-on-same-node-features control, which is the one experiment that would separate "structural prior failed to transfer" from "the model did not train."
2. Table 7 reports only the AUC column. The recall and purity columns exist in the same JSON files and show v4 recalling **86–98% of the held-out family** while flagging everything. A reader of Table 7 concludes the model collapsed; the released data shows something different. The artifacts are public, so a reviewer can find this.

The sentence asserting that "the contrast with the stacked classifier on the same task is unambiguous" is not defensible as written.

### B2 — The family-disjoint comparison is confounded

The two models being compared are trained on different distributions:

- **Tier-2** — leave-one-family-out CV *within* the 50-run OOD cohort (`_phase_g_family_disjoint_tier2.json`, `n_train_traders` 5802–7837 of 10037).
- **v4** — retrained on the 250-run training cohort with a `HOLDOUT_FAMILY` filter.

Tier-2 therefore faces family shift only; v4 faces family shift **plus** the parameter shift the paper spends §3.2 establishing. The "ordering inverts" result is fully explained by training-set identity without any appeal to architecture.

Related: §5.7 contains contradictory statements about the evaluation set (held-out family runs vs. the full fifty-run cohort), and Table 7 places a trader-level tier-2 AUC beside an edge-level v4 `cv_auc` in the same column pair. These are different quantities.

### B3 — §5.1 hyperparameter numbers do not reproduce

Manuscript: "Trader-level AUCs were 0.612, 0.486, and 0.083 respectively."

Artifacts: **v1 = 0.6385, v2 = 0.3594, v3 = 0.4837.** None of the three match. The value 0.083 corresponds to nothing in any file. The metric is also mislabelled — `cv_auc` is the same field reported as *Edge AUC* for v1/v4 in Table 4.

The narrative built on these numbers is also wrong. v3 changes patience only and scores 0.484; v2 changes focal loss **and** patience and scores 0.359 — worse. And v3 did not "collapse" in the sense described; it degenerated to flag-all.

### B4 — Standalone feature AUCs are direction-corrected on the evaluation cohort, undisclosed

`_phase_g_features_auc.json` stores both `auc` and `auc_raw` plus an explicit `direction` field. **Four of six features are sign-flipped:**

| Feature | Reported (Table 2) | Raw | Direction |
|---|---|---|---|
| counterparty HHI (φ3) | 0.800 | **0.1997** | − |
| top-partner share (φ5) | 0.775 | **0.2245** | − |
| co-active count (φ6) | 0.744 | **0.2562** | − |
| burst concentration (φ1) | 0.704 | **0.2959** | − |
| side entropy (φ2) | 0.550 | 0.4496 | − |
| order qty CoV (φ4) | 0.666 | 0.6657 | + |

Each feature's orientation was chosen using test labels — test-set selection of a binary parameter, six times, undisclosed.

This also undermines the "taxonomy-grounded" framing. The feature docstrings state the intended directions ("counterparty_hhi_burst: 1.0 = single partner (ring signature)"; "burst_concentration: Clique manipulators concentrate bursts (high)") and the measured direction is the **opposite** in both cases. The features do not behave as the taxonomy predicts.

### B5 — The §5.10 case study contradicts the pooled statistics on all three of its claims

| Manuscript claim | Artifact |
|---|---|
| φ1 > 0.85, "benign median 0.16" | `median_pos` **0.106**, `median_neg` **0.133**, direction − (manipulators *lower*) |
| φ3 < 0.2, "benign median near 0.5" | `median_neg` = **0.167** (off by ~3×) |
| "high co-active count φ6" | direction −, `mean_pos` **300.4** < `mean_neg` **336.8** (manipulators *lower*) |

The run is also described as ~200 traders with six manipulators, which matches the ABIDES spec rather than the within-generator cohort it is attributed to.

Separately: φ6 values of 300–337 in runs averaging ~201 traders are arithmetically impossible under the paper's stated definition. Either φ6 leaks across runs or the definition in the paper is wrong. This must be resolved before the feature can be claimed reproducible.

### B6 — No external baseline and no naive baseline (MLJ requirement #2 fails)

Every comparison is internal: v1, v2, v3, v4, tier-2, plus one untabulated logistic-regression figure. **No published method is ever run.**

Cited but never empirically compared: FdGars, PC-GNN, CARE-GNN, GAT, GCN, GIN, XGBoost, Cao et al. PSO-SVM. GAT and GIN are trivially inductive and would run on this pipeline unmodified.

**The class prior is never stated.** It is **10.09%** at trader level (1013/10037) and **3.37%** at edge level. This matters: v1's within-generator purities of 0.113/0.136/0.094 are *at or below chance*. Every purity number needs a prevalence reference beside it.

### B7 — Uncertainty is absent from the two regimes that carry the argument (MLJ requirement #3 fails)

| Regime | Dispersion reported |
|---|---|
| Within-generator OOD (n=50) | **None.** Tables 2, 4, 5 and all of §5.3 are bare point estimates, single seed (42). |
| Cross-generator ABIDES (n=15) | **Partial.** Per-family recall mean±sd over n=5 only. Edge AUCs and purity rows bare. |
| Leave-one-family-out | **None** — and it is the headline. One fold per family per model, one seed. |

This is cheap to fix; the per-run data is already on disk. Computed from `locked_per_run` (n=50 paired):

- v1 mean per-run recall **0.406 ± 0.102**; v4 **0.753 ± 0.282**
- Paired difference **+0.347**, 95% CI **[0.282, 0.412]**, v4 better in **45/50 runs**

Note that the pooled 0.83 quoted in the paper and the mean-of-runs 0.753 differ by 8 points; the paper does not say which it reports.

### B8 — Systematic failure cases exist on disk and are omitted (MLJ requirement #6 fails)

The 5 runs where v4 is *worse* than the baseline it replaces are **all clique runs**:

| Run | v1 recall | v4 recall |
|---|---|---|
| `OOD_RUN011_clique` | 0.337 | **0.031** |
| `OOD_RUN030_clique` | 0.388 | **0.093** |
| `OOD_RUN012_clique` | 0.261 | **0.100** |
| `OOD_RUN018_clique` | 0.297 | **0.124** |
| `OOD_RUN032_clique` | 0.242 | **0.170** |

That is 5 of 18 clique runs (28%) where the augmented model catches 3–17% of manipulators. v4 clique per-run recall is **0.708 ± 0.397**. The paper presents a hand-picked success instead.

### B9 — The abstract's framing claim has no supporting experiment

The abstract is built on the assumption holding "in distribution" and reversing under shift. **There is no in-distribution evaluation anywhere in the paper.** Every number is OOD, ABIDES, or family-disjoint. Either run it or drop the framing.

### B10 — Fabricated and corrupted references (research-integrity risk)

- `khanna2021review` — cites *"Journal of Financial Surveillance", vol. 8, no. 3, pp. 145–168, 2021*. No evidence this journal exists. It is the paper's first citation and anchors the Related Work opening.
- `sun2022fraudgnn` — **the key and the entry are different papers.** The entry content is Xu et al., "How powerful are graph neural networks?" (GIN, ICLR 2019).
- `cong2020amlsim` — lists "M. Mahdavi" twice; AMLSim is Suzumura & Kanezashi (IBM). Attribution wrong.
- `nguyen2023iclr` — cites an "ICLR Workshop on ML for Finance"; no such workshop.
- `leskovec2014snap` — key says 2014, entry says 2016.

Springer runs reference checks. Fabricated citations are handled as a research-integrity matter, not a revision request. **Fix regardless of venue.**

### B11 — Eight of twenty references are never cited

`chen2016xgboost`, `wang2019fdgars`, `liu2021pickfeat`, `leskovec2014snap`, `xu2019gin`, `cong2020amlsim`, `dou2020carefraud`, `nguyen2023iclr`. Because `thebibliography` is hand-rolled, LaTeX issues no warning. Four of the eight are the fraud-GNN methods B6 says should have been compared against.

---

## 4. SHOULD-FIX findings

- **S1 — The reframing is one layer deep.** Only title, abstract, keywords, intro lead and declarations changed; §2–§11 are unchanged from the arXiv version. Related Work contains **no GNN-OOD literature** (Errica et al., Shchur et al., GOOD/OOD-GNN/EERM, size-generalisation, the "MLPs match GNNs" line) — that literature *is* the prior work for this paper's claim. The contributions list and conclusion still argue the domain paper.
- **S2 — The "stacked" framing is hollow.** Table 5: dropping `x_0` (the v1 score) costs **ΔAUC +0.000**. The GNN contributes nothing to tier-2. It is a six-feature GBM; call it that.
- **S3 — Discussion overstates Table 7.** "Well above the leave-one-run-out reference": actual mean 0.958 vs 0.968 reference — *below* it. The tier-2 artifact also records recall@p99 dropping from 0.619 to 0.473 (clique) / 0.709 (ring) / **0.257 (mixed)**; only AUC is reported.
- **S4 — Three overlapping caveat sections.** §6 Limitations, §8 Threats to Validity, §9 Related Threads Not Pursued. The v4 early-stopping caveat is stated four separate times; "both cohorts are synthetic" twice. Meanwhile the real limitations (single seed, no CIs, no external baseline, in-sample thresholds, chance-level baseline purity, the clique failures) go unmentioned.
- **S5 — An unreported capacity sweep contradicts §5.1's "ceiling" conclusion.** `_auc_sweep_results.json`: `V0_baseline` 0.539 → `V1_wider` **0.709**. Different cohort, so not directly comparable — but the paper declares a capacity ceiling on two focal-loss knobs while this sits in the results directory. Also `V2_aggr_max` (0.530) scored worse than mean aggregation (0.539), yet the final architecture uses max.
- **S6 — False-positive rate was never computed.** `locked_benign_alarm = -1.0` (sentinel) in **every** eval artifact. For a surveillance paper this is the most operationally important missing number.
- **S7 — Runtime figures contradict each other.** Data Availability says ~30 CPU-minutes for the classifier; §5 Runtime says "under 45 seconds" — a 40× discrepancy. GPU figure 2 h vs 170 min.
- **S8 — Cohort size is wrong.** Table 1 and §3.2/§3.4 state ~500 traders/run; the artifact gives 10,037 traders over 50 runs = **~201/run**. §5 elsewhere says "≈10,000 trader-rows," which is incompatible with 50×500.
- **S9 — No figures at all.** `graphicx` is loaded, zero figures used. For a claim that "ranking is preserved but the score distribution is not," a score-distribution plot is close to mandatory and is nearly free from the cached artifacts.

---

## 5. MINOR findings

Recorded for completeness; none individually blocking.

- φ1 called "fifth-ranked" by standalone AUC; Table 2 ranks it fourth.
- "roughly six-fold in recall at near-identical purity" — 62/11.7 = 5.3×; the 11.7% figure appears in no table; the two operating points are not at comparable purity.
- "three of the fifteen ABIDES runs are responsible for most of the spread" — only one outlier is then described.
- "the edge feature vector contains the eight quantities listed above" — seven are listed.
- "two-layer" network with three hidden dimensions (256, 128, 64).
- "the remaining 75% of the epoch budget is unused" — budget is 80 or 25 epochs; 75% matches neither (90% / 68%).
- "~1,200 trader nodes total" across 3 validation graphs implies 400/graph vs the stated ~500 and actual ~201.
- "AUC between 0.91 and 0.99" — actual 0.906–0.994.
- "collapses to chance in all folds" — one fold is 0.374, which §5.7 correctly calls "chance or anti-chance."
- Abstract phrasing implies both models sit at 74% purity; the 43% figure is at 11%.
- Section roadmap omits §8 and §9.
- §4.1 duplicates Eq. (1) from §4.5 verbatim.
- φ2 undefined at p ∈ {0,1}; one-sided manipulators are the expected case. No handling stated.
- φ6: main text says "top-activity-quantile," Algorithm 2 says "top-quartile." Threshold never specified.
- Table 6 mixes mean-of-runs and pooled figures without labelling which is which.
- Author metadata: corresponding email is an Apple private-relay alias against a university affiliation; co-author uses gmail; no ORCIDs; no corresponding-author designation; "Dr." should be dropped from the author list.

---

## 6. What the data *does* support

Stated plainly, because it is substantial and currently unreported:

1. **The within-generator feature-augmentation result is statistically solid.** +0.347 mean paired recall, 95% CI [0.282, 0.412], v4 better in 45/50 runs. The paper never makes this argument.
2. **The cross-generator finding is real and useful** — ranking transfers, the operating point does not. This implies per-cohort threshold recalibration rather than retraining.
3. **The tier-2 ablation shows standalone AUC is a poor proxy for ensemble importance** — a genuine methodological observation.
4. **v4's gains are family-heterogeneous with a systematic 28%-of-clique-runs failure mode.** This is the most interesting unreported result in the project, and it supports a "when does feature augmentation silently fail" thesis far better than the family-disjoint experiment does.

There is a real, defensible, general-ML paper here. It is not the paper the current title claims.

---

## 7. Decision

The family-disjoint experiment **cannot carry a title claim** as run. It is demoted to a preliminary observation pending a rerun with a matched training distribution, multiple seeds, and an MLP control.

Submission to Springer *Machine Learning* is paused. See [`REMEDIATION_PLAN.md`](REMEDIATION_PLAN.md).

---

## 8. Reproducing this audit

All findings are checkable from the repository:

```bash
cd outputs
python3 -c "
import json
d = json.load(open('_phase_g_eval_results_v4_no_ring.json'))['metrics']
print(d['cv_precision'], d['cv_recall'], d['cv_auc'])   # 0.0348 0.8746 0.4801
"
python3 -c "
import json
f = json.load(open('_phase_g_features_auc.json'))
print(f['n_manipulators_pooled'] / f['n_traders_pooled'])   # 0.1009 trader prevalence
for k, v in f['per_feature_auc'].items():
    print(k, v['auc'], v['auc_raw'], v['direction'])
"
```
