# Remediation plan — Paper 1, post-audit

**Companion to:** [`AUDIT.md`](AUDIT.md)
**Status:** Springer *Machine Learning* submission paused, 6 August 2026
**Owner:** Sumit Sontakke · **Supervisor sign-off required:** Dr. Milan Joshi

---

## Guiding decision

The paper's evidence supports a **different claim** from the one it currently makes.

- **Drop as the headline:** "structural priors fail to transfer; the model ordering inverts." Not supported — the family-disjoint models appear not to have trained (AUDIT B1), and the comparison is confounded (B2).
- **Promote to the headline:** *when* feature augmentation helps and *when it silently fails*. Evidence: +0.347 paired recall with a tight CI, a clean cross-generator ranking-vs-threshold finding, and a systematic 28%-of-clique-runs failure mode that is currently unreported.

Everything below serves that repositioning.

---

## Workstream A — Research integrity (do first, blocks everything)

Independent of venue, independent of whether the paper is ever resubmitted.

| # | Task | Refs | Effort |
|---|---|---|---|
| A1 | Rebuild `thebibliography` from scratch. Verify every entry against a DOI. Delete anything unverifiable. | B10 | 3 h |
| A2 | Fix the `sun2022fraudgnn` key/content mismatch — the entry is Xu et al. GIN. Re-check every `\cite` resolves to the intended work. | B10 | 1 h |
| A3 | Remove the 8 uncited references, or cite them properly where they belong. | B11 | 1 h |
| A4 | Take both preprint PDFs down from `docs/papers/`, or replace them with a version carrying a "superseded — under revision" banner. They are publicly linked and contain the disputed claims. | B1–B5 | 30 min |

**Gate:** nothing else ships until A1–A4 are done.

---

## Workstream B — Establish what actually happened in the family-disjoint runs

The single most important open question. Until it is answered we do not know whether we have a finding or a bug.

| # | Task | Refs | Effort |
|---|---|---|---|
| B1 | Inspect the three `v4_no_*` checkpoints. Confirm or refute the flag-everything hypothesis: check score variance, output-layer saturation, and the epoch at which early stopping fired. | AUDIT B1 | 4 h |
| B2 | Rerun the three folds with relaxed early stopping (patience ≥ 20, larger validation pool) and ≥ 5 seeds each. | AUDIT B1, B7 | 1–2 days GPU |
| B3 | Rerun with a **matched training distribution** — tier-2 and v4 must both train leave-one-family-out within the same cohort. The current comparison is confounded. | AUDIT B2 | 1 day |
| B4 | Add the control that separates the two hypotheses: an **MLP on the same six node features**, no message passing. If the MLP transfers and v4 does not, the structural-prior story survives. If both fail, it was optimisation. | AUDIT B1 | 1 day |

**Decision point after B1–B4:**

- *If the collapse reproduces under a fair setup* → the original claim is real, and the paper can be retitled back toward it with much stronger evidence.
- *If it does not reproduce* → demote family-disjoint to a preliminary observation in Limitations, and ship the repositioned paper described above.

Note: §5.1 already shows that increasing patience from 6 to 12 *degraded* the model, while §6/§8 propose longer patience as the fix. That contradiction needs resolving in B2.

---

## Workstream C — Statistical rigour (MLJ requirement #3)

Cheap. The data is already on disk.

| # | Task | Refs | Effort |
|---|---|---|---|
| C1 | DeLong confidence intervals on every reported AUC. | B7 | 4 h |
| C2 | Bootstrap CIs over runs for every recall and purity figure. | B7 | 3 h |
| C3 | Wilcoxon signed-rank over the 50 paired runs for v1 vs v4. Headline result becomes: **+0.347, 95% CI [0.282, 0.412], 45/50 runs.** | B7 | 1 h |
| C4 | Rerun everything at ≥ 5 seeds; report mean ± sd. Single-seed results will not pass review. | B7 | 2 days |
| C5 | State the class prior everywhere (**10.09% trader, 3.37% edge**) and add a chance-baseline row to every purity table. Note explicitly that v1's within-generator purity is at or below chance. | B6 | 2 h |
| C6 | Label every aggregate as pooled or mean-of-runs. The 0.83 / 0.753 discrepancy must be resolved. | B7 | 1 h |

---

## Workstream D — Correct the reported numbers

Every item here is a factual error in the manuscript.

| # | Task | Refs |
|---|---|---|
| D1 | Rewrite §5.1 with the true values: v1 = 0.6385, v2 = 0.3594, v3 = 0.4837. Correct the metric label (edge, not trader). Rewrite the narrative — v2 (focal + patience) is worse than v3 (patience only). | B3 |
| D2 | Report **raw** feature AUCs, or fix each feature's direction on the *training* cohort and disclose the procedure in §4.2. Current Table 2 is test-set-selected. | B4 |
| D3 | Reconcile the taxonomy story with the measured directions — four of six features run opposite to their stated rationale. This may require rewriting the feature motivation rather than the numbers. | B4 |
| D4 | Rewrite or delete §5.10. All three of its claims contradict the pooled statistics, and it is attributed to the wrong cohort. | B5 |
| D5 | Resolve the φ6 arithmetic problem (values of 300–337 in ~201-trader runs). Either the implementation leaks across runs or the paper's definition is wrong. | B5 |
| D6 | Fix cohort sizes: ~201 traders/run, not ~500. Reconcile Table 1 with §3.1's manipulator percentages. | S8 |
| D7 | Reconcile the runtime figures (30 min vs 45 s; 2 h vs 170 min). | S7 |
| D8 | Sweep the MINOR list in AUDIT §5 — roughly 16 small numerical and wording corrections. | §5 |

---

## Workstream E — Meet MLJ's remaining bar

| # | Task | Refs | Effort |
|---|---|---|---|
| E1 | Run **at least one external published baseline**. GAT and GIN are inductive and drop into the existing pipeline with minimal work; CARE-GNN or FdGars would be stronger. Currently zero external comparisons. | B6 | 2–3 days |
| E2 | Add an in-distribution evaluation, or delete the "holds in distribution, reverses under shift" framing. There is currently no in-distribution number anywhere. | B9 | 4 h |
| E3 | Run the benign-only cohort and compute a real false-positive rate. `locked_benign_alarm` is a `-1.0` sentinel in every artifact. | S6 | 1 day |
| E4 | Add figures: score-distribution plot across cohorts (supports the ranking-vs-threshold claim), ROC curves, and a per-run v1-vs-v4 recall scatter that shows the clique failures. All are near-free from cached artifacts. | S9 | 1 day |
| E5 | Write up the clique failure analysis as a first-class result — 5 of 18 clique runs, v4 recall 0.031–0.170 versus a v1 baseline that beat it. | B8 | 1 day |

---

## Workstream F — Rewrite for the ML audience

Only after B–E land.

| # | Task | Refs |
|---|---|---|
| F1 | Rewrite Related Work to cover GNN-OOD literature: Errica et al., Shchur et al., GOOD / OOD-GNN / EERM, size-generalisation, "MLPs match GNNs." Currently absent. | S1 |
| F2 | Rewrite the contributions list and conclusion to state the general-ML claim. Abstract and conclusion currently argue different papers. | S1 |
| F3 | Drop the "stacked" framing — Table 5 shows the GNN score contributes ΔAUC +0.000. It is a six-feature GBM. | S2 |
| F4 | Correct the Discussion's overstatement of Table 7, and report the recall@p99 drops (0.619 → 0.473 / 0.709 / **0.257**) alongside the AUCs. | S3 |
| F5 | Merge §6, §8, §9 into one Limitations section. Replace four restatements of the early-stopping caveat with the real limitations. | S4 |
| F6 | Disclose the capacity sweep in `_auc_sweep_results.json` and reconcile it with the "ceiling" conclusion and the max-aggregator choice. | S5 |
| F7 | Fix author metadata: institutional emails, ORCIDs, corresponding-author designation, drop "Dr." from the author list. | §5 |

---

## Sequencing

```
A (integrity)  ──► B (diagnose) ──► decision point
                        │
                        ├─► C (statistics)  ─┐
                        ├─► D (corrections) ─┼─► F (rewrite) ──► resubmit
                        └─► E (MLJ bar)     ─┘
```

**Realistic timeline:** A is days. B is 1–2 weeks including GPU time. C and D can run in parallel with B. E1 and E3 are the long poles. F is a week. **Six to eight weeks** to a submittable manuscript, assuming the B decision point doesn't open new questions.

---

## Gate criteria before any resubmission

No submission until every one of these is true:

1. Every reference verified against a DOI; zero uncited entries.
2. Every reported number reproduces from a committed artifact, checked by a script in the repo.
3. Every AUC, recall and purity figure carries a CI or ± sd, over ≥ 5 seeds.
4. Class prior stated; chance baseline present in every table with a purity column.
5. At least one external published baseline reported.
6. The family-disjoint claim either re-established under a fair setup, or demoted to Limitations.
7. Failure cases reported, including the clique runs.
8. Someone other than the author has re-checked the manuscript against the artifacts.

---

## Venue

Springer *Machine Learning* remains the target — Dr. Milan's preference stands, and the repositioned paper is a better fit for it than the current one, since the claim becomes methodological rather than applied.

Fallbacks if MLJ desk-rejects on scope after remediation: *International Journal of Data Science and Analytics* (Springer), then ACM ICAIF.

**Paper 2** (the pipeline/deployment paper) is unaffected by the claim-level findings but shares the bibliography and several of the same numbers. Workstreams A, C5 and D must be applied to it before it goes anywhere.
