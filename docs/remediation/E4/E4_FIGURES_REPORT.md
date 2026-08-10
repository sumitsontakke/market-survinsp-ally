# Workstream E4 - figures

Generated in 2.8 seconds.

All figures saved as PDF (LaTeX-ready via `\includegraphics{}`) to
`E4/figures` in this public remediation package.

| # | Figure | Status | File |
|---|---|:---:|---|
| 1 | Per-run scatter (v1 vs v4) | OK | [fig_per_run_scatter.pdf](figures/fig_per_run_scatter.pdf) |
| 2 | Family recall bars | OK | [fig_family_recall_bars.pdf](figures/fig_family_recall_bars.pdf) |
| 3 | AUC across regimes | OK | [fig_auc_across_regimes.pdf](figures/fig_auc_across_regimes.pdf) |
| 4 | Purity vs chance | OK | [fig_purity_vs_chance.pdf](figures/fig_purity_vs_chance.pdf) |
| 5 | Per-run recall distribution | OK | [fig_recall_distribution.pdf](figures/fig_recall_distribution.pdf) |

## Suggested manuscript placement

* `fig_per_run_scatter.pdf` -> new subsection '§5.10a Failure modes
  of feature augmentation' (replaces the current §5.10 case study
  per Milan sign-off).
* `fig_family_recall_bars.pdf` -> Table 4 replacement or
  supplementary figure alongside §5.3.
* `fig_auc_across_regimes.pdf` -> diagnostic appendix only until
  Workstream B produces matched family-disjoint comparisons.
* `fig_purity_vs_chance.pdf` -> Table 6 supplement, illustrates the
  audit-B6 class-prior concern visually.
* `fig_recall_distribution.pdf` -> §5 supplement, motivates the
  bootstrap CIs from Workstream C.

All figures use the same PES navy/red palette and are consistent
with the repo's existing docs/img/ style.
