# Workstream E5 - clique failure analysis writeup

**Purpose.** Turn the unreported audit-B8 finding into a defensible
manuscript subsection. The corrected version uses the raw Phase-G
artifacts, not unsupported mechanism guesses.

**Depends on:** Workstream C outputs, E4 figure
`fig_per_run_scatter.pdf`, and raw OOD scenario configs under
`outputs/phase_g_test_ood/`.

**Wall-clock:** None - pure text. Ready for Milan review before
insertion.

## Files

| File | Purpose |
|---|---|
| `README.md` | you are here |
| `clique_failure_section.tex` | one `\subsection{Failure Modes of Feature Augmentation}` ready for insertion, with a companion table listing the 5 failure runs |

## What changed after independent review

The previous E5 draft made two unsupported claims:

- Failed clique runs had smaller manipulator groups.
- Failed clique runs were explained by an unsupported burst-window
  mechanism.

The raw configs do not support either claim. The corrected section now
uses the verified pattern:

- All 5 v4 failures are clique-family runs.
- All 5 low-intensity clique runs fail under v4.
- None of the 13 medium/high-intensity clique runs fails.
- Failing and successful cliques have essentially identical participant
  counts: 20.6 vs 20.7 mean participants.
- Failing cliques are not shorter: 77.2 vs 73.5 mean minutes.
- Manipulator mean order count is lower in failed cliques: 37.3 vs 66.8.

## What the section says

1. **Framing.** Pooled statistics hide a systematic failure subset:
   v4 has higher average recall on clique but materially higher
   dispersion.
2. **Table.** Lists the 5 failure runs with intensity, concealment, v1
   recall, and v4 recall.
3. **Evidence-backed explanation.** Low-intensity clique is the observed
   failure subset; the feature representation appears less separated
   from benign behaviour in those runs.
4. **Conservative boundary.** The section explicitly avoids claiming a
   causal mechanism without a targeted ablation.
5. **Operational implication.** Do not use live per-run recall as a
   fallback trigger, because recall requires labels. Use labelled replay
   cohorts and benign-only FPR testing before retiring v1.

## How to insert

1. Copy the contents of `clique_failure_section.tex` into
   `outputs/springer_mlj/mlj_manuscript.tex` immediately after
   `\subsection{Family-Disjoint Result}` and before the current case
   study.

2. Delete the existing `\subsection{Case Study: A Successful Ring
   Detection}`. That section is FIXME(audit-B5): its claims contradict
   pooled statistics and it is attributed to the wrong cohort.

3. Insert `fig_per_run_scatter.pdf` from
   `../E4/figures/` near the new subsection:

```latex
\begin{figure}[t]
    \centering
    \includegraphics[width=\linewidth]{fig_per_run_scatter.pdf}
    \caption{Per-run recall, v4 vs v1, on the within-generator OOD
             cohort. Each point is one run; colour marks manipulation
             family. The five low-intensity clique runs on which v4
             underperforms v1 are annotated.}
    \label{fig:per-run-scatter}
\end{figure}
```

## Sign-off notes

**Safe numerically before Milan's review:**
- The five-run table.
- The low-intensity clique pattern.
- The participant-count, duration, and order-count comparisons.
- The corrected statement that class prevalence is not an FPR bound.

**Still needs Milan/reviewer judgement:**
- Whether this subsection fully replaces the old case study or becomes
  a shorter limitations/failure-analysis subsection.
- Whether to add a targeted intensity ablation before submission.
- Whether Workstream E3 benign-only FPR should be mandatory before the
  final camera-ready version or before initial submission.
