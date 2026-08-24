# C6 — Pooled vs mean-of-runs reconciliation

The paper mixes two aggregations without labelling. This table
shows both for every per-run recall series we can extract. Use
the correctly-labelled value in the manuscript.

| Variant | N | Pooled (metrics field) | Mean of runs | Δ (pooled − mean) | Which the paper cites? |
|---|---:|---:|---:|---:|:---|
| v1 | 50 | 0.3438 (cv_recall) | 0.4060 | -0.0623 |  |
| v1_abides_expanded_v1 | 15 | 0.7275 (cv_recall) | 0.8556 | -0.1281 |  |
| v1_abides_pilot_v1 | 3 | 0.6437 (cv_recall) | 0.7590 | -0.1153 |  |
| v2 | 50 | 0.3388 (cv_recall) | 0.4060 | -0.0672 |  |
| v3 | 50 | 0.9992 (cv_recall) | 1.0000 | -0.0008 |  |
| v4 | 50 | 0.8091 (cv_recall) | 0.7528 | +0.0563 | **paper cites 0.83 → PROBABLY POOLED cv_recall** and the '0.753' figure = mean_of_runs |
| v4_abides_expanded_v1 | 15 | 0.9731 (cv_recall) | 0.9625 | +0.0107 |  |
| v4_abides_pilot_v1 | 3 | 0.9715 (cv_recall) | 0.9169 | +0.0546 |  |
| v4_no_clique | 50 | 0.8679 (cv_recall) | 0.9029 | -0.0350 |  |
| v4_no_mixed | 50 | 0.9735 (cv_recall) | 0.9807 | -0.0072 |  |
| v4_no_ring | 50 | 0.8746 (cv_recall) | 0.9242 | -0.0496 |  |

## Recommendation for the manuscript

Every reported recall/precision figure should be either:
* Prefixed with **'pooled'** if it aggregates over edges/traders regardless of run boundary (this is what `cv_recall` etc. store);
* Prefixed with **'mean-of-runs (n=N)'** if it averages run-level values (each run counts once regardless of size).

The two are provably different when runs vary in size or in
positive-class density — which is the case here.

For paper §5.3 and §5.4, our recommendation is to report both:

> v4 achieves pooled edge recall X.XXX (weighted by edge count)
> and mean-of-runs recall Y.YYY (n=50, SD Z.ZZZ) with the same
> operating threshold.
