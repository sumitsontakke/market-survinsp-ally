# Workstream B1 - v4 no-family checkpoint post-mortem

Status: diagnostic pass over existing v4 leave-one-family checkpoints.
This does not replace a matched v4 rerun; it tests whether the released
checkpoints show the audit's flag-everything signature.

| Artifact | Threshold | Edge score std | Edge predicted positive rate | Edge precision | Edge prevalence | Held-out trader flag rate | Held-out trader precision | Held-out trader recall | Saturated? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| v4_no_clique | 0.50 | 0.067807 | 0.8142 | 0.0359 | 0.0337 | 0.9004 | 0.0153 | 1.0000 | True |
| v4_no_ring | 0.40 | 0.079287 | 0.8459 | 0.0348 | 0.0337 | 0.9347 | 0.0143 | 1.0000 | True |
| v4_no_mixed | 0.20 | 0.063071 | 0.9739 | 0.0336 | 0.0337 | 0.9787 | 0.0137 | 1.0000 | True |

## Interpretation

- Saturation means predicted-positive rate is at least 80% and precision
  is within 0.01 of edge prevalence.
- A saturated result supports the audit interpretation that the checkpoint
  is operating like a flag-most/flag-all model, not a clean structural
  transfer failure.
- The remaining B gate is still a matched v4 retrain/eval.
