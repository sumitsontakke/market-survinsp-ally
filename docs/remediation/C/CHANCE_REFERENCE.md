# C5 — Class prior + chance-baseline reference

## Prevalence (class prior) — MUST appear in every purity table

* Trader-level prevalence: **0.1009** (1013 manipulators of 10037 traders pooled)
* Edge-level prevalence: **0.0337**

> **A trader-level purity below 0.1009 is at or below chance.** Random guessing achieves this purity by definition.

## Reported purity vs chance

| Variant | Family | Purity | Chance | vs chance |
|---|---|---:|---:|:---:|
| v1 | clique | 0.1132 | 0.1009 |  |
| v1 | mixed | 0.0937 | 0.1009 | ⚠ at or below chance |
| v1 | ring | 0.1355 | 0.1009 |  |
| v1_abides_expanded_v1 | clique | 0.0957 | 0.1009 | ⚠ at or below chance |
| v1_abides_expanded_v1 | mixed | 0.2485 | 0.1009 |  |
| v1_abides_expanded_v1 | ring | 0.2763 | 0.1009 |  |
| v1_abides_pilot_v1 | clique | 0.1070 | 0.1009 |  |
| v1_abides_pilot_v1 | mixed | 0.2709 | 0.1009 |  |
| v1_abides_pilot_v1 | ring | 0.2749 | 0.1009 |  |
| v2 | clique | 0.1123 | 0.1009 |  |
| v2 | mixed | 0.0859 | 0.1009 | ⚠ at or below chance |
| v2 | ring | 0.0944 | 0.1009 | ⚠ at or below chance |
| v3 | clique | 0.2261 | 0.1009 |  |
| v3 | mixed | 0.1908 | 0.1009 |  |
| v3 | ring | 0.2325 | 0.1009 |  |
| v4 | clique | 0.7742 | 0.1009 |  |
| v4 | mixed | 0.7050 | 0.1009 |  |
| v4 | ring | 0.7287 | 0.1009 |  |
| v4_abides_expanded_v1 | clique | 0.0942 | 0.1009 | ⚠ at or below chance |
| v4_abides_expanded_v1 | mixed | 0.2689 | 0.1009 |  |
| v4_abides_expanded_v1 | ring | 0.2933 | 0.1009 |  |
| v4_abides_pilot_v1 | clique | 0.1026 | 0.1009 | ⚠ at or below chance |
| v4_abides_pilot_v1 | mixed | 0.2798 | 0.1009 |  |
| v4_abides_pilot_v1 | ring | 0.3165 | 0.1009 |  |
| v4_no_clique | clique | 0.2242 | 0.1009 |  |
| v4_no_clique | mixed | 0.1872 | 0.1009 |  |
| v4_no_clique | ring | 0.2289 | 0.1009 |  |
| v4_no_mixed | clique | 0.2277 | 0.1009 |  |
| v4_no_mixed | mixed | 0.1907 | 0.1009 |  |
| v4_no_mixed | ring | 0.2320 | 0.1009 |  |
| v4_no_ring | clique | 0.2178 | 0.1009 |  |
| v4_no_ring | mixed | 0.1855 | 0.1009 |  |
| v4_no_ring | ring | 0.2188 | 0.1009 |  |

**Rows at or near chance: 6 / 33**

## Chance baselines by class of metric

| Metric | Chance value | Meaning |
|---|---:|---|
| Trader-level purity/precision | 0.1009 | Random guess flags all traders; 10.09% of them are manipulators |
| Edge-level purity/precision | 0.0337 | Same at edge level |
| AUC | 0.5000 | Coin-flip ranker |
| Recall | n/a | No universal chance value; expected recall depends on the predicted-positive rate |
| F1 (at trader base rate) | 0.1833 | Flag-everything policy at trader base rate |
