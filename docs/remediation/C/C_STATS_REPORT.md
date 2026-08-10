# Workstream C — statistical rigour summary

Generated in 4.4 seconds.

## Class prior (top of every downstream table)

* Trader-level prevalence: **0.1009**
* Edge-level prevalence: **0.0337**

## Sub-report status

| # | Report | Status | Detail file |
|---|---|:---:|---|
| C1 | C1 Hanley-McNeil AUC CIs | ✅ | [DELONG_TABLE.md](DELONG_TABLE.md) |
| C2 | C2 Bootstrap CIs | ✅ | [BOOTSTRAP_TABLE.md](BOOTSTRAP_TABLE.md) |
| C3 | C3 Wilcoxon paired | ✅ | [WILCOXON_PAIRED.md](WILCOXON_PAIRED.md) |
| C5 | C5 Class prior + chance | ✅ | [CHANCE_REFERENCE.md](CHANCE_REFERENCE.md) |
| C6 | C6 Pooled vs mean-of-runs | ✅ | [POOLED_VS_MEAN.md](POOLED_VS_MEAN.md) |

## Next-step guidance for D (number corrections)

All 5 sub-reports generated. Read them in this order to
plan the D-corrections:

1. **CHANCE_REFERENCE.md** — the class prior. Any purity
   number in the paper below this is at or below chance.
2. **WILCOXON_PAIRED.md** — the +0.347 CI headline. This
   becomes the new abstract sentence.
3. **DELONG_TABLE.md** - approximate AUC CI table for Sec. 5.
4. **BOOTSTRAP_TABLE.md** — CIs for recall + per-family
   recall in Tables 4-6.
5. **POOLED_VS_MEAN.md** — resolves the 0.83 / 0.753
   discrepancy so you can pick which figure to cite.

Send this file's contents back to me (or point me at it)
and I'll use the numbers to build the D-corrections patch
for the manuscript.
