# Artifact Provenance Map

Generated: 2026-08-10

Purpose: map submission-facing claims, tables, and figures to the local
artifacts that support them.

## Evidence-to-Artifact Map

| Claim or manuscript object | Supporting artifact | Verification |
|---|---|---|
| Bibliography and withdrawn preprint cleanup completed | `../AUDIT.md`, `../REMEDIATION_PLAN.md` | Local remediation verification passed |
| Class prior is a precision baseline, not an FPR bound | `C/CHANCE_REFERENCE.md` | Local `verify_C.ps1` passed |
| Statistical tables regenerated with deterministic reports | `C/C_STATS_REPORT.md` | Local `verify_C.ps1` passed |
| Existing v4 no-family checkpoints show saturation | `B/b1_v4_no_family_score_diagnostics.md` | Local `verify_B.ps1` passed |
| Tabular/MLP matched controls transfer under family-disjoint semantics | `B/b_matched_family_disjoint_report.md` | Local `verify_B.ps1` passed |
| Final benign-only FPR denominator exists | `E3/e3_fpr_report.md` | Local `verify_E3.ps1` passed |
| E3 cohort was pre-registered before synthesis | `E3/PREREGISTRATION.json` | `E3/SYNTHESIS_STATUS.json` |
| Paper-ready diagnostic figures exist | `E4/E4_FIGURES_REPORT.md` | Local `verify_E4.ps1` passed |
| Clique failure analysis is evidence-backed | `E5/clique_failure_section.tex` | Manual manuscript review required |
| Threshold claims are bounded by policy | `THRESHOLD_POLICY_NOTE.md` | Manual manuscript review required |

## Docker Commands Used For E3 Final

```powershell
docker compose -f outputs/remediation/E3/docker-compose.yml run --rm preregister-final
docker compose -f outputs/remediation/E3/docker-compose.yml run --rm synth-final
docker compose -f outputs/remediation/E3/docker-compose.yml run --rm fpr
.\outputs\remediation\E3\verify_E3.ps1
```

## E3 Reproducibility Notes

- Cohort root in remediation workspace: `outputs/e3_benign_final`
- Cohort type: `pre_registered_e3_benign_final`
- Base seed: `20260517`
- Benign seed offset: `3000000000`
- Runs: 50
- Traders per run: 1500
- Session length: 120 minutes
- Scored traders per variant: 75,000
- Failed runs: 0

## Remaining Provenance Gaps

| Gap | Status | Owner |
|---|---:|---|
| Matched v4 family-disjoint rerun provenance | Open | Codex |
| External GAT/GIN baseline provenance | Open | Codex |
| Exact IDA/SAGE upload/template constraints | Partially complete | Codex/Sumit |
| License and generated-data redistribution policy | Open | Sumit |
| Final PDF build log and visual review | Open | Milan/Codex |
