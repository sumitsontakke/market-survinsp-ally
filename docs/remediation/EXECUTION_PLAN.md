# Remediation execution plan — build-run-verify cycle

**Companion to:** [`../../docs/AUDIT.md`](../../docs/AUDIT.md) and
[`../../docs/REMEDIATION_PLAN.md`](../../docs/REMEDIATION_PLAN.md).

**Model of collaboration.** I produce artifacts (Python scripts,
Dockerfiles, LaTeX patches, compose files). You run them on the RTX
5060 Ti / 96 GB RAM machine. We exchange results at defined gates.
This mirrors how we shipped v0.1.0 and v0.2.0 — trainer-gpu container,
outputs/ bind-mount, JSON-in-JSON-out.

**Hardware assumption.** RTX 5060 Ti (sm_120), 96 GB system RAM,
Docker Desktop with NVIDIA runtime, Windows PowerShell shell.

---

## 0. Zero-th step: fix the git state before anything else

Your local `main` still tracks the deleted `fix/reviewer-audit-fixes`
branch as its upstream, so `git pull` errors out.

```powershell
cd E:\PesFinal\market-survinsp-ally\_gitrepo
git branch --unset-upstream main
git branch --set-upstream-to=origin/main main
git pull   # should succeed now
```

**Verify:** `git status` shows `Your branch is up to date with 'origin/main'.`
without warnings.

---

## Legend for each workstream

- **Deliverables (mine)** — files I produce and save under `outputs/remediation/<workstream>/`
- **Execution (yours)** — commands you run; expected wall-clock in parentheses
- **Gate output (yours → mine)** — the file(s) you send back that tell me the step passed and I can proceed
- **Blocks** — what future workstreams can't start until this gate clears

---

## Workstream A — Integrity (must clear before B–F)

**Estimated wall-clock:** 30 min mine + 15 min yours + 30 min supervisor review.

### A1 + A2 + A3 — Bibliography surgery

**Deliverables (mine):**
- `outputs/remediation/A/apply_A_bibliography.ps1` — patches all four
  .tex files atomically:
  - `outputs/springer_mlj/mlj_manuscript.tex`
  - `outputs/arxiv_uploads/paper_v1/model_journey_paper.tex`
  - `_gitrepo/docs/papers/model_journey_paper.tex`
  - `_gitrepo/docs/papers/model_journey_paper_v2.tex`
- `outputs/remediation/A/verify_A.ps1` — post-conditions checker
  (bibitem count = 10, all `\cite{}` keys resolve to a surviving
  bibitem, no orphaned references)
- `outputs/remediation/A/BIBLIOGRAPHY_KEPT.md` — the surviving 10
  entries with justification for each
- `outputs/remediation/A/BIBLIOGRAPHY_REMOVED.md` — the 10 removed
  entries with per-item reason

**Deletion decisions (audit-confirmed):**
- `khanna2021review` — fabricated journal, delete + reword the two
  citation sites
- `sun2022fraudgnn` — key/content ambiguity per audit; delete +
  reword. Can be re-added by you after web-verifying against ACM CSUR
- `cong2020amlsim` — attribution wrong, delete
- `nguyen2023iclr` — fabricated workshop, delete
- `leskovec2014snap`, `chen2016xgboost`, `wang2019fdgars`,
  `liu2021pickfeat`, `xu2019gin`, `dou2020carefraud` — all uncited,
  delete (Workstreams E1 and F1 will bring back the ones needed for
  external-baseline comparison)

**Surviving entries (10, all high-confidence real):**
`cao2014pso`, `hamilton2017graphsage`, `velickovic2018gat`,
`kipf2017gcn`, `lin2017focal`, `friedman2001gradient`,
`recht2019imagenet`, `koh2021wilds`, `byrd2019abides`,
`cont2001stylized`

**Execution (yours):**
```powershell
cd E:\PesFinal\market-survinsp-ally
.\outputs\remediation\A\apply_A_bibliography.ps1
.\outputs\remediation\A\verify_A.ps1
```
Expected verify output: `PASS — 4 files patched, 0 broken cites,
10 bibitems remain in each file.`

**Gate output → me:** the verify output (paste in chat). If green, I
proceed to A4.

**Blocks:** Everything else in the plan.

---

### A4 — Withdraw public preprint PDFs

**Deliverables (mine):**
- `outputs/remediation/A/apply_A4_withdraw.ps1` — deletes the two PDFs,
  patches README.md's "Papers" section to say "temporarily withdrawn
  pending revision", patches `_gitrepo/docs/papers/CITATIONS.md` to
  remove PDF links and replace with a withdrawal notice
- `outputs/remediation/A/verify_A4.ps1` — confirms PDFs gone,
  README + CITATIONS wording updated

**Execution (yours):**
```powershell
.\outputs\remediation\A\apply_A4_withdraw.ps1
.\outputs\remediation\A\verify_A4.ps1
git status  # should show 3 modified/deleted files
```

**Gate output → me:** `git status` output + a "PR opened, CI green"
confirmation once you push.

---

## Workstream B — Diagnose the family-disjoint runs

**The single most important experiment.** Until B1 finishes we don't
know whether the "collapse" is a real transfer failure or a training
bug. Sequence matters.

### B1 — Checkpoint post-mortem (**do first, blocks B2–B4**)

**Deliverables (mine):**
- `outputs/remediation/B/inspect_checkpoints.py` — loads the three
  `v4_no_ring.pt`, `v4_no_clique.pt`, `v4_no_mixed.pt` checkpoints,
  computes:
  - Score distribution per fold (histogram + summary stats)
  - Output-layer activation saturation (fraction of edges at logit > 5)
  - Early-stopping epoch (from training history if persisted)
  - Score variance vs `V4_full` baseline
- `outputs/remediation/B/Dockerfile.inspect` — reuses your existing
  trainer-gpu image; just adds the inspection script
- `outputs/remediation/B/docker-compose.remediation-b1.yml` — one
  service, bind-mounts outputs/ and models/

**Execution (yours):**
```powershell
docker compose -f outputs/remediation/B/docker-compose.remediation-b1.yml `
  up --build inspect-checkpoints
# Wall-clock: ~2 minutes
```

**Gate output → me:** `outputs/remediation/B/b1_checkpoint_report.json`.
This tells us whether the models trained at all.

**Decision from B1 output:**
- If score std < 0.05 (near-constant) and >90% edges saturated →
  the flag-everything hypothesis is confirmed. Proceed to B2.
- If scores are diverse but AUC is still ~0.5 → real transfer failure,
  and the paper's original claim survives (with much more work needed).

---

### B2 — Rerun with relaxed early stopping + multi-seed

**Deliverables (mine):**
- `outputs/remediation/B/rerun_disjoint.py` — retrains v4 leave-one-out
  with:
  - `patience >= 20` (audit note: current patience of 6→12 *hurt*
    performance in §5.1; need to test 20–30 range)
  - `--seeds 42,43,44,45,46` (5 seeds per fold)
  - Enlarged validation split
- Dockerfile + compose using existing `trainer-gpu`

**Execution (yours):**
```powershell
docker compose -f outputs/remediation/B/docker-compose.remediation-b2.yml `
  up --build rerun-disjoint
# Wall-clock estimate on RTX 5060 Ti: ~30-45 min per fold × 3 folds × 5 seeds
# = ~8-12 hours. Suggest running overnight.
```

**Gate output → me:**
`outputs/remediation/B/b2_disjoint_rerun_metrics.json` (per-fold AUC +
score stats + early-stop epoch for each seed).

---

### B3 — Matched training distribution

**Deliverables (mine):**
- `outputs/remediation/B/train_tier2_disjoint_within_50run.py` — trains
  tier-2 leave-one-family-out *within* the same 250-run cohort v4 uses
  (rather than the 50-run OOD cohort tier-2 currently uses). Removes
  the confounding audit B2 identifies.

**Execution (yours):**
```powershell
docker compose -f outputs/remediation/B/docker-compose.remediation-b3.yml `
  up --build tier2-matched
# Wall-clock: ~10 min per fold × 3 folds = ~30 min (CPU-only, tier-2 GBM)
```

**Gate output → me:**
`outputs/remediation/B/b3_tier2_matched_metrics.json`.

---

### B4 — MLP-on-features control

**Deliverables (mine):**
- `outputs/remediation/B/train_mlp_control.py` — trains a plain MLP on
  the same 6 engineered features (no message passing) with matched
  leave-one-family-out setup. This is the single experiment that
  separates "structural prior failed to transfer" from "optimisation
  failed" per audit B1.

**Execution (yours):**
```powershell
docker compose -f outputs/remediation/B/docker-compose.remediation-b4.yml `
  up --build mlp-control
# Wall-clock: ~5 min per fold × 3 folds × 5 seeds = ~75 min GPU or 3 hours CPU
```

**Gate output → me:**
`outputs/remediation/B/b4_mlp_control_metrics.json`.

**Decision point after B1–B4** (per REMEDIATION_PLAN.md):
- Collapse reproduces under fair setup + MLP fails too → original
  claim survives, retitle back with much stronger evidence.
- MLP transfers but v4 collapses → structural prior transfer failure
  is real, need architectural discussion.
- Both transfer fine → the original v4 collapse was a training bug,
  demote family-disjoint to a Limitations paragraph, ship the
  repositioned paper described in REMEDIATION_PLAN §"Guiding decision".

---

## Workstream C — Statistical rigour

**Wall-clock:** ~2 hours mine + ~30 min yours. No GPU needed; runs
against existing JSON artefacts.

### C1 — DeLong CIs on every AUC

**Deliverables (mine):**
- `outputs/remediation/C/compute_delong_cis.py` — walks every
  `_phase_g_*.json` artefact, computes 95% DeLong CI for every AUC,
  writes a table
- `outputs/remediation/C/DELONG_TABLE.md` — the CI table, formatted
  for direct paste into §5

**Execution (yours):**
```powershell
docker compose -f outputs/remediation/C/docker-compose.remediation-c.yml `
  up --build compute-delong
# Wall-clock: ~30 seconds
```

**Gate output → me:** `outputs/remediation/C/DELONG_TABLE.md`.

### C2, C3, C5, C6 — bundled

Same pattern:
- `bootstrap_recall_purity.py` — bootstrap CIs (10k resamples per row)
- `wilcoxon_paired.py` — the +0.347 CI headline (v1 vs v4 over 50 paired runs)
- `class_prior_reference.py` — computes 10.09% trader / 3.37% edge,
  emits a `CHANCE_REFERENCE.md`
- `pooled_vs_meanofruns.py` — computes both quantities per section,
  emits a `POOLED_VS_MEAN.md` disambiguation table

All package into one compose file `up --build all-c-stats` — one
command from your side.

**Wall-clock:** ~10 min total.

### C4 — Multi-seed rerun

Requires GPU. Sub-task of B2 (5-seed disjoint) plus an extension for
the non-disjoint numbers. Handled as B2's byproduct + one additional
compose service.

---

## Workstream D — Correct the reported numbers

**Wall-clock:** ~4 hours mine + ~1 hour yours + ~2 hours supervisor
review before applying to manuscript.

### D-verify — script the audit-vs-manuscript delta

**Deliverables (mine):**
- `outputs/remediation/D/verify_numbers.py` — extracts every
  quantitative claim from the manuscript (via regex over §5), looks up
  the corresponding artefact value, produces a diff report
- `outputs/remediation/D/NUMBER_DELTAS.md` — table: claim vs artefact
  vs proposed correction

**Execution (yours):**
```powershell
docker compose -f outputs/remediation/D/docker-compose.remediation-d.yml `
  up --build verify-numbers
```

**Gate output → me:** `NUMBER_DELTAS.md`. I use this to plan D1–D8's
text edits.

### D1–D8 — apply corrections

**Deliverables (mine, after seeing NUMBER_DELTAS.md):**
- `outputs/remediation/D/apply_D_corrections.ps1` — patches
  `mlj_manuscript.tex` with every fixable number correction (D1, D6,
  D7, D8), leaves TODOs for the ones that need re-analysis (D2, D3,
  D4, D5 — those need supervisor sign-off on the reinterpretation)
- `outputs/remediation/D/D1_D8_CORRECTIONS_SUMMARY.md` — human-readable
  before/after for each change

**Blocks:** Ideally runs after B decision point so that any B-triggered
retitling doesn't have to be re-done later.

---

## Workstream E — Meet MLJ's remaining bar

### E1 — External baselines (GAT, GIN)

**Wall-clock:** ~2 days GPU + ~1 day mine to write the wrappers.

**Deliverables (mine):**
- `outputs/remediation/E/gat_baseline.py`, `gin_baseline.py` — drop-in
  replacements for v1/v4 GraphSAGE in the existing pipeline (PyTorch
  Geometric has both)
- Compose services `gat-baseline` and `gin-baseline` under
  `outputs/remediation/E/docker-compose.remediation-e.yml`

**Execution (yours):**
```powershell
docker compose -f outputs/remediation/E/docker-compose.remediation-e.yml `
  up --build gat-baseline gin-baseline
# Wall-clock: ~6-8 hours each on RTX 5060 Ti
```

**Gate output → me:**
`outputs/remediation/E/e1_gat_metrics.json`,
`outputs/remediation/E/e1_gin_metrics.json`.

### E2 — In-distribution evaluation

Small addition to the eval harness; ~1 hour mine, ~15 min yours.

### E3 — False-positive rate (benign-only)

**Deliverables (mine):**
- `outputs/remediation/E/gen_benign_cohort.py` — cohort spec + generator
  invocation for a 50-run benign-only cohort
- `outputs/remediation/E/compute_fpr.py` — score all trained models
  against it, compute per-model FPR@p99

**Execution (yours):**
```powershell
docker compose ... up --build benign-cohort compute-fpr
# Wall-clock: ~2 hours cohort gen + ~5 min per model eval
```

**Gate output → me:** `outputs/remediation/E/e3_fpr_report.json`.

### E4 — Figures from cached artefacts

Pure Python plotting. No GPU. ~2 hours mine + ~2 min yours.

**Deliverables:**
- `outputs/remediation/E/fig_score_distributions.py` — score-dist plot
- `outputs/remediation/E/fig_roc_by_regime.py` — ROC curves
- `outputs/remediation/E/fig_per_run_scatter.py` — v1 vs v4 per-run recall
- All emit `.pdf` files ready for `\includegraphics{}`

### E5 — Clique failure write-up

Text-only insertion into §5. ~2 hours mine, delivered as a
`.tex` diff.

---

## Workstream F — Rewrite for MLJ audience

Depends on B, D, E outcomes. ~1 week mine after those settle.
Delivered as full rewritten sections (F1–F7) plus one diff PR.

**Key decisions before F begins**, which we resolve at the B decision
point (item after B1–B4):

- Original title claim revived vs repositioned to "when feature
  augmentation silently fails"
- Whether the "stacked" framing survives Table 5's ΔAUC = 0.000 (probably not)
- Related Work scope (which of Errica/Shchur/GOOD/OOD-GNN/EERM to cover)

---

## Sequence + realistic timeline

```
Now:
├─► Zero-th (git state fix) — 2 minutes you
├─► A1-A4 (integrity) — same-day
│     ├─► me: build (30 min)
│     ├─► you: apply + verify + PR (45 min)
│     └─► supervisor sign-off on citation changes (30 min)
│
Day 1-2:
├─► B1 (checkpoint post-mortem) — ~2 hours total
│     ├─► me: build (30 min)
│     ├─► you: run + send JSON back (10 min)
│     └─► me: analyse + decide B2 scope (30 min)
│
├─► C1-C6 (statistics) — parallel with B — ~1 day
│     ├─► me: build all 5 scripts (2 hours)
│     ├─► you: run (~15 min compute, 10 min curl output back)
│     └─► me: fold CIs into deliverables (1 hour)
│
Day 2-4:
├─► B2-B4 (retraining) — GPU-bound overnight
│     ├─► me: build (2 hours)
│     ├─► you: kick off + monitor (~12 hours GPU wall-clock)
│     └─► you: send JSONs back
│
├─► B decision point — supervisor call — ~2 hours
│
Day 5-7:
├─► D (number corrections) — after B decision, ~1 day
├─► E1 (external baselines) — GPU-bound ~2 days
├─► E3 (FPR) — ~half day
├─► E4 (figures) — half day
├─► E5 (clique write-up) — half day
│
Week 2:
├─► F (rewrite) — 1 week iterative
├─► Supervisor final review
└─► Resubmit
```

**Realistic total: 2 weeks focused, or 3-4 weeks with your other
commitments. Matches REMEDIATION_PLAN.md's estimate.**

---

## Where I need your intervention (explicit list)

1. **Everything Docker/GPU-facing.** I can't `docker compose up` from
   the sandbox. Every training or GPU run is you.
2. **PDF file deletion.** Sandbox is read-only on binary files under
   the mount. PowerShell only.
3. **Git operations** (push, PR, merge, tag). Same reason.
4. **DOI web verification** for any citation I'm not 100% certain
   about. My sandbox's web access is restricted; a 5-minute
   google-scholar pass by you or Milan is the definitive source.
5. **Supervisor sign-off** at three specific points:
   - Bibliography changes (removing khanna2021review and sun2022fraudgnn
     rewords citation sites — Milan may want to preserve authorial voice)
   - B decision point (retitling vs repositioning is a judgement call)
   - Final manuscript review before resubmission
6. **The "someone other than the author has re-checked the manuscript
   against the artifacts"** gate criterion in REMEDIATION_PLAN — that
   must be Milan or a lab-mate. I don't count.

---

## What I can absolutely do without you

- All Python scripts for B, C, D, E workstreams
- All Dockerfiles + compose files matching your existing trainer-gpu
  pattern
- All LaTeX patch scripts + verification scripts
- All text-only rewrites (Related Work, Introduction, Conclusion,
  Limitations)
- All figure-generation code (matplotlib scripts consuming cached JSON)
- All diff-reports and before/after tables for review

---

## Green light?

If this plan looks right, my next actions are:

1. Fix the git upstream tracking issue (2 min, your PowerShell)
2. Build Workstream A artefacts (~30 min my writing)
3. You apply A and verify (~45 min your side)
4. Send the verify output; I proceed to B1

**Ping me with "go A" and I'll start building the A remediation
scripts.** If any part of the plan doesn't fit your working style or
you want to reorder priorities (e.g. do C-stats first since they're
cheap and unblock the D corrections independently), tell me before I
start.
