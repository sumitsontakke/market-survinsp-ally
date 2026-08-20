"""Benign-only FPR pilot for Phase-G GraphSAGE variants.

This scores the existing no-manipulation UI runs. It is intentionally
labelled as a pilot because the final submission gate still wants a generated,
pre-registered 50-run benign Phase-G cohort.
"""
from __future__ import annotations

import json
import os
import pickle
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path("/app")
OUT = APP / "outputs"
WORK = OUT / "remediation" / "E3"

sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "src"))

from training.dataset.loader import Run  # noqa: E402
from training.dataset.universe import infer_run_family  # noqa: E402
from training.evaluate.locked_stress import _graphs_to_edge_frame  # noqa: E402
from training.features.pyg_builder import (  # noqa: E402
    AUGMENTED_NODE_FEATURE_NAMES,
    DEFAULT_NODE_FEATURE_NAMES,
    build_graph_arrays,
)
from training.models.gnn_graphsage import (  # noqa: E402
    EdgeGraphSAGEModel,
    GraphSAGEConfig,
)
from training.train.projection import project_edge_probs_to_traders  # noqa: E402


VARIANTS = {
    "v1": {
        "state_dir": OUT / "phase_g_state_v1",
        "eval_json": OUT / "_phase_g_eval_results_v1.json",
        "node_features": DEFAULT_NODE_FEATURE_NAMES,
    },
    "v4": {
        "state_dir": OUT / "phase_g_state_v4",
        "eval_json": OUT / "_phase_g_eval_results_v4.json",
        "node_features": AUGMENTED_NODE_FEATURE_NAMES,
    },
}


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=APP,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def read_csv(path: Path, stem: str) -> pd.DataFrame:
    csv = path / f"{stem}.csv"
    if not csv.is_file():
        return pd.DataFrame()
    df = pd.read_csv(csv)
    df.columns = [c.lower().strip() for c in df.columns]
    return df


def load_run_csv(run_dir: Path, *, force_family: str | None = None) -> Run:
    orders = read_csv(run_dir, "orders")
    trades = read_csv(run_dir, "trades")
    scenarios = read_csv(run_dir, "scenarios")
    manifest_path = run_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file() else {}
    )

    if not trades.empty:
        if "timestamp" in trades.columns:
            trades["timestamp"] = pd.to_datetime(trades["timestamp"],
                                                 errors="coerce")
        for col in (
            "buy_trader_id", "sell_trader_id", "instrument_id",
            "scenario_id", "scenario_type",
        ):
            if col in trades.columns:
                trades[col] = trades[col].astype(str)
        if "quantity" not in trades.columns and "volume" in trades.columns:
            trades = trades.rename(columns={"volume": "quantity"})
        if "is_manipulative" in trades.columns:
            trades["is_manipulative"] = (
                trades["is_manipulative"].astype(str).str.lower().eq("true")
            )

    if not orders.empty:
        if "timestamp" in orders.columns:
            orders["timestamp"] = pd.to_datetime(orders["timestamp"],
                                                 errors="coerce")
        if "is_manipulative" in orders.columns:
            orders["is_manipulative"] = (
                orders["is_manipulative"].astype(str).str.lower().eq("true")
            )

    family = force_family or infer_run_family(
        run_dir.name, " ".join(manifest.get("scenario_types", []))
    )
    return Run(
        run_id=run_dir.name,
        run_name=run_dir.name,
        family=family,
        output_path=run_dir,
        orders=orders,
        trades=trades,
        scenarios=scenarios,
        manifest=manifest,
    )


def list_benign_runs() -> list[Path]:
    final_dir = Path(os.environ.get("MSA_E3_BENIGN_DIR", "")).expanduser()
    if str(final_dir) and final_dir.is_dir():
        runs = sorted(d for d in final_dir.iterdir()
                      if d.is_dir() and d.name.startswith("E3_BENIGN_RUN")
                      and (d / "orders.csv").is_file())
        if runs:
            return runs

    base = OUT / "ui_runs"
    runs: list[tuple[int, Path]] = []
    for run_dir in sorted(base.iterdir()):
        if not run_dir.is_dir():
            continue
        manifest_path = run_dir / "manifest.json"
        summary_path = run_dir / "experiment_design_summary.json"
        if not (manifest_path.is_file() and summary_path.is_file()):
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        no_orders = int(manifest.get("manipulative_order_count", -1)) == 0
        no_participants = int(summary.get("injected_participant_count", -1)) == 0
        if no_orders and no_participants:
            n_trades = int(manifest.get("counts", {}).get("trades", 0))
            runs.append((n_trades, run_dir))
    runs = sorted(runs, key=lambda item: (item[0], item[1].name))
    limit = int(os.environ.get("MSA_E3_BENIGN_LIMIT", "6"))
    selected = [path for _, path in runs]
    if limit > 0:
        selected = selected[:limit]
    return selected


def list_ood_runs() -> list[Path]:
    base = OUT / "phase_g_test_ood"
    return sorted(d for d in base.iterdir()
                  if d.is_dir() and d.name.startswith("OOD_RUN"))


def final_checkpoint(state_dir: Path) -> Path:
    ckpts = sorted(state_dir.glob("day_*_checkpoint.pt"))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoint in {state_dir}")
    return ckpts[-1]


def load_model(variant: str, f_node: int, f_edge: int):
    import torch

    ckpt = final_checkpoint(VARIANTS[variant]["state_dir"])
    blob = torch.load(str(ckpt), map_location="cuda" if torch.cuda.is_available() else "cpu",
                      weights_only=False)
    cfg_d = blob["config"]
    cfg = GraphSAGEConfig(
        node_in_dim=int(cfg_d["node_in_dim"]),
        edge_in_dim=int(cfg_d["edge_in_dim"]),
        hidden_dims=tuple(cfg_d["hidden_dims"]),
        dropout=float(cfg_d["dropout"]),
        aggregator=str(cfg_d["aggregator"]),
        head_hidden=int(cfg_d["head_hidden"]),
        head_dropout=float(cfg_d["head_dropout"]),
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = EdgeGraphSAGEModel(cfg, seed=int(blob.get("seed", 42)),
                               device=device)
    model._build_module()
    model._module.load_state_dict(blob["state_dict"])
    model._module.eval()
    return model, ckpt, device


def graph_for_run(run_dir: Path, variant: str, *, force_family: str | None):
    if force_family is None and run_dir.parent.name == "phase_g_test_ood":
        cache_dir = OUT / (
            "_phase_g_test_graph_cache_aug"
            if variant == "v4" else "_phase_g_test_graph_cache"
        )
        cache_path = cache_dir / f"{run_dir.name}.pkl"
        if cache_path.is_file():
            with cache_path.open("rb") as fh:
                return pickle.load(fh)

    if force_family == "benign" and run_dir.name.startswith("E3_BENIGN_RUN"):
        cache_dir = OUT / (
            "_e3_benign_final_graph_cache_aug"
            if variant == "v4" else "_e3_benign_final_graph_cache"
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{run_dir.name}.pkl"
        if cache_path.is_file():
            with cache_path.open("rb") as fh:
                return pickle.load(fh)
        run = load_run_csv(run_dir, force_family=force_family)
        g = build_graph_arrays(
            run,
            sparsification="knn",
            k=12,
            node_feature_names=VARIANTS[variant]["node_features"],
        )
        g.metadata["family"] = force_family
        with cache_path.open("wb") as fh:
            pickle.dump(g, fh)
        return g

    run = load_run_csv(run_dir, force_family=force_family)
    g = build_graph_arrays(
        run,
        sparsification="knn",
        k=12,
        node_feature_names=VARIANTS[variant]["node_features"],
    )
    if force_family is not None:
        g.metadata["family"] = force_family
    return g


def score_runs(variant: str, run_dirs: list[Path], *,
               force_family: str | None = None) -> pd.DataFrame:
    graphs = build_graphs(variant, run_dirs, force_family=force_family)
    if not graphs:
        return pd.DataFrame()

    model, ckpt, device = load_model(
        variant, graphs[0].x.shape[1], graphs[0].edge_attr.shape[1]
    )
    probs = [model.predict_proba(g) for g in graphs]
    edge_frame = _graphs_to_edge_frame(graphs, probs)
    if force_family is not None and not edge_frame.empty:
        edge_frame["run_family"] = force_family
    traders = project_edge_probs_to_traders(edge_frame, edge_threshold=0.5)
    truths = trader_truth_frame(run_dirs, force_family=force_family)
    traders["trader_id"] = traders["trader_id"].astype(str)
    traders = traders.drop(columns=["label_core"], errors="ignore").merge(
        truths, on=["run_id", "trader_id"], how="left",
    )
    traders["label_core"] = traders["label_core"].fillna(0).astype(int)
    group_cols = [
        "run_id", "run_name", "run_family", "trader_id", "label_core",
    ]
    traders = (
        traders.groupby(group_cols, as_index=False)
        .agg(
            max_edge_prob=("max_edge_prob", "max"),
            mean_edge_prob=("mean_edge_prob", "mean"),
            top3_edge_prob=("top3_edge_prob", "max"),
            trader_score=("trader_score", "max"),
            positive_incident_edges=("positive_incident_edges", "sum"),
            incident_edges=("incident_edges", "sum"),
        )
    )
    traders["variant"] = variant
    traders["checkpoint"] = ckpt.name
    traders["device"] = device
    return traders


def _graph_worker(args):
    variant, run_dir_s, force_family = args
    run_dir = Path(run_dir_s)
    g = graph_for_run(run_dir, variant, force_family=force_family)
    return run_dir.name, g


def build_graphs(variant: str, run_dirs: list[Path], *,
                 force_family: str | None = None):
    workers = int(os.environ.get("MSA_E3_GRAPH_WORKERS", "4"))
    use_parallel = (
        force_family == "benign"
        and run_dirs
        and run_dirs[0].name.startswith("E3_BENIGN_RUN")
        and workers > 1
    )
    if not use_parallel:
        graphs = []
        for idx, run_dir in enumerate(run_dirs, 1):
            g = graph_for_run(run_dir, variant, force_family=force_family)
            if g.num_edges == 0:
                continue
            graphs.append(g)
            if idx == 1 or idx % 10 == 0 or idx == len(run_dirs):
                print(
                    f"  {variant} graph {idx}/{len(run_dirs)} "
                    f"{run_dir.name} edges={g.num_edges}",
                    flush=True,
                )
        return graphs

    by_name = {}
    print(
        f"  {variant} final benign graph build with {workers} workers",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_graph_worker, (variant, str(run_dir), force_family))
            for run_dir in run_dirs
        ]
        for idx, future in enumerate(as_completed(futures), 1):
            name, graph = future.result()
            if graph.num_edges > 0:
                by_name[name] = graph
            if idx == 1 or idx % 5 == 0 or idx == len(futures):
                print(
                    f"  {variant} final benign graphs {idx}/{len(futures)} "
                    f"latest={name} edges={graph.num_edges}",
                    flush=True,
                )
    return [by_name[p.name] for p in run_dirs if p.name in by_name]


def trader_truth_frame(run_dirs: list[Path], *,
                       force_family: str | None = None) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for run_dir in run_dirs:
        orders = read_csv(run_dir, "orders")
        if orders.empty or "trader_id" not in orders.columns:
            continue
        orders["trader_id"] = orders["trader_id"].astype(str)
        if "is_manipulative" not in orders.columns:
            orders["is_manipulative"] = False
        labels = (
            orders.groupby("trader_id")["is_manipulative"]
            .apply(lambda s: s.astype(str).str.lower().eq("true").any())
            .astype(int)
            .reset_index()
            .rename(columns={"is_manipulative": "label_core"})
        )
        labels["run_id"] = run_dir.name
        rows.append(labels[["run_id", "trader_id", "label_core"]])
    if not rows:
        return pd.DataFrame(columns=["run_id", "trader_id", "label_core"])
    truth = pd.concat(rows, ignore_index=True)
    if force_family == "benign":
        truth["label_core"] = 0
    return truth


def threshold_from_ood(scores: pd.DataFrame, precision_floor: float) -> dict:
    truth = scores["label_core"].astype(int).to_numpy()
    vals = scores["trader_score"].astype(float).to_numpy()
    best = None
    for threshold in np.linspace(0.01, 0.99, 99):
        pred = vals >= threshold
        tp = int(((pred == 1) & (truth == 1)).sum())
        fp = int(((pred == 1) & (truth == 0)).sum())
        fn = int(((pred == 0) & (truth == 1)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        if precision >= precision_floor:
            cand = {
                "threshold": round(float(threshold), 4),
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
            if best is None or (cand["recall"], -cand["threshold"]) > (
                best["recall"], -best["threshold"]
            ):
                best = cand
    return best or {
        "threshold": None,
        "precision": None,
        "recall": 0.0,
        "tp": 0,
        "fp": 0,
        "fn": int(truth.sum()),
    }


def locked_threshold(variant: str) -> float:
    path = VARIANTS[variant]["eval_json"]
    blob = json.loads(path.read_text(encoding="utf-8"))
    return float(blob["metrics"]["cv_threshold"])


def benign_fpr(scores: pd.DataFrame, threshold: float | None) -> dict:
    n = int(len(scores))
    if threshold is None:
        return {
            "threshold": None,
            "benign_traders_scored": n,
            "false_positives": None,
            "fpr": None,
            "fpr_ci95_low": None,
            "fpr_ci95_high": None,
            "alert_rate": None,
        }
    pred = scores["trader_score"].astype(float).to_numpy() >= float(threshold)
    fp = int(pred.sum())
    ci_low, ci_high = wilson_ci(fp, n)
    return {
        "threshold": round(float(threshold), 4),
        "benign_traders_scored": n,
        "false_positives": fp,
        "fpr": round(fp / max(n, 1), 6),
        "fpr_ci95_low": round(ci_low, 6),
        "fpr_ci95_high": round(ci_high, 6),
        "alert_rate": round(fp / max(n, 1), 6),
    }


def wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    phat = successes / n
    denom = 1.0 + (z * z / n)
    centre = phat + (z * z / (2.0 * n))
    margin = z * ((phat * (1.0 - phat) / n + z * z / (4.0 * n * n)) ** 0.5)
    return max(0.0, (centre - margin) / denom), min(1.0, (centre + margin) / denom)


def write_report(payload: dict) -> None:
    is_final = payload["manifest"]["cohort_type"] == "pre_registered_e3_benign_final"
    lines = [
        "# Workstream E3 - benign-only FPR final" if is_final
        else "# Workstream E3 - benign-only FPR pilot",
        "",
        (
            "Status: final result from the pre-registered E3 benign cohort."
            if is_final
            else "Status: pilot result from existing no-manipulation UI runs."
        ),
        (
            "This is the intended final benign-only FPR denominator for E3."
            if is_final
            else "This is useful evidence, but it does not replace the final"
        ),
        (
            "The cohort was generated before scoring from PREREGISTRATION.json."
            if is_final
            else "pre-registered 50-run Phase-G benign cohort requested by the audit."
        ),
        "",
        "## Cohort",
        "",
        f"- Benign runs scored: {payload['manifest']['n_runs']}.",
        f"- Benign traders scored by v1: {payload['reports']['v1']['benign_traders_scored']}.",
        f"- Benign traders scored by v4: {payload['reports']['v4']['benign_traders_scored']}.",
        (
            "- Selection rule: all synthesized `E3_BENIGN_RUN*` directories from the pre-registered final cohort."
            if is_final
            else "- Selection rule: lightest existing benign UI runs first."
        ),
        (
            "- Re-running the scorer uses all synthesized final runs and cached graphs."
            if is_final
            else "- To score every existing benign UI run, rerun with `MSA_E3_BENIGN_LIMIT=0`."
        ),
        "",
        "## FPR Results",
        "",
        "| Variant | Threshold policy | Threshold | False positives | Benign traders | FPR | 95% CI |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for variant, report in payload["reports"].items():
        for policy, row in report["threshold_policies"].items():
            lines.append(
                f"| {variant} | {policy} | "
                f"{row['threshold'] if row['threshold'] is not None else 'n/a'} | "
                f"{row['false_positives'] if row['false_positives'] is not None else 'n/a'} | "
                f"{row['benign_traders_scored']} | "
                f"{row['fpr'] if row['fpr'] is not None else 'n/a'} | "
                f"{format_ci(row)} |"
            )
    lines += [
        "",
        "## Threshold Calibration",
        "",
        "| Variant | OOD P99 threshold | OOD precision | OOD recall |",
        "|---|---:|---:|---:|",
    ]
    for variant, report in payload["reports"].items():
        p99 = report["ood_precision_thresholds"]["p99"]
        lines.append(
            f"| {variant} | "
            f"{p99['threshold'] if p99['threshold'] is not None else 'n/a'} | "
            f"{p99['precision'] if p99['precision'] is not None else 'n/a'} | "
            f"{p99['recall']} |"
        )
    lines += [
        "",
        "## Submission Use",
        "",
        (
            "- Safe to cite as the final E3 benign-only FPR measurement."
            if is_final
            else "- Safe to cite internally as an E3 pilot."
        ),
        (
            "- Keep PREREGISTRATION.json, SYNTHESIS_STATUS.json, and this report together."
            if is_final
            else "- Do not use as the final submission FPR number unless the authors accept the pilot denominator"
        ),
        (
            "- Remaining reviewer judgement: whether thresholds should be locked, OOD-P95, or OOD-P99."
            if is_final
            else "  existing UI benign runs as representative."
        ),
        (
            ""
            if is_final
            else "- Preferred next step: generate a matched 50-run benign Phase-G cohort"
        ),
        (
            ""
            if is_final
            else "  and rerun this scorer on that directory."
        ),
        "",
    ]
    (WORK / "e3_fpr_report.md").write_text("\n".join(lines), encoding="utf-8")


def format_ci(row: dict) -> str:
    if row.get("fpr_ci95_low") is None:
        return "n/a"
    return f"[{row['fpr_ci95_low']}, {row['fpr_ci95_high']}]"


def main() -> int:
    t0 = time.perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    benign_runs = list_benign_runs()
    ood_runs = list_ood_runs()
    if not benign_runs:
        print("No benign runs found", file=sys.stderr)
        return 2
    print(f"benign runs={len(benign_runs)} OOD runs={len(ood_runs)}", flush=True)

    cohort_type = (
        "pre_registered_e3_benign_final"
        if benign_runs[0].name.startswith("E3_BENIGN_RUN")
        else "existing_ui_no_manipulation_runs"
    )
    limitation = (
        "Final pre-registered E3 benign cohort; keep PREREGISTRATION.json "
        "and SYNTHESIS_STATUS.json with this report."
        if cohort_type == "pre_registered_e3_benign_final"
        else (
            "Existing UI runs are not a pre-registered matched Phase-G "
            "benign cohort; use as pilot evidence."
        )
    )
    manifest = {
        "schema_version": "1",
        "cohort_type": cohort_type,
        "n_runs": len(benign_runs),
        "runs": [p.name for p in benign_runs],
        "selection_rule": (
            "Final pre-registered E3 benign runs if MSA_E3_BENIGN_DIR "
            "points to a synthesized cohort; otherwise benign UI candidates "
            "sorted by trade count with MSA_E3_BENIGN_LIMIT."
        ),
        "all_runs_instruction": (
            "For UI-pilot fallback set MSA_E3_BENIGN_LIMIT=0 to score all "
            "existing benign UI runs. Final cohort scoring always uses all "
            "synthesized E3_BENIGN_RUN* directories in MSA_E3_BENIGN_DIR."
        ),
        "limitation": limitation,
    }
    (WORK / "e3_benign_cohort_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    reports = {}
    for variant in VARIANTS:
        ts = time.perf_counter()
        print(f"scoring {variant} on OOD for threshold calibration", flush=True)
        ood_scores = score_runs(variant, ood_runs)
        print(f"scoring {variant} on benign cohort", flush=True)
        benign_scores = score_runs(variant, benign_runs, force_family="benign")
        p99 = threshold_from_ood(ood_scores, 0.99)
        p95 = threshold_from_ood(ood_scores, 0.95)
        locked = locked_threshold(variant)
        policies = {
            "locked_cv_threshold": benign_fpr(benign_scores, locked),
            "ood_p95_precision_threshold": benign_fpr(benign_scores, p95["threshold"]),
            "ood_p99_precision_threshold": benign_fpr(benign_scores, p99["threshold"]),
            "fixed_0.50": benign_fpr(benign_scores, 0.5),
        }
        reports[variant] = {
            "checkpoint": (
                str(final_checkpoint(VARIANTS[variant]["state_dir"]).relative_to(OUT))
            ),
            "ood_traders_scored": int(len(ood_scores)),
            "benign_traders_scored": int(len(benign_scores)),
            "ood_precision_thresholds": {
                "p95": p95,
                "p99": p99,
            },
            "threshold_policies": policies,
            "runtime_seconds": round(time.perf_counter() - ts, 3),
        }
        print(
            f"{variant}: benign traders={len(benign_scores)} "
            f"locked_fpr={policies['locked_cv_threshold']['fpr']} "
            f"p99_fpr={policies['ood_p99_precision_threshold']['fpr']}",
            flush=True,
        )

    import torch
    payload = {
        "schema_version": "1",
        "workstream": "E3",
        "status": (
            "final pre-registered benign cohort scored"
            if manifest["cohort_type"] == "pre_registered_e3_benign_final"
            else "pilot from existing benign UI runs; final generated benign cohort remains recommended"
        ),
        "manifest": manifest,
        "reports": reports,
        "environment": {
            "git_commit": git_commit(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "wall_time_seconds": round(time.perf_counter() - t0, 3),
    }
    (WORK / "e3_fpr_report.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    write_report(payload)
    print(f"saved {WORK / 'e3_fpr_report.json'}")
    print(f"saved {WORK / 'e3_fpr_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
