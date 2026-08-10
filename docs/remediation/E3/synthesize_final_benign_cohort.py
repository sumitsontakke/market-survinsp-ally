"""Synthesize the pre-registered final E3 benign cohort.

Resumable: runs with an existing ``orders.csv`` are skipped.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: list[str]) -> int:
    print(f"$ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    return subprocess.call(cmd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-root", type=Path,
                        default=Path("outputs/e3_benign_final"))
    parser.add_argument("--limit-runs", type=int, default=0,
                        help="Optional smoke/pilot limit. 0 means all runs.")
    args = parser.parse_args()

    prereg_path = args.cohort_root / "PREREGISTRATION.json"
    if not prereg_path.is_file():
        print(f"missing pre-registration: {prereg_path}", file=sys.stderr)
        return 2
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    expected = int(prereg["n_runs"])

    run_dirs = sorted(d for d in args.cohort_root.iterdir()
                      if d.is_dir() and d.name.startswith("E3_BENIGN_RUN"))
    if args.limit_runs > 0:
        run_dirs = run_dirs[:args.limit_runs]
    if not run_dirs:
        print(f"no run dirs under {args.cohort_root}", file=sys.stderr)
        return 3

    print(
        f"synthesizing {len(run_dirs)} of {expected} pre-registered benign runs",
        flush=True,
    )
    t0 = time.perf_counter()
    done = 0
    failed: list[str] = []
    for idx, run_dir in enumerate(run_dirs, 1):
        if (run_dir / "orders.csv").is_file():
            done += 1
            if idx == 1 or idx % 5 == 0 or idx == len(run_dirs):
                print(f"  [{idx}/{len(run_dirs)}] {run_dir.name} cached", flush=True)
            continue
        cfg = run_dir / "scenario_config.json"
        ts = time.perf_counter()
        print(f"  [{idx}/{len(run_dirs)}] synthesizing {run_dir.name}", flush=True)
        rc = run([
            sys.executable,
            "-m",
            "synthetic_market_sim.wrappers.run_generic",
            "--config",
            str(cfg),
            "--output-dir",
            str(run_dir),
        ])
        if rc != 0:
            failed.append(run_dir.name)
            continue
        done += 1
        print(f"      ok in {time.perf_counter() - ts:.1f}s", flush=True)

    status = {
        "schema_version": "1",
        "cohort_root": str(args.cohort_root),
        "expected_runs": expected,
        "selected_runs": len(run_dirs),
        "completed_selected_runs": done,
        "failed_runs": failed,
        "complete_for_selected": done == len(run_dirs) and not failed,
        "complete_for_full_preregistration": (
            len(list(args.cohort_root.glob("E3_BENIGN_RUN*/orders.csv"))) == expected
        ),
        "wall_time_seconds": round(time.perf_counter() - t0, 3),
    }
    (args.cohort_root / "SYNTHESIS_STATUS.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8",
    )
    if failed:
        print(f"failed runs: {failed}", file=sys.stderr)
        return 1
    print(json.dumps(status, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
