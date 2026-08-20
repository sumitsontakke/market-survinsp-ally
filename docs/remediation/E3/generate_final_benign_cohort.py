"""Pre-register the final 50-run Phase-G benign cohort for E3.

This writes configs only. Synthesis is handled by
``synthesize_final_benign_cohort.py`` so the pre-registration exists before
any data are generated.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


SESSION_MINUTES = 120
DEFAULT_BASE_SEED = 20260517
BENIGN_SEED_OFFSET = 3_000_000_000


def build_instruments(instrument_count: int) -> list[dict[str, Any]]:
    return [
        {
            "symbol": f"INST_{idx + 1}",
            "asset_class": "equity",
            "tick_size": 0.01,
            "lot_size": 1,
            "price_band": [95.0 + idx * 3, 105.0 + idx * 3],
        }
        for idx in range(instrument_count)
    ]


def simulator_base(seed: int, n_traders: int,
                   session_duration_minutes: int) -> dict[str, Any]:
    open_ts = datetime.fromisoformat("2026-03-21T09:30:00")
    close_ts = open_ts + timedelta(minutes=session_duration_minutes)
    return {
        "schema_version": "0.1.0",
        "generator_version": "0.4.0-phase-g-e3-benign-final",
        "seed": int(seed),
        "session": {
            "trade_date": open_ts.date().isoformat(),
            "open_time": open_ts.time().isoformat(),
            "close_time": close_ts.time().isoformat(),
            "timezone": "UTC",
        },
        "brokers": {"count": max(8, n_traders // 25)},
        "beneficial_owners": {"count": int(n_traders)},
        "accounts": {"per_owner_min": 1, "per_owner_max": 1},
        "traders": {
            "profiles": {
                "retail_random": 0.40,
                "momentum": 0.15,
                "mean_reversion": 0.15,
                "institutional_slicer": 0.10,
                "liquidity_provider": 0.20,
            },
        },
        "instruments": build_instruments(1),
        "simulation": {
            "steps": max(session_duration_minutes, 20),
            "passive_order_probability": 0.35,
            "aggressive_order_probability": 0.45,
            "cancel_probability": 0.0,
            "base_order_size": 25,
            "max_order_size": 120,
        },
        "output": {"format": "csv"},
        "scenarios": [],
    }


def build_run_config(run_idx: int, seed: int, n_traders: int) -> dict[str, Any]:
    cfg = simulator_base(seed, n_traders, SESSION_MINUTES)
    cfg["run_name"] = f"E3_BENIGN_RUN{run_idx:03d}_benign_s{seed}"
    cfg["phase"] = "E3_BENIGN_FINAL"
    cfg["run_idx"] = run_idx
    cfg["target_manip_ratio"] = 0.0
    cfg["n_manip_total_target"] = 0
    cfg["_meta"] = {
        "pre_registered": True,
        "benign_only": True,
        "source_workstream": "E3",
        "audit_gate": "false_positive_rate",
    }
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path,
                        default=Path("outputs/e3_benign_final"))
    parser.add_argument("--n-runs", type=int, default=50)
    parser.add_argument("--n-traders", type=int, default=1500)
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.base_seed + BENIGN_SEED_OFFSET)
    seeds = []
    for run_idx in range(args.n_runs):
        seed = args.base_seed + BENIGN_SEED_OFFSET + rng.randint(1, 999_999_999)
        seeds.append(seed)
        cfg = build_run_config(run_idx, seed, args.n_traders)
        run_dir = args.out_root / cfg["run_name"]
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "scenario_config.json").write_text(
            json.dumps(cfg, indent=2), encoding="utf-8",
        )

    prereg = {
        "schema_version": "1",
        "phase": "E3_BENIGN_FINAL",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "pre_registered_configs_written_before_synthesis",
        "out_root": str(args.out_root),
        "n_runs": args.n_runs,
        "n_traders": args.n_traders,
        "base_seed": args.base_seed,
        "benign_seed_offset": BENIGN_SEED_OFFSET,
        "seed_rule": (
            "seed = base_seed + 3e9 + Random(base_seed + 3e9).randint(1, 999999999)"
        ),
        "seeds": seeds,
        "family": "benign",
        "scenarios": [],
        "session_minutes": SESSION_MINUTES,
        "matched_to": "Phase-G OOD session/trader/profile/simulation envelope",
        "disjoint_from": {
            "phase_g_training": "training seeds use base_seed * 1000 + day/run ranges",
            "phase_g_ood": "OOD seeds use base_seed + 1e9 + random offset",
        },
        "intended_use": (
            "Final benign-only FPR denominator for IDA submission audit remediation."
        ),
    }
    (args.out_root / "PREREGISTRATION.json").write_text(
        json.dumps(prereg, indent=2), encoding="utf-8",
    )
    print(f"pre-registered {args.n_runs} benign configs at {args.out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
