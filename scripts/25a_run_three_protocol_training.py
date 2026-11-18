#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 25A — Complete Stable PhysChem V3 training for all three split protocols.

Protocols
---------
1) row_stratified
2) mutation_grouped
3) canonical_grouped

For every protocol and every model seed:
A. train/reuse the paired D2Deep V2 baseline checkpoint;
B. train/reuse PhysChem V3A using the SAME protocol / split seed / model seed.

Important
---------
- split_seed is fixed at 42 by default;
- model seeds default to 42 43 44 45 46;
- existing complete outputs are skipped automatically;
- Stable PhysChem deployment strength=0.2 is NOT tuned here.
  Step 23C still learns the V3A direction; Step 25B evaluates the frozen
  Stable PhysChem correction at strength=0.2.

Run
---
python scripts/25a_run_three_protocol_training.py

Optional:
python scripts/25a_run_three_protocol_training.py \
    --protocols row_stratified canonical_grouped

Use --force only if you deliberately want to overwrite/retrain completed runs.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ALL_PROTOCOLS = [
    "row_stratified",
    "mutation_grouped",
    "canonical_grouped",
]


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    p.add_argument(
        "--protocols",
        nargs="+",
        choices=ALL_PROTOCOLS,
        default=ALL_PROTOCOLS,
    )
    p.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44, 45, 46],
    )
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--force", action="store_true")

    return p.parse_args()


def run_command(cmd, cwd):
    print()
    print("=" * 120)
    print("RUN:")
    print(" ".join(str(x) for x in cmd))
    print("=" * 120)

    subprocess.run(
        [str(x) for x in cmd],
        cwd=str(cwd),
        check=True,
    )


def baseline_complete(root: Path, tag: str):
    out = (
        root
        / "outputs"
        / "training_v2"
        / "original_d2deep"
        / tag
    )
    return (
        (out / "best_model.pt").exists()
        and (out / "validation_predictions.csv").exists()
        and (out / "metrics.json").exists()
    )


def physchem_complete(root: Path, tag: str):
    out = (
        root
        / "outputs"
        / "training_v3"
        / "physchem_linear_residual"
        / tag
    )
    return (
        (out / "best_model.pt").exists()
        and (out / "validation_predictions.csv").exists()
        and (out / "physicochemical_scaler.json").exists()
    )


def main():
    args = parse_args()
    root = args.project_root.resolve()
    scripts = root / "scripts"

    baseline_script = scripts / "17a_train_original_d2deep_v2.py"
    physchem_script = scripts / "23c_train_physchem_linear_residual_v3.py"

    for p in [baseline_script, physchem_script]:
        if not p.exists():
            raise FileNotFoundError(p)

    python = sys.executable

    planned = []

    for protocol in args.protocols:
        for model_seed in args.model_seeds:
            tag = (
                f"{protocol}"
                f"_split{args.split_seed}"
                f"_model{model_seed}"
            )

            planned.append(tag)

            # ------------------------------------------------------
            # A. Paired D2Deep baseline
            # ------------------------------------------------------
            if args.force or not baseline_complete(root, tag):
                run_command(
                    [
                        python,
                        baseline_script,
                        "--protocol", protocol,
                        "--split-seed", args.split_seed,
                        "--model-seed", model_seed,
                    ],
                    root,
                )
            else:
                print(
                    f"[SKIP] D2Deep baseline already complete: {tag}"
                )

            # ------------------------------------------------------
            # B. PhysChem V3A
            # ------------------------------------------------------
            if args.force or not physchem_complete(root, tag):
                run_command(
                    [
                        python,
                        physchem_script,
                        "--protocol", protocol,
                        "--split-seed", args.split_seed,
                        "--model-seed", model_seed,
                    ],
                    root,
                )
            else:
                print(
                    f"[SKIP] PhysChem V3A already complete: {tag}"
                )

    # --------------------------------------------------------------
    # Final completeness check
    # --------------------------------------------------------------
    missing = []

    for tag in planned:
        if not baseline_complete(root, tag):
            missing.append(("D2Deep", tag))
        if not physchem_complete(root, tag):
            missing.append(("PhysChem", tag))

    print()
    print("=" * 120)
    print("STEP 25A — COMPLETENESS CHECK")
    print("=" * 120)

    if missing:
        print("Missing/incomplete runs:")
        for kind, tag in missing:
            print(f"  {kind:10s} {tag}")
        raise RuntimeError(
            f"{len(missing)} run(s) are incomplete."
        )

    print(
        f"All requested runs complete: "
        f"{len(args.protocols)} protocols × {len(args.model_seeds)} model seeds"
    )
    print()
    print("NEXT:")
    print("  python scripts/25b_aggregate_three_protocol_results.py")
    print("=" * 120)


if __name__ == "__main__":
    main()
