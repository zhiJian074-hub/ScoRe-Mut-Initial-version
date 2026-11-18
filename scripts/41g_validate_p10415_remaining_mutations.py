#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41G

Reuse the validated Stage-41F pipeline to reproduce the two
remaining P10415 gold-standard mutations:

    P10415_T7S
    P10415_A43T

The expensive P10415 MSA ProtT5 representation has already been
cached, so only mutant ProtT5 + GMM needs to be recomputed.
"""

import os
import sys
import importlib.util
from pathlib import Path


# Must be set before sklearn / NumPy are imported by Stage 41F.
os.environ["OMP_NUM_THREADS"] = "1"


SCRIPT_41F = Path(
    "scripts/41f_reproduce_p10415_g33r_d2deep_feature.py"
)


def load_stage41f():

    spec = importlib.util.spec_from_file_location(
        "stage41f",
        SCRIPT_41F,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot load {SCRIPT_41F}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


def run_mutation(
    module,
    aa_orig,
    position,
    aa_targ,
):

    mutation_key = (
        f"P10415_"
        f"{aa_orig}"
        f"{position}"
        f"{aa_targ}"
    )

    print()
    print("#" * 110)
    print(
        f"STAGE 41G — {mutation_key}"
    )
    print("#" * 110)

    # Update Stage-41F globals.
    module.UNIPROT = "P10415"

    module.AA_ORIG = aa_orig
    module.POSITION = position
    module.AA_TARG = aa_targ

    module.MUTATION_KEY = mutation_key

    # All other paths remain the same because
    # all mutations share the same P10415 MSA cache.
    module.main()


def main():

    if not SCRIPT_41F.exists():
        raise FileNotFoundError(
            SCRIPT_41F
        )

    stage41f = load_stage41f()

    mutations = [
        ("T", 7, "S"),
        ("A", 43, "T"),
    ]

    for aa_orig, position, aa_targ in mutations:

        run_mutation(
            stage41f,
            aa_orig,
            position,
            aa_targ,
        )

    print()
    print("=" * 110)
    print(
        "STAGE 41G — P10415 REMAINING MUTATIONS COMPLETE"
    )
    print("=" * 110)


if __name__ == "__main__":
    main()