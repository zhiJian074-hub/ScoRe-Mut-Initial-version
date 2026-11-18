#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41P
Build row-aligned raw PhysChem15 features for the 3603
D2Deep-compatible DRGN mutations.

Important
---------
This script does NOT standardize the physicochemical features.

The raw 15D block is generated using the exact same physicochemical
property table used by the BioD2Deep training pipeline.

At downstream inference time, each BioD2Deep checkpoint must reuse
the StandardScaler fitted on its own training split.

Inputs
------
1)
data/features/d2deep/external/drgn_reproduced/
    drgn_d2deep_reproduced_2200.npz

2)
data/features/d2deep/external/drgn_reproduced/
    drgn_d2deep_reproduced_feature_index.csv

3)
data/raw/d2deep/DRGN_testset.csv

4)
scripts/01_build_physicochemical.py

Outputs
-------
data/features/biod2deep/external/drgn/

    drgn_physchem15_raw.npz
        X_phys_raw : float32 [3603, 15]
        y          : int64   [3603]
        row_ids    : int64   [3603]

    drgn_biod2deep_base_master.csv
    drgn_physchem15_qc.csv
    drgn_physchem15_summary.json
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

D2DEEP_NPZ = (
    PROJECT_ROOT
    / "data/features/d2deep/external/drgn_reproduced"
    / "drgn_d2deep_reproduced_2200.npz"
)

D2DEEP_INDEX = (
    PROJECT_ROOT
    / "data/features/d2deep/external/drgn_reproduced"
    / "drgn_d2deep_reproduced_feature_index.csv"
)

RAW_DRGN = (
    PROJECT_ROOT
    / "data/raw/d2deep/DRGN_testset.csv"
)

# ============================================================
# PhysChem source discovery
# ============================================================

PHYSCHEM_CANDIDATES = [
    # Preferred: BioD2Deep project PhysChem builder
    PROJECT_ROOT
    / "scripts"
    / "data"
    / "01_build_physicochemical.py",

    # Fallback candidates
    PROJECT_ROOT
    / "scripts"
    / "01_build_physicochemical.py",

    PROJECT_ROOT
    / "scripts"
    / "physicochemical.py",

    PROJECT_ROOT
    / "physicochemical.py",

    PROJECT_ROOT
    / "src"
    / "data"
    / "physicochemical.py",

    # Original upstream ProSiteHunter implementation:
    # use only as a last-resort source
    PROJECT_ROOT
    / "data"
    / "raw"
    / "physicochemical"
    / "ProSiteHunter"
    / "version1"
    / "physicochemical.py",
]


def find_physchem_module():

    existing = [
        p
        for p in PHYSCHEM_CANDIDATES
        if p.exists()
    ]

    if len(existing) == 0:

        searched = "\n".join(
            f"  - {p}"
            for p in PHYSCHEM_CANDIDATES
        )

        raise FileNotFoundError(
            "Cannot locate the existing "
            "BioD2Deep physicochemical source.\n"
            "Searched:\n"
            f"{searched}"
        )

    # If several copies exist, prefer the first one in the
    # explicitly defined priority order above.
    selected = existing[0]

    print(
        "PhysChem source:",
        selected
    )

    if len(existing) > 1:

        print(
            "Other candidate copies:"
        )

        for p in existing[1:]:

            print(
                "  ",
                p
            )

    return selected


PHYSCHEM_MODULE = (
    find_physchem_module()
)

OUTDIR = (
    PROJECT_ROOT
    / "data/features/biod2deep/external/drgn"
)


# ============================================================
# Load the exact training-time PhysChem definition
# ============================================================

def load_physchem_definition(path: Path):

    expected_properties = [
        "steric_parameter",
        "polarizability",
        "volume",
        "hydrophobicity",
        "isoelectric_pt",
    ]

    expected_aa = set(
        "ARNDCQEGHILKMFPSTWYV"
    )

    three_to_one = {
        "ALA": "A",
        "ARG": "R",
        "ASN": "N",
        "ASP": "D",
        "CYS": "C",
        "GLN": "Q",
        "GLU": "E",
        "GLY": "G",
        "HIS": "H",
        "ILE": "I",
        "LEU": "L",
        "LYS": "K",
        "MET": "M",
        "PHE": "F",
        "PRO": "P",
        "SER": "S",
        "THR": "T",
        "TRP": "W",
        "TYR": "Y",
        "VAL": "V",
    }

    # ========================================================
    # First try: reuse table directly from our BioD2Deep module
    # ========================================================

    if path.exists():

        spec = importlib.util.spec_from_file_location(
            "biod2deep_physchem_source",
            path,
        )

        if (
            spec is not None
            and spec.loader is not None
        ):

            module = (
                importlib.util.module_from_spec(
                    spec
                )
            )

            spec.loader.exec_module(
                module
            )

            # Support different historical variable names.
            table = None

            for name in [
                "PROSITEHUNTER_PHYSCHEM",
                "PHYSICOCHEMICAL_PROPERTIES",
                "PHYSCHEM_TABLE",
                "AA_PROPERTIES",
            ]:

                candidate = getattr(
                    module,
                    name,
                    None,
                )

                if isinstance(
                    candidate,
                    dict,
                ):

                    table = candidate
                    print(
                        "PhysChem table loaded "
                        f"from module variable: {name}"
                    )
                    break

            if table is not None:

                normalized = {}

                for aa, values in table.items():

                    aa = str(
                        aa
                    ).strip().upper()

                    if aa in three_to_one:

                        aa = (
                            three_to_one[
                                aa
                            ]
                        )

                    if aa not in expected_aa:

                        continue

                    normalized[
                        aa
                    ] = {
                        prop: float(
                            values[
                                prop
                            ]
                        )
                        for prop
                        in expected_properties
                    }

                if (
                    set(
                        normalized.keys()
                    )
                    == expected_aa
                ):

                    return (
                        expected_properties,
                        normalized,
                    )

    # ========================================================
    # Second try:
    # load the original ProSiteHunter Meiler property CSV
    # ========================================================

    print(
        "Module-level property table not found."
    )

    print(
        "Searching for "
        "labeled_features_meiler2001new.csv ..."
    )

    search_roots = [
        PROJECT_ROOT
        / "data"
        / "raw"
        / "physicochemical"
        / "ProSiteHunter",

        PROJECT_ROOT,
    ]

    matches = []

    for root in search_roots:

        if not root.exists():
            continue

        matches.extend(
            root.rglob(
                "labeled_features_meiler2001new.csv"
            )
        )

    # Deduplicate resolved paths
    unique_matches = []

    seen = set()

    for p in matches:

        rp = p.resolve()

        if rp not in seen:

            seen.add(
                rp
            )

            unique_matches.append(
                rp
            )

    if len(
        unique_matches
    ) == 0:

        raise FileNotFoundError(
            "Could not find either a usable "
            "BioD2Deep PhysChem table or "
            "labeled_features_meiler2001new.csv."
        )

    # Prefer the ProSiteHunter raw source path.
    csv_path = sorted(
        unique_matches,
        key=lambda p: (
            0
            if "ProSiteHunter"
            in str(p)
            else 1,
            len(
                str(p)
            ),
        ),
    )[0]

    print(
        "PhysChem CSV source:",
        csv_path
    )

    df = pd.read_csv(
        csv_path
    )

    required = (
        {"residue"}
        | set(
            expected_properties
        )
    )

    missing = (
        required
        - set(
            df.columns
        )
    )

    if missing:

        raise RuntimeError(
            "PhysChem CSV missing columns: "
            f"{sorted(missing)}"
        )

    table = {}

    for _, row in df.iterrows():

        residue = str(
            row[
                "residue"
            ]
        ).strip().upper()

        if residue in three_to_one:

            aa = (
                three_to_one[
                    residue
                ]
            )

        elif (
            len(
                residue
            )
            == 1
            and residue
            in expected_aa
        ):

            aa = residue

        else:

            continue

        table[
            aa
        ] = {
            prop: float(
                row[
                    prop
                ]
            )
            for prop
            in expected_properties
        }

    missing_aa = (
        expected_aa
        - set(
            table.keys()
        )
    )

    if missing_aa:

        raise RuntimeError(
            "PhysChem table does not contain "
            "all 20 standard amino acids. "
            f"Missing: {sorted(missing_aa)}"
        )

    return (
        expected_properties,
        table,
    )

# ============================================================
# Helpers
# ============================================================

def build_mutation_key(row) -> str:

    return (
        f"{str(row['uniprot']).strip()}_"
        f"{str(row['AA_orig']).strip().upper()}"
        f"{int(row['position'])}"
        f"{str(row['AA_targ']).strip().upper()}"
    )


def validate_raw_mutation(
    raw_row,
):

    wt = str(
        raw_row[
            "WT_sequence"
        ]
    ).strip().upper()

    mut = str(
        raw_row[
            "mut_sequence"
        ]
    ).strip().upper()

    aa_orig = str(
        raw_row[
            "AA_orig"
        ]
    ).strip().upper()

    aa_targ = str(
        raw_row[
            "AA_targ"
        ]
    ).strip().upper()

    position = int(
        raw_row[
            "position"
        ]
    )

    if len(wt) != len(mut):
        raise RuntimeError(
            "WT/MUT sequence length mismatch."
        )

    if not (
        1 <= position <= len(wt)
    ):
        raise RuntimeError(
            f"Position {position} outside "
            f"protein length {len(wt)}."
        )

    if wt[
        position - 1
    ] != aa_orig:

        raise RuntimeError(
            f"WT coordinate mismatch: "
            f"{aa_orig}{position}, "
            f"sequence has "
            f"{wt[position - 1]}"
        )

    if mut[
        position - 1
    ] != aa_targ:

        raise RuntimeError(
            f"MUT coordinate mismatch: "
            f"{aa_targ}{position}, "
            f"sequence has "
            f"{mut[position - 1]}"
        )

    diff_positions = [
        i + 1
        for i, (a, b)
        in enumerate(
            zip(
                wt,
                mut,
            )
        )
        if a != b
    ]

    if diff_positions != [
        position
    ]:

        raise RuntimeError(
            f"Unexpected sequence differences: "
            f"{diff_positions}"
        )


def make_physchem_vector(
    aa_orig: str,
    aa_targ: str,
    property_names,
    table,
):

    aa_orig = aa_orig.strip().upper()
    aa_targ = aa_targ.strip().upper()

    if aa_orig not in table:
        raise RuntimeError(
            f"Unknown WT residue: {aa_orig}"
        )

    if aa_targ not in table:
        raise RuntimeError(
            f"Unknown mutant residue: {aa_targ}"
        )

    values = {}

    vector = []

    for prop in property_names:

        wt_value = float(
            table[
                aa_orig
            ][
                prop
            ]
        )

        mut_value = float(
            table[
                aa_targ
            ][
                prop
            ]
        )

        delta_value = (
            mut_value
            - wt_value
        )

        values[
            f"WT_{prop}"
        ] = wt_value

        values[
            f"MUT_{prop}"
        ] = mut_value

        values[
            f"DELTA_{prop}"
        ] = delta_value

        # IMPORTANT:
        # Exact feature order used by BioD2Deep training code:
        #
        # WT_property,
        # MUT_property,
        # DELTA_property
        #
        # then next property.
        vector.extend(
            [
                wt_value,
                mut_value,
                delta_value,
            ]
        )

    return (
        np.asarray(
            vector,
            dtype=np.float32,
        ),
        values,
    )


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 110)
    print(
        "STAGE 41P — BUILD DRGN RAW PHYSCHEM15"
    )
    print("=" * 110)

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path in [
        D2DEEP_NPZ,
        D2DEEP_INDEX,
        RAW_DRGN,
        PHYSCHEM_MODULE,
    ]:

        if not path.exists():
            raise FileNotFoundError(
                path
            )

    # --------------------------------------------------------
    # PhysChem source
    # --------------------------------------------------------

    (
        property_names,
        physchem_table,
    ) = load_physchem_definition(
        PHYSCHEM_MODULE
    )

    phys_columns = []

    for prop in property_names:

        phys_columns.extend(
            [
                f"WT_{prop}",
                f"MUT_{prop}",
                f"DELTA_{prop}",
            ]
        )

    print()
    print("[1/5] PHYSCHEM DEFINITION")

    print(
        "Properties:",
        property_names
    )

    print(
        "PhysChem dimension:",
        len(
            phys_columns
        )
    )

    if len(
        phys_columns
    ) != 15:

        raise RuntimeError(
            "Expected PhysChem15."
        )

    # --------------------------------------------------------
    # D2Deep backbone alignment
    # --------------------------------------------------------

    print()
    print("[2/5] D2DEEP BACKBONE ALIGNMENT")

    d2d = np.load(
        D2DEEP_NPZ
    )

    X_d2d = (
        d2d[
            "X"
        ]
    )

    y_d2d = (
        d2d[
            "y"
        ].astype(
            np.int64
        )
    )

    row_ids = (
        d2d[
            "row_ids"
        ].astype(
            np.int64
        )
    )

    feature_index = pd.read_csv(
        D2DEEP_INDEX
    ).reset_index(
        drop=True
    )

    raw = pd.read_csv(
        RAW_DRGN
    ).reset_index(
        drop=True
    )

    n = len(
        feature_index
    )

    print(
        "D2Deep X:",
        X_d2d.shape
    )

    print(
        "Index rows:",
        n
    )

    if X_d2d.shape != (
        3603,
        2200,
    ):

        raise RuntimeError(
            f"Expected D2Deep X=(3603,2200), "
            f"got {X_d2d.shape}"
        )

    if n != 3603:
        raise RuntimeError(
            f"Expected 3603 index rows, got {n}."
        )

    if len(
        y_d2d
    ) != n:

        raise RuntimeError(
            "D2Deep y/index mismatch."
        )

    if len(
        row_ids
    ) != n:

        raise RuntimeError(
            "D2Deep row_ids/index mismatch."
        )

    if not np.array_equal(
        feature_index[
            "feature_row"
        ].to_numpy(
            dtype=np.int64
        ),
        np.arange(
            n,
            dtype=np.int64,
        ),
    ):

        raise RuntimeError(
            "feature_row ordering mismatch."
        )

    if not np.array_equal(
        feature_index[
            "source_row"
        ].to_numpy(
            dtype=np.int64
        ),
        row_ids,
    ):

        raise RuntimeError(
            "feature_index source_row "
            "does not match D2Deep row_ids."
        )

    if not np.array_equal(
        feature_index[
            "label"
        ].to_numpy(
            dtype=np.int64
        ),
        y_d2d,
    ):

        raise RuntimeError(
            "feature_index label "
            "does not match D2Deep y."
        )

    # --------------------------------------------------------
    # Generate raw PhysChem15
    # --------------------------------------------------------

    print()
    print("[3/5] GENERATING PHYSCHEM15")

    X_phys_raw = np.zeros(
        (
            n,
            15,
        ),
        dtype=np.float32,
    )

    master_rows = []
    qc_rows = []

    for feature_row, idx_row in (
        feature_index.iterrows()
    ):

        source_row = int(
            idx_row[
                "source_row"
            ]
        )

        if not (
            0 <= source_row < len(raw)
        ):

            raise RuntimeError(
                f"Invalid source_row={source_row}"
            )

        raw_row = raw.iloc[
            source_row
        ]

        expected_key = str(
            idx_row[
                "mutation_key"
            ]
        )

        actual_key = (
            build_mutation_key(
                raw_row
            )
        )

        key_match = (
            expected_key
            == actual_key
        )

        label_match = (
            int(
                idx_row[
                    "label"
                ]
            )
            ==
            int(
                raw_row[
                    "label"
                ]
            )
        )

        uniprot_match = (
            str(
                idx_row[
                    "uniprot"
                ]
            )
            ==
            str(
                raw_row[
                    "uniprot"
                ]
            )
        )

        validate_raw_mutation(
            raw_row
        )

        aa_orig = str(
            raw_row[
                "AA_orig"
            ]
        ).strip().upper()

        aa_targ = str(
            raw_row[
                "AA_targ"
            ]
        ).strip().upper()

        (
            phys_vector,
            phys_values,
        ) = make_physchem_vector(
            aa_orig=aa_orig,
            aa_targ=aa_targ,
            property_names=property_names,
            table=physchem_table,
        )

        if phys_vector.shape != (
            15,
        ):

            raise RuntimeError(
                "PhysChem vector shape mismatch."
            )

        if not np.isfinite(
            phys_vector
        ).all():

            raise RuntimeError(
                "PhysChem contains NaN/Inf."
            )

        X_phys_raw[
            feature_row
        ] = (
            phys_vector
        )

        row_qc_pass = (
            key_match
            and label_match
            and uniprot_match
        )

        qc_rows.append(
            {
                "feature_row":
                    feature_row,

                "source_row":
                    source_row,

                "mutation_key":
                    expected_key,

                "key_match":
                    key_match,

                "label_match":
                    label_match,

                "uniprot_match":
                    uniprot_match,

                "physchem_finite":
                    bool(
                        np.isfinite(
                            phys_vector
                        ).all()
                    ),

                "row_qc_pass":
                    row_qc_pass,
            }
        )

        master = {
            "feature_row":
                feature_row,

            "source_row":
                source_row,

            "mutation_key":
                expected_key,

            "uniprot":
                raw_row[
                    "uniprot"
                ],

            "WT_sequence":
                raw_row[
                    "WT_sequence"
                ],

            "mut_sequence":
                raw_row[
                    "mut_sequence"
                ],

            "AA_orig":
                aa_orig,

            "position":
                int(
                    raw_row[
                        "position"
                    ]
                ),

            "AA_targ":
                aa_targ,

            "label":
                int(
                    raw_row[
                        "label"
                    ]
                ),
        }

        master.update(
            phys_values
        )

        master_rows.append(
            master
        )

    # --------------------------------------------------------
    # Strict QC
    # --------------------------------------------------------

    print()
    print("[4/5] STRICT ALIGNMENT QC")

    qc = pd.DataFrame(
        qc_rows
    )

    master = pd.DataFrame(
        master_rows
    )

    if not np.isfinite(
        X_phys_raw
    ).all():

        raise RuntimeError(
            "Final PhysChem matrix contains "
            "NaN/Inf."
        )

    if X_phys_raw.shape != (
        3603,
        15,
    ):

        raise RuntimeError(
            f"Expected (3603,15), "
            f"got {X_phys_raw.shape}"
        )

    qc_pass = int(
        qc[
            "row_qc_pass"
        ].sum()
    )

    print(
        "QC PASS:",
        qc_pass,
        "/",
        n
    )

    if qc_pass != n:

        raise RuntimeError(
            "PhysChem alignment QC failed."
        )

    if not np.array_equal(
        master[
            "feature_row"
        ].to_numpy(
            dtype=np.int64
        ),
        np.arange(
            n,
            dtype=np.int64,
        ),
    ):

        raise RuntimeError(
            "Master feature-row ordering changed."
        )

    if not np.array_equal(
        master[
            "source_row"
        ].to_numpy(
            dtype=np.int64
        ),
        row_ids,
    ):

        raise RuntimeError(
            "Master source_row != D2Deep row_ids."
        )

    if not np.array_equal(
        master[
            "label"
        ].to_numpy(
            dtype=np.int64
        ),
        y_d2d,
    ):

        raise RuntimeError(
            "Master labels != D2Deep y."
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    print()
    print("[5/5] SAVING")

    npz_path = (
        OUTDIR
        / "drgn_physchem15_raw.npz"
    )

    master_path = (
        OUTDIR
        / "drgn_biod2deep_base_master.csv"
    )

    qc_path = (
        OUTDIR
        / "drgn_physchem15_qc.csv"
    )

    summary_path = (
        OUTDIR
        / "drgn_physchem15_summary.json"
    )

    np.savez_compressed(
        npz_path,
        X_phys_raw=X_phys_raw,
        y=y_d2d,
        row_ids=row_ids,
    )

    metadata_cols = [
        "feature_row",
        "source_row",
        "mutation_key",
        "uniprot",
        "WT_sequence",
        "mut_sequence",
        "AA_orig",
        "position",
        "AA_targ",
        "label",
    ]

    master = master[
        metadata_cols
        +
        phys_columns
    ]

    master.to_csv(
        master_path,
        index=False,
    )

    qc.to_csv(
        qc_path,
        index=False,
    )

    summary = {
        "stage":
            "41P",

        "dataset":
            "DRGN",

        "rows":
            int(
                n
            ),

        "proteins":
            int(
                master[
                    "uniprot"
                ].nunique()
            ),

        "physchem_dimension":
            15,

        "properties":
            property_names,

        "feature_order":
            phys_columns,

        "X_phys_raw_shape":
            list(
                X_phys_raw.shape
            ),

        "X_phys_raw_dtype":
            str(
                X_phys_raw.dtype
            ),

        "label_counts":
            {
                str(k): int(v)
                for k, v
                in master[
                    "label"
                ]
                .value_counts()
                .sort_index()
                .items()
            },

        "qc_pass_rows":
            qc_pass,

        "standardization":
            (
                "NONE in Stage41P. "
                "Downstream BioD2Deep inference "
                "must reuse training-split scaler."
            ),

        "physchem_source":
            str(
                PHYSCHEM_MODULE
            ),

        "d2deep_backbone":
            str(
                D2DEEP_NPZ
            ),

        "outputs": {
            "physchem_npz":
                str(
                    npz_path
                ),

            "base_master_csv":
                str(
                    master_path
                ),

            "qc_csv":
                str(
                    qc_path
                ),
        },
    }

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 110)
    print(
        "STAGE 41P SUMMARY"
    )
    print("=" * 110)

    print(
        "Rows:",
        n
    )

    print(
        "Proteins:",
        master[
            "uniprot"
        ].nunique()
    )

    print(
        "PhysChem matrix:",
        X_phys_raw.shape
    )

    print(
        "QC PASS:",
        f"{qc_pass}/{n}"
    )

    print(
        "Standardization:",
        "NONE"
    )

    print()
    print(
        "Saved NPZ:",
        npz_path
    )

    print(
        "Saved master:",
        master_path
    )

    print(
        "Saved QC:",
        qc_path
    )

    print(
        "Saved summary:",
        summary_path
    )

    print()
    print(
        "STAGE 41P: COMPLETE"
    )

    print("=" * 110)


if __name__ == "__main__":

    main()