#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41O-A
DRGN downstream readiness audit.

Checks
------
A. Final Stage41N feature integrity
B. Exact alignment to original DRGN_testset.csv
C. Overlap between DRGN and the 6608-row D2Deep training pool
D. Optional fidelity comparison against previously extracted
   official D2Deep protein-landscape vectors.

This stage performs NO model inference.

Outputs
-------
data/interim/drgn_downstream_audit/

    drgn_feature_integrity_audit.csv
    drgn_training_overlap_audit.csv
    drgn_reproduced_vs_official_landscape.csv   [if available]
    drgn_downstream_audit_summary.json
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

FINAL_NPZ = Path(
    "data/features/d2deep/external/drgn_reproduced/"
    "drgn_d2deep_reproduced_2200.npz"
)

FINAL_INDEX = Path(
    "data/features/d2deep/external/drgn_reproduced/"
    "drgn_d2deep_reproduced_feature_index.csv"
)

RAW_DRGN = Path(
    "data/raw/d2deep/DRGN_testset.csv"
)

TRAIN_POOL = Path(
    "data/processed/training/d2deep_training_pool_2200.csv"
)

# Previous official-landscape extraction from Stage21C.
OFFICIAL_LANDSCAPE_NPZ = Path(
    "data/features/d2deep/external/drgn/"
    "drgn_landscape_covered_all_2200.npz"
)

OFFICIAL_LANDSCAPE_INDEX = Path(
    "data/features/d2deep/external/drgn/"
    "drgn_landscape_covered_all_index.csv"
)

OUTDIR = Path(
    "data/interim/drgn_downstream_audit"
)

MAX_LEN = 2200


# ============================================================
# Helpers
# ============================================================

def build_mutation_key(df):

    return (
        df["uniprot"].astype(str).str.strip()
        + "_"
        + df["AA_orig"].astype(str).str.strip().str.upper()
        + df["position"].astype(int).astype(str)
        + df["AA_targ"].astype(str).str.strip().str.upper()
    )


def safe_corr(a, b):

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if len(a) < 2:
        return np.nan

    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan

    return float(
        np.corrcoef(a, b)[0, 1]
    )


def topk_overlap(a, b, k=10):

    a = np.asarray(a)
    b = np.asarray(b)

    k = min(
        k,
        len(a),
        len(b),
    )

    ia = set(
        np.argsort(
            np.abs(a)
        )[-k:].tolist()
    )

    ib = set(
        np.argsort(
            np.abs(b)
        )[-k:].tolist()
    )

    return len(
        ia & ib
    )


def find_mutation_key_column(df):

    for c in [
        "mutation_key",
        "feature_key",
        "d2deep_mutation_key",
    ]:
        if c in df.columns:
            return c

    required = {
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
    }

    if required.issubset(
        df.columns
    ):
        df["mutation_key"] = (
            build_mutation_key(df)
        )
        return "mutation_key"

    raise RuntimeError(
        "Cannot determine mutation key "
        f"from columns: {list(df.columns)}"
    )


# ============================================================
# Main
# ============================================================

def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 108)
    print(
        "STAGE 41O-A — DRGN DOWNSTREAM READINESS AUDIT"
    )
    print("=" * 108)

    for p in [
        FINAL_NPZ,
        FINAL_INDEX,
        RAW_DRGN,
        TRAIN_POOL,
    ]:

        if not p.exists():
            raise FileNotFoundError(p)

    # ========================================================
    # 1. Final feature set
    # ========================================================

    print()
    print("[1/4] FINAL FEATURE INTEGRITY")

    d = np.load(
        FINAL_NPZ
    )

    required_npz = {
        "X",
        "y",
        "row_ids",
    }

    if not required_npz.issubset(
        set(d.files)
    ):

        raise RuntimeError(
            f"NPZ arrays={d.files}"
        )

    X = d["X"]
    y = d["y"]
    row_ids = d["row_ids"]

    index = pd.read_csv(
        FINAL_INDEX
    ).reset_index(
        drop=True
    )

    raw = pd.read_csv(
        RAW_DRGN
    ).reset_index(
        drop=True
    )

    train = pd.read_csv(
        TRAIN_POOL
    ).reset_index(
        drop=True
    )

    n = len(index)

    print(
        "X shape:",
        X.shape
    )

    print(
        "X dtype:",
        X.dtype
    )

    print(
        "y shape:",
        y.shape
    )

    print(
        "row_ids shape:",
        row_ids.shape
    )

    print(
        "Index rows:",
        n
    )

    if X.shape != (
        3603,
        MAX_LEN,
    ):
        raise RuntimeError(
            f"Expected X=(3603,2200), "
            f"got {X.shape}"
        )

    if len(y) != n:
        raise RuntimeError(
            "y/index length mismatch."
        )

    if len(row_ids) != n:
        raise RuntimeError(
            "row_ids/index length mismatch."
        )

    if not np.isfinite(X).all():
        raise RuntimeError(
            "X contains NaN/Inf."
        )

    if not np.array_equal(
        index[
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
        index[
            "source_row"
        ].to_numpy(
            dtype=np.int64
        ),
        row_ids.astype(
            np.int64
        ),
    ):
        raise RuntimeError(
            "source_row != NPZ row_ids."
        )

    if not np.array_equal(
        index[
            "label"
        ].to_numpy(
            dtype=np.int64
        ),
        y.astype(
            np.int64
        ),
    ):
        raise RuntimeError(
            "index label != NPZ y."
        )

    # ========================================================
    # 2. Exact raw-DRGN alignment and padding QC
    # ========================================================

    print()
    print(
        "[2/4] RAW DRGN ALIGNMENT + PADDING QC"
    )

    raw = raw.copy()

    raw[
        "mutation_key"
    ] = build_mutation_key(
        raw
    )

    integrity_rows = []

    for i, r in (
        index.iterrows()
    ):

        source_row = int(
            r["source_row"]
        )

        if not (
            0 <= source_row < len(raw)
        ):
            raise RuntimeError(
                f"Invalid source_row={source_row}"
            )

        rr = raw.iloc[
            source_row
        ]

        mutation_key_match = (
            str(
                r["mutation_key"]
            )
            ==
            str(
                rr["mutation_key"]
            )
        )

        label_match = (
            int(
                r["label"]
            )
            ==
            int(
                rr["label"]
            )
        )

        uniprot_match = (
            str(
                r["uniprot"]
            )
            ==
            str(
                rr["uniprot"]
            )
        )

        L = int(
            r[
                "protein_length"
            ]
        )

        if not (
            1 <= L <= MAX_LEN
        ):
            raise RuntimeError(
                f"Invalid protein length: "
                f"{r['mutation_key']} L={L}"
            )

        active_finite = bool(
            np.isfinite(
                X[
                    i,
                    :L
                ]
            ).all()
        )

        tail = X[
            i,
            L:
        ]

        tail_nonzero = int(
            np.count_nonzero(
                tail
            )
        )

        integrity_rows.append(
            {
                "feature_row":
                    i,

                "source_row":
                    source_row,

                "mutation_key":
                    r[
                        "mutation_key"
                    ],

                "uniprot":
                    r[
                        "uniprot"
                    ],

                "protein_length":
                    L,

                "mutation_key_match":
                    mutation_key_match,

                "label_match":
                    label_match,

                "uniprot_match":
                    uniprot_match,

                "active_finite":
                    active_finite,

                "padding_tail_nonzero":
                    tail_nonzero,

                "padding_qc_pass":
                    tail_nonzero == 0,

                "row_qc_pass":
                    (
                        mutation_key_match
                        and label_match
                        and uniprot_match
                        and active_finite
                        and tail_nonzero == 0
                    ),
            }
        )

    integrity = pd.DataFrame(
        integrity_rows
    )

    integrity_path = (
        OUTDIR
        / "drgn_feature_integrity_audit.csv"
    )

    integrity.to_csv(
        integrity_path,
        index=False,
    )

    integrity_pass = int(
        integrity[
            "row_qc_pass"
        ].sum()
    )

    print(
        "Integrity PASS:",
        integrity_pass,
        "/",
        n
    )

    print(
        "Padding failures:",
        int(
            (
                ~integrity[
                    "padding_qc_pass"
                ]
            ).sum()
        )
    )

    if integrity_pass != n:
        raise RuntimeError(
            "Final feature integrity "
            "audit failed."
        )

    # ========================================================
    # 3. D2Deep-training overlap
    # ========================================================

    print()
    print(
        "[3/4] DRGN vs D2DEEP TRAINING OVERLAP"
    )

    train = train.copy()

    train[
        "mutation_key"
    ] = build_mutation_key(
        train
    )

    train[
        "label"
    ] = pd.to_numeric(
        train["label"],
        errors="raise",
    ).astype(int)

    train_key_to_labels = (
        train.groupby(
            "mutation_key"
        )[
            "label"
        ]
        .agg(
            lambda s:
                set(
                    int(x)
                    for x in s
                )
        )
        .to_dict()
    )

    train_proteins = set(
        train[
            "uniprot"
        ]
        .astype(str)
        .tolist()
    )

    overlap_rows = []

    for _, r in (
        index.iterrows()
    ):

        key = str(
            r[
                "mutation_key"
            ]
        )

        label = int(
            r[
                "label"
            ]
        )

        uid = str(
            r[
                "uniprot"
            ]
        )

        train_labels = (
            train_key_to_labels.get(
                key,
                set(),
            )
        )

        exact_mutation_overlap = (
            len(
                train_labels
            )
            > 0
        )

        same_label_overlap = (
            label
            in train_labels
        )

        protein_seen = (
            uid
            in train_proteins
        )

        if exact_mutation_overlap:

            category = (
                "exact_mutation_seen"
            )

        elif protein_seen:

            category = (
                "known_protein_unseen_mutation"
            )

        else:

            category = (
                "unseen_protein"
            )

        overlap_rows.append(
            {
                "feature_row":
                    int(
                        r[
                            "feature_row"
                        ]
                    ),

                "source_row":
                    int(
                        r[
                            "source_row"
                        ]
                    ),

                "mutation_key":
                    key,

                "uniprot":
                    uid,

                "label":
                    label,

                "exact_mutation_overlap":
                    exact_mutation_overlap,

                "same_label_overlap":
                    same_label_overlap,

                "conflicting_label_only":
                    (
                        exact_mutation_overlap
                        and
                        not same_label_overlap
                    ),

                "protein_seen_in_training":
                    protein_seen,

                "generalization_category":
                    category,

                "training_labels_for_key":
                    (
                        ";".join(
                            map(
                                str,
                                sorted(
                                    train_labels
                                ),
                            )
                        )
                        if train_labels
                        else ""
                    ),
            }
        )

    overlap = pd.DataFrame(
        overlap_rows
    )

    overlap_path = (
        OUTDIR
        / "drgn_training_overlap_audit.csv"
    )

    overlap.to_csv(
        overlap_path,
        index=False,
    )

    category_counts = (
        overlap[
            "generalization_category"
        ]
        .value_counts()
        .to_dict()
    )

    exact_overlap_n = int(
        overlap[
            "exact_mutation_overlap"
        ].sum()
    )

    same_label_overlap_n = int(
        overlap[
            "same_label_overlap"
        ].sum()
    )

    conflicting_n = int(
        overlap[
            "conflicting_label_only"
        ].sum()
    )

    print(
        "Exact mutation overlap:",
        exact_overlap_n
    )

    print(
        "Same-label overlap:",
        same_label_overlap_n
    )

    print(
        "Conflicting-label-only:",
        conflicting_n
    )

    print(
        "Generalization categories:",
        category_counts
    )

    # ========================================================
    # 4. Compare against official landscape subset
    # ========================================================

    print()
    print(
        "[4/4] OFFICIAL LANDSCAPE FIDELITY"
    )

    fidelity_rows = []

    official_available = (
        OFFICIAL_LANDSCAPE_NPZ.exists()
        and
        OFFICIAL_LANDSCAPE_INDEX.exists()
    )

    if official_available:

        old = np.load(
            OFFICIAL_LANDSCAPE_NPZ
        )

        if "X" not in old.files:

            raise RuntimeError(
                "Official landscape NPZ "
                "does not contain X."
            )

        X_official = old[
            "X"
        ]

        old_index = pd.read_csv(
            OFFICIAL_LANDSCAPE_INDEX
        ).reset_index(
            drop=True
        )

        if len(
            old_index
        ) != X_official.shape[0]:

            raise RuntimeError(
                "Official landscape NPZ/"
                "index row mismatch."
            )

        old_key_col = (
            find_mutation_key_column(
                old_index
            )
        )

        new_key_to_row = {
            str(key): int(i)
            for i, key
            in enumerate(
                index[
                    "mutation_key"
                ]
                .astype(str)
            )
        }

        for j, r in (
            old_index.iterrows()
        ):

            key = str(
                r[
                    old_key_col
                ]
            )

            if key not in (
                new_key_to_row
            ):
                continue

            i = (
                new_key_to_row[
                    key
                ]
            )

            L = int(
                index.iloc[
                    i
                ][
                    "protein_length"
                ]
            )

            ours = np.asarray(
                X[
                    i,
                    :L
                ],
                dtype=np.float64,
            )

            official = np.asarray(
                X_official[
                    j,
                    :L
                ],
                dtype=np.float64,
            )

            diff = (
                ours
                - official
            )

            mae = float(
                np.mean(
                    np.abs(
                        diff
                    )
                )
            )

            rmse = float(
                np.sqrt(
                    np.mean(
                        diff ** 2
                    )
                )
            )

            max_abs = float(
                np.max(
                    np.abs(
                        diff
                    )
                )
            )

            pearson = (
                safe_corr(
                    ours,
                    official,
                )
            )

            top10 = (
                topk_overlap(
                    ours,
                    official,
                    k=10,
                )
            )

            fidelity_rows.append(
                {
                    "mutation_key":
                        key,

                    "uniprot":
                        index.iloc[
                            i
                        ][
                            "uniprot"
                        ],

                    "protein_length":
                        L,

                    "new_feature_row":
                        i,

                    "official_feature_row":
                        j,

                    "pearson":
                        pearson,

                    "mae":
                        mae,

                    "rmse":
                        rmse,

                    "max_abs_diff":
                        max_abs,

                    "top10_overlap":
                        top10,
                }
            )

        fidelity = pd.DataFrame(
            fidelity_rows
        )

        fidelity_path = (
            OUTDIR
            / (
                "drgn_reproduced_vs_"
                "official_landscape.csv"
            )
        )

        fidelity.to_csv(
            fidelity_path,
            index=False,
        )

        print(
            "Official shared rows:",
            len(
                fidelity
            )
        )

        if len(
            fidelity
        ):

            print(
                "Mean Pearson:",
                fidelity[
                    "pearson"
                ].mean()
            )

            print(
                "Median Pearson:",
                fidelity[
                    "pearson"
                ].median()
            )

            print(
                "Mean MAE:",
                fidelity[
                    "mae"
                ].mean()
            )

            print(
                "Median MAE:",
                fidelity[
                    "mae"
                ].median()
            )

            print(
                "Top10=10/10 rows:",
                int(
                    (
                        fidelity[
                            "top10_overlap"
                        ]
                        == 10
                    ).sum()
                ),
                "/",
                len(
                    fidelity
                ),
            )

    else:

        fidelity = pd.DataFrame()

        fidelity_path = None

        print(
            "Previous official-landscape "
            "subset not found — SKIP."
        )

    # ========================================================
    # Summary
    # ========================================================

    summary = {
        "stage":
            "41O-A",

        "dataset":
            "DRGN",

        "feature_rows":
            int(n),

        "feature_shape":
            [
                int(
                    X.shape[0]
                ),
                int(
                    X.shape[1]
                ),
            ],

        "integrity_pass_rows":
            integrity_pass,

        "padding_fail_rows":
            int(
                (
                    ~integrity[
                        "padding_qc_pass"
                    ]
                ).sum()
            ),

        "training_overlap": {
            "exact_mutation_overlap":
                exact_overlap_n,

            "same_label_overlap":
                same_label_overlap_n,

            "conflicting_label_only":
                conflicting_n,

            "generalization_categories":
                {
                    str(k): int(v)
                    for k, v
                    in category_counts.items()
                },
        },

        "official_landscape_fidelity": {
            "available":
                bool(
                    official_available
                ),

            "shared_rows":
                int(
                    len(
                        fidelity
                    )
                ),

            "mean_pearson":
                (
                    float(
                        fidelity[
                            "pearson"
                        ].mean()
                    )
                    if len(
                        fidelity
                    )
                    else None
                ),

            "median_pearson":
                (
                    float(
                        fidelity[
                            "pearson"
                        ].median()
                    )
                    if len(
                        fidelity
                    )
                    else None
                ),

            "mean_mae":
                (
                    float(
                        fidelity[
                            "mae"
                        ].mean()
                    )
                    if len(
                        fidelity
                    )
                    else None
                ),

            "median_mae":
                (
                    float(
                        fidelity[
                            "mae"
                        ].median()
                    )
                    if len(
                        fidelity
                    )
                    else None
                ),

            "top10_perfect_rows":
                (
                    int(
                        (
                            fidelity[
                                "top10_overlap"
                            ]
                            == 10
                        ).sum()
                    )
                    if len(
                        fidelity
                    )
                    else None
                ),
        },

        "outputs": {
            "integrity":
                str(
                    integrity_path
                ),

            "training_overlap":
                str(
                    overlap_path
                ),

            "fidelity":
                (
                    str(
                        fidelity_path
                    )
                    if fidelity_path
                    else None
                ),
        },
    }

    summary_path = (
        OUTDIR
        / (
            "drgn_downstream_"
            "audit_summary.json"
        )
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 108)
    print(
        "STAGE 41O-A SUMMARY"
    )
    print("=" * 108)

    print(
        "Feature shape:",
        X.shape
    )

    print(
        "Integrity PASS:",
        f"{integrity_pass}/{n}"
    )

    print(
        "Exact training mutation overlap:",
        exact_overlap_n
    )

    print(
        "Known-protein unseen-mutation:",
        category_counts.get(
            "known_protein_unseen_mutation",
            0,
        )
    )

    print(
        "Unseen-protein:",
        category_counts.get(
            "unseen_protein",
            0,
        )
    )

    if len(
        fidelity
    ):

        print(
            "Official shared rows:",
            len(
                fidelity
            )
        )

        print(
            "Official fidelity mean Pearson:",
            fidelity[
                "pearson"
            ].mean()
        )

        print(
            "Official fidelity median Pearson:",
            fidelity[
                "pearson"
            ].median()
        )

        print(
            "Official fidelity mean MAE:",
            fidelity[
                "mae"
            ].mean()
        )

        print(
            "Official fidelity Top10=10/10:",
            f"{int((fidelity['top10_overlap'] == 10).sum())}"
            f"/{len(fidelity)}"
        )

    print()
    print(
        "Saved:",
        summary_path
    )

    print("=" * 108)


if __name__ == "__main__":
    main()