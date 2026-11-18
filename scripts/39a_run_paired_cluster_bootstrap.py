#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
39a_run_paired_cluster_bootstrap.py

Stage 39A — Paired Cluster Bootstrap Confidence Intervals

Reads the frozen Stage-38B predictions only; no training.

Bootstrap unit:
- row_stratified: validation row
- mutation_grouped: mutation cluster
- canonical_grouped: canonical-protein cluster

For each bootstrap replicate, the same sampled validation units are used for
D2Deep and BioD2Deep. Metric deltas are computed for seeds 42–46 and then
averaged across seeds.

Run:
    python scripts/39a_run_paired_cluster_bootstrap.py

Paper-quality:
    python scripts/39a_run_paired_cluster_bootstrap.py --n-bootstrap 5000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROTOCOLS = ["row_stratified", "mutation_grouped", "canonical_grouped"]
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
SPLIT_SEED = 42
THRESHOLD = 0.5
METRICS = [
    "bce_loss", "roc_auc", "pr_auc", "f1", "mcc",
    "accuracy", "precision", "recall", "specificity",
]


def metric_dict(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    eps = 1e-7
    pc = np.clip(p, eps, 1 - eps)

    out = {
        "bce_loss": float(
            -np.mean(
                y * np.log(pc)
                + (1 - y) * np.log(1 - pc)
            )
        ),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else np.nan,
    }

    if len(np.unique(y)) >= 2:
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["pr_auc"] = float(average_precision_score(y, p))
    else:
        out["roc_auc"] = np.nan
        out["pr_auc"] = np.nan

    return out


def prob_col(df):
    for c in [
        "probability",
        "final_probability",
        "semantic_expert_probability",
        "semantic_enrichment_probability",
        "prob",
    ]:
        if c in df.columns:
            return c
    raise ValueError(f"No probability column. Columns={list(df.columns)}")


def read_pred(path, out_prob_name):
    df = pd.read_csv(path)

    required = {"training_row_index", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing {required - set(df.columns)} in {path}")

    pcol = prob_col(df)

    out = df[["training_row_index", "label", pcol]].copy()
    out["training_row_index"] = pd.to_numeric(
        out["training_row_index"], errors="raise"
    ).astype(int)
    out["label"] = pd.to_numeric(
        out["label"], errors="raise"
    ).astype(int)

    return out.rename(columns={pcol: out_prob_name})


def run_tag(protocol, seed):
    return f"{protocol}_split{SPLIT_SEED}_model{seed}"


def load_pair(root, protocol, seed):
    tag = run_tag(protocol, seed)

    d2_path = (
        root / "outputs/training_v2/original_d2deep"
        / tag / "validation_predictions.csv"
    )
    bio_path = (
        root / "outputs/final" / f"seed{seed}"
        / "compact_semantic_architecture"
        / tag / "compact_two_expert_adaptive"
        / f"seed{seed}" / "validation_predictions.csv"
    )

    if not d2_path.exists():
        raise FileNotFoundError(d2_path)
    if not bio_path.exists():
        raise FileNotFoundError(bio_path)

    d2 = read_pred(d2_path, "p_d2deep")
    bio = read_pred(bio_path, "p_biod2deep")

    m = d2.merge(
        bio,
        on="training_row_index",
        how="inner",
        suffixes=("_d2", "_bio"),
        validate="one_to_one",
    )

    if len(m) != len(d2) or len(m) != len(bio):
        raise RuntimeError(
            f"Prediction alignment mismatch: {protocol}, seed={seed}"
        )

    if not np.array_equal(
        m["label_d2"].to_numpy(),
        m["label_bio"].to_numpy(),
    ):
        raise RuntimeError(
            f"Label mismatch: {protocol}, seed={seed}"
        )

    return (
        m.rename(columns={"label_d2": "label"})
        .drop(columns=["label_bio"])
        .sort_values("training_row_index")
        .reset_index(drop=True)
    )


def mutation_key(pool):
    for col in [
        "mutation_key",
        "proteocast_mutation_key",
        "d2deep_mutation_key",
    ]:
        if col in pool.columns:
            return (
                pool[col].astype("string")
                .fillna("__MISSING_MUTATION__")
                .astype(str)
            )

    req = ["uniprot", "AA_orig", "position", "AA_targ"]
    if all(c in pool.columns for c in req):
        pos = (
            pd.to_numeric(pool["position"], errors="coerce")
            .fillna(-1).astype(int).astype(str)
        )
        return (
            pool["uniprot"].astype(str) + ":"
            + pool["AA_orig"].astype(str)
            + pos
            + pool["AA_targ"].astype(str)
        )

    raise ValueError("Cannot infer mutation key from training pool.")


def canonical_key(pool):
    for col in [
        "uni_canonical",
        "canonical_uniprot",
        "canonical",
        "canonical_id",
    ]:
        if col in pool.columns:
            return (
                pool[col].astype("string")
                .fillna("__MISSING_CANONICAL__")
                .astype(str)
            )

    if "uniprot" in pool.columns:
        return (
            pool["uniprot"].astype("string")
            .fillna("__MISSING_UNIPROT__")
            .astype(str)
        )

    raise ValueError("Cannot infer canonical protein key.")


def cluster_ids_for(pool, validation_rows, protocol):
    if protocol == "row_stratified":
        return validation_rows.astype(str)

    if protocol == "mutation_grouped":
        return mutation_key(pool).iloc[
            validation_rows
        ].to_numpy(dtype=str)

    if protocol == "canonical_grouped":
        return canonical_key(pool).iloc[
            validation_rows
        ].to_numpy(dtype=str)

    raise ValueError(protocol)


def make_cluster_map(ids):
    clusters = pd.unique(ids).tolist()
    mapping = {
        c: np.flatnonzero(ids == c)
        for c in clusters
    }
    return clusters, mapping


def point_tables(protocol, frames):
    metric_rows = []
    delta_rows = []

    for seed, df in sorted(frames.items()):
        y = df["label"].to_numpy(dtype=int)
        d2 = metric_dict(y, df["p_d2deep"].to_numpy(dtype=float))
        bio = metric_dict(y, df["p_biod2deep"].to_numpy(dtype=float))

        metric_rows.append({
            "protocol": protocol, "seed": seed, "model": "D2Deep", **d2
        })
        metric_rows.append({
            "protocol": protocol, "seed": seed,
            "model": "BioD2Deep_Compact", **bio
        })

        row = {"protocol": protocol, "seed": seed}
        for metric in METRICS:
            row[f"delta_{metric}"] = bio[metric] - d2[metric]
        delta_rows.append(row)

    return pd.DataFrame(metric_rows), pd.DataFrame(delta_rows)


def bootstrap_protocol(
    protocol,
    frames,
    cluster_ids,
    n_bootstrap,
    rng_seed,
):
    seeds = sorted(frames)
    clusters, cmap = make_cluster_map(cluster_ids)
    rng = np.random.default_rng(rng_seed)

    records = []

    for b in range(n_bootstrap):
        sampled_clusters = rng.choice(
            clusters,
            size=len(clusters),
            replace=True,
        )

        idx = np.concatenate([
            cmap[c] for c in sampled_clusters
        ])

        per_metric = {m: [] for m in METRICS}

        for seed in seeds:
            df = frames[seed]
            y = df["label"].to_numpy(dtype=int)[idx]
            pd2 = df["p_d2deep"].to_numpy(dtype=float)[idx]
            pbio = df["p_biod2deep"].to_numpy(dtype=float)[idx]

            d2 = metric_dict(y, pd2)
            bio = metric_dict(y, pbio)

            for m in METRICS:
                per_metric[m].append(bio[m] - d2[m])

        row = {
            "protocol": protocol,
            "bootstrap_id": b,
        }

        for m in METRICS:
            row[f"delta_{m}"] = float(
                np.nanmean(per_metric[m])
            )

        records.append(row)

        if (b + 1) % 250 == 0 or b + 1 == n_bootstrap:
            print(f"{protocol}: bootstrap {b + 1}/{n_bootstrap}")

    dist = pd.DataFrame(records)

    summary = []

    for m in METRICS:
        x = (
            pd.to_numeric(
                dist[f"delta_{m}"],
                errors="coerce",
            )
            .dropna()
            .to_numpy(dtype=float)
        )

        low = float(np.quantile(x, 0.025))
        high = float(np.quantile(x, 0.975))

        if m == "bce_loss":
            beneficial_fraction = float(np.mean(x < 0))
            ci_beneficial = bool(high < 0)
        else:
            beneficial_fraction = float(np.mean(x > 0))
            ci_beneficial = bool(low > 0)

        p_tail = float(
            min(
                1.0,
                2.0 * min(
                    np.mean(x <= 0),
                    np.mean(x >= 0),
                ),
            )
        )

        summary.append({
            "protocol": protocol,
            "metric": m,
            "n_bootstrap": len(x),
            "bootstrap_delta_mean": float(np.mean(x)),
            "ci95_low": low,
            "ci95_high": high,
            "beneficial_fraction": beneficial_fraction,
            "ci_excludes_zero_in_beneficial_direction": ci_beneficial,
            "bootstrap_sign_p": p_tail,
            "n_clusters": len(clusters),
        })

    return dist, pd.DataFrame(summary)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    ap.add_argument(
        "--protocols",
        nargs="+",
        choices=PROTOCOLS,
        default=PROTOCOLS,
    )
    ap.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
    )
    ap.add_argument(
        "--n-bootstrap",
        type=int,
        default=2000,
    )
    ap.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20260901,
    )

    args = ap.parse_args()
    root = args.project_root.resolve()

    pool_path = (
        root / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
    )

    if not pool_path.exists():
        raise FileNotFoundError(pool_path)

    pool = pd.read_csv(pool_path).reset_index(drop=True)

    out_dir = (
        root / "outputs/final/final_compact_bootstrap"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = []
    all_deltas = []
    all_dist = []
    all_summary = []
    protocol_meta = {}

    for i, protocol in enumerate(args.protocols):
        print()
        print("=" * 140)
        print(f"STAGE 39A | {protocol}")
        print("=" * 140)

        frames = {
            seed: load_pair(root, protocol, seed)
            for seed in args.seeds
        }

        seed0 = args.seeds[0]
        reference_rows = frames[seed0][
            "training_row_index"
        ].to_numpy(dtype=int)
        reference_labels = frames[seed0][
            "label"
        ].to_numpy(dtype=int)

        for seed in args.seeds[1:]:
            rows = frames[seed][
                "training_row_index"
            ].to_numpy(dtype=int)
            labels = frames[seed][
                "label"
            ].to_numpy(dtype=int)

            if not np.array_equal(reference_rows, rows):
                raise RuntimeError(
                    f"Validation rows differ across seeds: {protocol}"
                )
            if not np.array_equal(reference_labels, labels):
                raise RuntimeError(
                    f"Labels differ across seeds: {protocol}"
                )

        if reference_rows.max() >= len(pool):
            raise IndexError(
                f"training_row_index exceeds training pool: {protocol}"
            )

        cluster_ids = cluster_ids_for(
            pool,
            reference_rows,
            protocol,
        )

        mdf, ddf = point_tables(
            protocol,
            frames,
        )

        dist, summary = bootstrap_protocol(
            protocol=protocol,
            frames=frames,
            cluster_ids=cluster_ids,
            n_bootstrap=args.n_bootstrap,
            rng_seed=args.bootstrap_seed + i * 100003,
        )

        all_metrics.append(mdf)
        all_deltas.append(ddf)
        all_dist.append(dist)
        all_summary.append(summary)

        protocol_meta[protocol] = {
            "n_validation_rows": int(len(reference_rows)),
            "n_clusters": int(len(pd.unique(cluster_ids))),
            "bootstrap_unit": (
                "row"
                if protocol == "row_stratified"
                else (
                    "mutation"
                    if protocol == "mutation_grouped"
                    else "canonical_protein"
                )
            ),
        }

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    deltas_df = pd.concat(all_deltas, ignore_index=True)
    dist_df = pd.concat(all_dist, ignore_index=True)
    summary_df = pd.concat(all_summary, ignore_index=True)

    point_rows = []
    for protocol, sub in deltas_df.groupby(
        "protocol",
        sort=False,
    ):
        for metric in METRICS:
            x = sub[f"delta_{metric}"].to_numpy(dtype=float)
            point_rows.append({
                "protocol": protocol,
                "metric": metric,
                "full_data_seed_mean_delta": float(np.mean(x)),
                "full_data_seed_sd_delta": float(np.std(x, ddof=1)),
            })

    summary_df = summary_df.merge(
        pd.DataFrame(point_rows),
        on=["protocol", "metric"],
        how="left",
        validate="one_to_one",
    )

    metrics_path = out_dir / "seed_point_metrics.csv"
    deltas_path = out_dir / "seed_point_deltas.csv"
    summary_path = out_dir / "bootstrap_ci_summary.csv"
    dist_path = out_dir / "bootstrap_distributions.csv.gz"
    meta_path = out_dir / "bootstrap_metadata.json"

    metrics_df.to_csv(metrics_path, index=False)
    deltas_df.to_csv(deltas_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    dist_df.to_csv(
        dist_path,
        index=False,
        compression="gzip",
    )

    metadata = {
        "experiment": "Stage 39A - Paired Cluster Bootstrap",
        "architecture_frozen": True,
        "split_seed": SPLIT_SEED,
        "model_seeds": args.seeds,
        "threshold": THRESHOLD,
        "n_bootstrap": args.n_bootstrap,
        "bootstrap_seed": args.bootstrap_seed,
        "protocols": protocol_meta,
        "method": (
            "Paired resampling of validation units; metric deltas are "
            "computed within each model seed and averaged across seeds."
        ),
        "beneficial_direction": {
            "bce_loss": "negative",
            "all_other_metrics": "positive",
        },
        "ci": "95% percentile bootstrap",
    }

    meta_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 180)
    print("STAGE 39A — PAIRED CLUSTER BOOTSTRAP SUMMARY")
    print("=" * 180)
    print(summary_df.to_string(index=False))
    print("=" * 180)
    print("Saved:")
    for p in [
        metrics_path,
        deltas_path,
        summary_path,
        dist_path,
        meta_path,
    ]:
        print(p)


if __name__ == "__main__":
    main()
