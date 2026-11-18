#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

SEEDS = (42, 43, 44, 45, 46)

DATASETS = {
    "five_gene": {"file": "five_gene_predictions.csv", "total": 594, "unseen": 461, "seen": 133},
    "drgn": {"file": "drgn_predictions.csv", "total": 2578, "unseen": 1662, "seen": 916},
}

ALIASES = {
    "identity": ("mutation_key", "mutation_id", "variant_id", "sample_id", "row_id"),
    "label": ("label", "y", "y_true", "target", "true_label", "ground_truth"),
    "unseen_bool": ("mutation_unseen", "is_mutation_unseen", "is_unseen_mutation"),
    "seen_bool": ("seen_mutation", "mutation_seen", "is_seen_mutation", "exact_mutation_seen"),
    "subset_text": (
        "generalization", "generalization_type", "generalization_status",
        "mutation_status", "seen_status", "subset", "eval_subset", "evaluation_subset",
    ),
    "d2_logit": (
        "d2deep_logit", "d2_logit", "z_d2", "z_d2deep", "baseline_logit",
        "logit_d2deep", "original_d2deep_logit",
    ),
    "d2_prob": (
        "d2deep_prob", "d2deep_probability", "d2_prob", "p_d2", "p_d2deep",
        "baseline_prob", "prob_d2deep", "original_d2deep_prob",
    ),
    "current_logit": (
        "currentbiod2deep_logit", "current_biod2deep_logit", "current_bio_logit",
        "currentbio_logit", "biod2deep_logit", "bio_logit", "z_bio",
        "z_current", "current_logit",
    ),
    "current_prob": (
        "currentbiod2deep_prob", "currentbiod2deep_probability",
        "current_biod2deep_prob", "current_bio_prob", "currentbio_prob",
        "biod2deep_prob", "bio_prob", "p_bio", "p_current", "current_prob",
    ),
    "stage43c_logit": (
        "safegate43c_logit", "safe_gate43c_logit", "stage43c_logit",
        "rank_preserve_logit", "safe_logit", "z_safe", "z_stage43c",
        "logit_stage43c",
    ),
    "stage43c_prob": (
        "safegate43c_prob", "safegate43c_probability", "safe_gate43c_prob",
        "stage43c_prob", "rank_preserve_prob", "safe_prob", "p_safe",
        "p_stage43c", "prob_stage43c",
    ),
}

MODEL_SPECS = {
    "D2Deep": ("d2_logit", "d2_prob"),
    "CurrentBioD2Deep": ("current_logit", "current_prob"),
    "SafeGate43C": ("stage43c_logit", "stage43c_prob"),
}

METRICS = (
    "bce_loss", "roc_auc", "pr_auc", "f1", "mcc",
    "recall", "precision", "specificity", "accuracy",
)


def norm(s: str) -> str:
    return str(s).strip().lower().replace("-", "_").replace(" ", "_")


def find_col(df: pd.DataFrame, aliases: Sequence[str], required: bool = False, concept: str = "column") -> Optional[str]:
    cmap = {norm(c): c for c in df.columns}
    for a in aliases:
        if norm(a) in cmap:
            return cmap[norm(a)]
    if required:
        raise KeyError(
            f"Cannot find required {concept}. Accepted aliases={list(aliases)}\n"
            f"Available columns={list(df.columns)}"
        )
    return None


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def safe_logit(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def numeric(df: pd.DataFrame, col: str) -> np.ndarray:
    x = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite values found in '{col}'.")
    return x


def get_labels(df: pd.DataFrame) -> np.ndarray:
    c = find_col(df, ALIASES["label"], required=True, concept="label")
    y = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError(f"Label column '{c}' contains non-finite values.")
    uniq = set(np.unique(y).tolist())
    if not uniq.issubset({0.0, 1.0}):
        raise ValueError(f"Label column '{c}' is not binary: {sorted(uniq)}")
    return y.astype(int)


def get_identity(df: pd.DataFrame) -> Tuple[np.ndarray, str]:
    c = find_col(df, ALIASES["identity"], required=True, concept="mutation identity")
    ids = df[c].astype(str).str.strip()
    if ids.eq("").any():
        raise ValueError(f"Identity column '{c}' has empty values.")
    if ids.duplicated().any():
        raise ValueError(f"Identity column '{c}' is not unique.")
    return ids.to_numpy(), c


def parse_bool_series(s: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(s):
        return s.to_numpy(dtype=bool)

    if pd.api.types.is_numeric_dtype(s):
        v = pd.to_numeric(s, errors="coerce")
        uniq = set(v.dropna().unique().tolist())
        if uniq.issubset({0, 1, 0.0, 1.0}):
            return v.astype(int).astype(bool).to_numpy()

    t = s.astype(str).str.strip().str.lower()
    true_set = {"1", "true", "t", "yes", "y", "unseen", "mutation_unseen", "mutation-unseen"}
    false_set = {"0", "false", "f", "no", "n", "seen", "exact_seen", "exact-seen"}

    out = []
    for x in t:
        if x in true_set:
            out.append(True)
        elif x in false_set:
            out.append(False)
        else:
            raise ValueError(f"Cannot parse boolean value '{x}' in column '{s.name}'.")
    return np.asarray(out, dtype=bool)


def get_unseen_mask(df: pd.DataFrame) -> Tuple[np.ndarray, str]:
    c = find_col(df, ALIASES["unseen_bool"])
    if c is not None:
        return parse_bool_series(df[c]), c

    c = find_col(df, ALIASES["seen_bool"])
    if c is not None:
        return ~parse_bool_series(df[c]), c

    c = find_col(df, ALIASES["subset_text"])
    if c is not None:
        t = df[c].astype(str).str.strip().str.lower()
        unseen = t.str.contains("unseen", regex=False) | t.str.contains("novel", regex=False)
        seen = t.str.contains("seen", regex=False) & ~unseen
        if unseen.any() and (unseen | seen).all():
            return unseen.to_numpy(dtype=bool), c

    raise KeyError(f"Cannot identify Mutation-Unseen rows. Available columns={list(df.columns)}")


def get_model_arrays(df: pd.DataFrame, model: str) -> Tuple[np.ndarray, np.ndarray, str, str]:
    logit_key, prob_key = MODEL_SPECS[model]
    zc = find_col(df, ALIASES[logit_key])
    pc = find_col(df, ALIASES[prob_key])

    if zc is None and pc is None:
        raise KeyError(
            f"{model}: no logit/probability column found.\n"
            f"Logit aliases={ALIASES[logit_key]}\n"
            f"Prob aliases={ALIASES[prob_key]}\n"
            f"Available columns={list(df.columns)}"
        )

    if zc is not None:
        z = numeric(df, zc)
    else:
        p0 = numeric(df, pc)
        z = safe_logit(p0)
        zc = f"<derived_from:{pc}>"

    if pc is not None:
        p = numeric(df, pc)
        if np.any((p < 0) | (p > 1)):
            raise ValueError(f"{model}: probability outside [0,1] in '{pc}'.")
    else:
        p = sigmoid(z)
        pc = f"<derived_from:{zc}>"

    return z, p, zc, pc


def compute_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, dtype=int)
    pred = (p >= 0.5).astype(int)

    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    specificity = tn / (tn + fp) if (tn + fp) else np.nan

    return {
        "bce_loss": float(log_loss(y, p, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "specificity": float(specificity),
        "accuracy": float(accuracy_score(y, pred)),
    }


def load_aligned(stage43c_dir: Path, dataset_key: str) -> Tuple[List[pd.DataFrame], np.ndarray, np.ndarray]:
    cfg = DATASETS[dataset_key]
    frames: List[pd.DataFrame] = []

    ref_ids = None
    ref_y = None
    ref_unseen = None
    identity_col = None

    for seed in SEEDS:
        path = stage43c_dir / f"seed{seed}" / cfg["file"]
        if not path.exists():
            raise FileNotFoundError(f"Missing frozen Stage43C prediction: {path}")

        df = pd.read_csv(path)

        if len(df) != cfg["total"]:
            raise AssertionError(
                f"{dataset_key} seed{seed}: expected total={cfg['total']}, got {len(df)}."
            )

        ids, identity_col = get_identity(df)
        y = get_labels(df)
        unseen, source = get_unseen_mask(df)

        if int(unseen.sum()) != cfg["unseen"]:
            raise AssertionError(
                f"{dataset_key} seed{seed}: expected unseen={cfg['unseen']}, "
                f"got {int(unseen.sum())}, source='{source}'."
            )
        if int((~unseen).sum()) != cfg["seen"]:
            raise AssertionError(
                f"{dataset_key} seed{seed}: expected seen={cfg['seen']}, got {int((~unseen).sum())}."
            )

        df = df.copy()
        df["_identity"] = ids
        df["_label"] = y
        df["_unseen"] = unseen

        if ref_ids is None:
            ref_ids = ids.copy()
            ref_y = y.copy()
            ref_unseen = unseen.copy()
        else:
            if set(ids) != set(ref_ids):
                raise AssertionError(f"{dataset_key}: mutation identity set mismatch at seed{seed}.")

            df = (
                df.set_index("_identity", drop=False)
                .loc[ref_ids]
                .reset_index(drop=True)
            )

            if not np.array_equal(df["_label"].to_numpy(), ref_y):
                raise AssertionError(f"{dataset_key}: label mismatch at seed{seed}.")
            if not np.array_equal(df["_unseen"].to_numpy(), ref_unseen):
                raise AssertionError(f"{dataset_key}: unseen/seen mismatch at seed{seed}.")

        frames.append(df)

    frames[0] = (
        frames[0].set_index("_identity", drop=False)
        .loc[ref_ids]
        .reset_index(drop=True)
    )

    print(
        f"{dataset_key}: rows/seed={cfg['total']} | unseen={cfg['unseen']} | "
        f"seen={cfg['seen']} | identity={identity_col}"
    )
    return frames, ref_y, ref_unseen


def ensemble_dataset(dataset_key: str, frames: List[pd.DataFrame], y_all: np.ndarray, unseen_all: np.ndarray):
    rows = []
    delta_rows = []
    manifest_rows = []

    cache = {}

    for model in MODEL_SPECS:
        logits = []
        probs = []

        for seed, df in zip(SEEDS, frames):
            z, p, zc, pc = get_model_arrays(df, model)
            logits.append(z)
            probs.append(p)
            manifest_rows.append({
                "dataset": dataset_key,
                "seed": seed,
                "model": model,
                "logit_column": zc,
                "probability_column": pc,
            })

        zmat = np.vstack(logits)
        pmat = np.vstack(probs)

        cache[model] = {
            "PRIMARY_mean_logit": sigmoid(zmat.mean(axis=0)),
            "SENSITIVITY_mean_probability": pmat.mean(axis=0),
        }

    subsets = {
        "all": np.ones(len(y_all), dtype=bool),
        "unseen": unseen_all.astype(bool),
        "seen": (~unseen_all).astype(bool),
    }

    for scope, mask in subsets.items():
        y = y_all[mask]

        for ensemble_method in ("PRIMARY_mean_logit", "SENSITIVITY_mean_probability"):
            metric_by_model = {}

            for model in MODEL_SPECS:
                p = cache[model][ensemble_method][mask]
                m = compute_metrics(y, p)
                metric_by_model[model] = m

                row = {
                    "dataset": dataset_key,
                    "scope": scope,
                    "n": int(mask.sum()),
                    "ensemble_method": ensemble_method,
                    "model": model,
                }
                row.update(m)
                rows.append(row)

            comparisons = (
                ("CurrentBioD2Deep_minus_D2Deep", "CurrentBioD2Deep", "D2Deep"),
                ("SafeGate43C_minus_D2Deep", "SafeGate43C", "D2Deep"),
                ("SafeGate43C_minus_CurrentBioD2Deep", "SafeGate43C", "CurrentBioD2Deep"),
            )

            for name, left_name, right_name in comparisons:
                left = metric_by_model[left_name]
                right = metric_by_model[right_name]

                row = {
                    "dataset": dataset_key,
                    "scope": scope,
                    "n": int(mask.sum()),
                    "ensemble_method": ensemble_method,
                    "comparison": name,
                }

                for metric in METRICS:
                    row[f"delta_{metric}"] = float(left[metric] - right[metric])

                delta_rows.append(row)

    return pd.DataFrame(rows), pd.DataFrame(delta_rows), pd.DataFrame(manifest_rows)


def diagnose(delta_df: pd.DataFrame) -> Dict[str, object]:
    hit = delta_df[
        (delta_df["dataset"] == "drgn")
        & (delta_df["scope"] == "unseen")
        & (delta_df["ensemble_method"] == "PRIMARY_mean_logit")
        & (delta_df["comparison"] == "SafeGate43C_minus_D2Deep")
    ]

    if len(hit) != 1:
        raise RuntimeError("Cannot locate DRGN unseen PRIMARY Stage43C-vs-D2Deep result.")

    r = hit.iloc[0]

    auroc = float(r["delta_roc_auc"])
    auprc = float(r["delta_pr_auc"])
    f1 = float(r["delta_f1"])
    mcc = float(r["delta_mcc"])

    if auroc >= 0 and auprc >= 0 and f1 > 0 and mcc > 0:
        verdict = "SEED_VARIANCE_LIKELY_DOMINANT"
        stage_decision = "PASS / FREEZE"
        next_step = "Consensus Gate"
        interpretation = (
            "The frozen PRIMARY mean-logit ensemble recovers both DRGN unseen ranking metrics "
            "while retaining positive F1/MCC deltas. Seed instability is therefore the stronger "
            "remaining explanation."
        )

    elif auroc < 0 and auprc < 0:
        verdict = "DOMAIN_SHIFT_LIKELY_DOMINANT"
        stage_decision = "PASS / FREEZE"
        next_step = "Stage43D-2 — Domain-Robust Context Reliability"
        interpretation = (
            "Both DRGN unseen ranking metrics remain below the fair D2Deep mean-logit ensemble. "
            "Five-seed averaging does not remove the ranking gap. Together with the existing "
            "transition audit, cross-domain context reliability/selectivity is the stronger "
            "remaining bottleneck."
        )

    else:
        verdict = "MIXED_INCONCLUSIVE"
        stage_decision = "PASS as audit / NOT FREEZE final mechanism"
        next_step = "Inspect PRIMARY/SENSITIVITY discrepancy"
        interpretation = (
            "The frozen Stage43D-1 binary criteria are not cleanly satisfied because AUROC "
            "and AUPRC do not support the same diagnosis."
        )

    return {
        "verdict": verdict,
        "stage_decision": stage_decision,
        "next_step": next_step,
        "interpretation": interpretation,
        "primary_ensemble": "mean logit across 5 seeds -> sigmoid",
        "sensitivity_ensemble": "mean probability across 5 seeds",
        "drgn_unseen_primary_stage43c_minus_d2deep": {
            "delta_bce_loss": float(r["delta_bce_loss"]),
            "delta_roc_auc": auroc,
            "delta_pr_auc": auprc,
            "delta_f1": f1,
            "delta_mcc": mcc,
            "delta_recall": float(r["delta_recall"]),
            "delta_specificity": float(r["delta_specificity"]),
        },
    }


def save_svg(delta_df: pd.DataFrame, path: Path):
    part = delta_df[
        (delta_df["scope"] == "unseen")
        & (delta_df["ensemble_method"] == "PRIMARY_mean_logit")
        & (delta_df["comparison"] == "SafeGate43C_minus_D2Deep")
    ].copy()

    metrics_to_plot = [
        ("delta_roc_auc", "AUROC"),
        ("delta_pr_auc", "AUPRC"),
        ("delta_f1", "F1"),
        ("delta_mcc", "MCC"),
        ("delta_recall", "Recall"),
        ("delta_specificity", "Specificity"),
    ]

    labels = []
    values = []
    groups = []

    for dataset in ("five_gene", "drgn"):
        row = part[part["dataset"] == dataset]
        if len(row) != 1:
            continue
        row = row.iloc[0]
        for col, metric_name in metrics_to_plot:
            labels.append(f"{dataset} · {metric_name}")
            values.append(float(row[col]))
            groups.append(dataset)

    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(9.2, 7.2))
    ax.axvline(0.0, linewidth=1.0)

    for dataset, marker in (("five_gene", "o"), ("drgn", "s")):
        idx = [i for i, g in enumerate(groups) if g == dataset]
        ax.scatter(
            [values[i] for i in idx],
            [y[i] for i in idx],
            s=38,
            marker=marker,
            label=dataset,
            zorder=3,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("SafeGate43C − D2Deep metric delta")
    ax.set_title("Stage43D-1 · PRIMARY 5-seed mean-logit ensemble")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.18, linewidth=0.7)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


def parse_args():
    script = Path(__file__).resolve()
    python_project = script.parent.parent

    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage43c-dir",
        type=Path,
        default=python_project / "outputs" / "final" / "stage43c_rank_preserve_safegate",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=python_project / "outputs" / "final" / "stage43d1_ensemble_stability",
    )
    p.add_argument(
        "--svg-dir",
        type=Path,
        default=python_project / "svg",
    )
    return p.parse_args()


def main():
    args = parse_args()

    stage43c_dir = args.stage43c_dir.resolve()
    output_dir = args.output_dir.resolve()
    svg_dir = args.svg_dir.resolve()

    output_dir.mkdir(parents=True, exist_ok=True)
    svg_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 130)
    print("STAGE 43D-1B — FINALIZE FROZEN ENSEMBLE PROTOCOL")
    print("=" * 130)
    print(f"Seeds: {list(SEEDS)}")
    print("Training: NONE")
    print("PRIMARY ensemble: mean logit -> sigmoid")
    print("SENSITIVITY ensemble: mean probability")
    print()

    all_metrics = []
    all_deltas = []
    all_manifest = []

    print("[1/4] LOAD + ALIGN FROZEN STAGE43C PREDICTIONS")

    for dataset in ("five_gene", "drgn"):
        frames, y, unseen = load_aligned(stage43c_dir, dataset)
        m, d, manifest = ensemble_dataset(dataset, frames, y, unseen)
        all_metrics.append(m)
        all_deltas.append(d)
        all_manifest.append(manifest)

    metric_df = pd.concat(all_metrics, ignore_index=True)
    delta_df = pd.concat(all_deltas, ignore_index=True)
    manifest_df = pd.concat(all_manifest, ignore_index=True)

    print("\n[2/4] SAVE PROTOCOL-FINAL TABLES")

    metric_path = output_dir / "ensemble_metrics_protocol_final.csv"
    delta_path = output_dir / "ensemble_deltas_protocol_final.csv"
    manifest_path = output_dir / "ensemble_column_manifest_protocol_final.csv"
    primary_path = output_dir / "primary_meanlogit_unseen_headline.csv"
    sensitivity_path = output_dir / "sensitivity_meanprob_unseen_headline.csv"

    metric_df.to_csv(metric_path, index=False)
    delta_df.to_csv(delta_path, index=False)
    manifest_df.to_csv(manifest_path, index=False)

    primary = delta_df[
        (delta_df["scope"] == "unseen")
        & (delta_df["ensemble_method"] == "PRIMARY_mean_logit")
    ].copy()
    primary.to_csv(primary_path, index=False)

    sensitivity = delta_df[
        (delta_df["scope"] == "unseen")
        & (delta_df["ensemble_method"] == "SENSITIVITY_mean_probability")
    ].copy()
    sensitivity.to_csv(sensitivity_path, index=False)

    print("\n[3/4] FINAL FROZEN DIAGNOSIS")

    diagnosis = diagnose(delta_df)
    diagnosis_path = output_dir / "stage43d1_final_protocol_diagnosis.json"

    with open(diagnosis_path, "w", encoding="utf-8") as f:
        json.dump(diagnosis, f, ensure_ascii=False, indent=2)

    svg_path = svg_dir / "stage43d1_primary_meanlogit_delta.svg"
    save_svg(delta_df, svg_path)

    print("\n" + "=" * 130)
    print("PRIMARY MEAN-LOGIT · MUTATION-UNSEEN HEADLINE")
    print("=" * 130)

    cols = [
        "dataset", "comparison", "delta_bce_loss", "delta_roc_auc",
        "delta_pr_auc", "delta_f1", "delta_mcc",
        "delta_recall", "delta_specificity",
    ]
    print(primary[cols].to_string(index=False))

    print("\n" + "=" * 130)
    print("STAGE43D-1 FINAL DIAGNOSIS")
    print("=" * 130)
    print(json.dumps(diagnosis, ensure_ascii=False, indent=2))

    print("\n[4/4] SAVED")
    for p in (
        metric_path,
        delta_path,
        manifest_path,
        primary_path,
        sensitivity_path,
        diagnosis_path,
        svg_path,
    ):
        print(p)

    print("\nNO MODEL WAS RETRAINED.")


if __name__ == "__main__":
    main()
