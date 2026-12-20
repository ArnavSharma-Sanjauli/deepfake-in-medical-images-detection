"""
split.py - leakage-free 70/15/15 train/val/test splits for MediScan-RAG (Phase 2).

WHY GROUPED SPLITS:
  Many fakes were generated from the same real radiograph (same source_image_id).
  If one derivative lands in train and a sibling fake (or the real source image)
  lands in test, the model can partly memorise that patient's anatomy and the
  test score becomes too optimistic. We therefore treat every source_image_id
  as ONE indivisible group and use StratifiedGroupKFold, which never splits a
  group across folds.

WHAT IT DOES:
  1. Reads data/processed/index.csv (written by preprocess.py).
  2. Holds out every real "normal" radiograph (label 0, pathology_class
     "normal") into data/splits/normal_holdout.csv. These are NOT used in
     train/val/test; they are kept for a later false-positive check.
  3. On all remaining rows, runs StratifiedGroupKFold with
       - n_splits = 20 folds (5% of the data each), shuffled with seed 42
       - groups   = source_image_id
       - stratum  = "<label>__<pathology_class>"  (balances label + class)
     Folds 0-13 -> train (70%), folds 14-16 -> val (15%), folds 17-19 -> test (15%).
  4. Asserts there is ZERO source_image_id overlap between train/val/test and
     that no normal-holdout sample appears in any split.
  5. Computes balanced real/fake class weights on the training split and saves
     them to outputs/metrics/class_weights.json.

NOTE ON "normal" HOLDOUT:
  Real normal radiographs can still be the source of fakes that are in train/
  val/test (a fake has label 1 and a disease class, the normal real has label 0).
  The 333 normal real IMAGES are excluded from train/val/test; fakes derived
  from them stay in the supervised splits. The script prints how many groups
  overlap for full transparency.

OUTPUTS:
  data/splits/train.csv, val.csv, test.csv, normal_holdout.csv
  outputs/metrics/class_weights.json

Preliminary screening research only - not a medical diagnostic tool.

HOW TO RUN:
    python src/data/split.py
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Make "from src... import ..." work when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.utils.config import (
    get_path,
    load_config,
    resolve_path,
)

# Columns copied from data/processed/index.csv into the split CSV files.
BASE_COLUMNS = [
    "sample_id",
    "label",
    "pathology_class",
    "source_image_id",
    "has_real_counterpart_on_disk",
    "raw_image_path",
    "raw_mask_path",
    "processed_image",
    "processed_mask",
    "mask_area_pixels",
]

# Train/val/test files also carry which fold and split each sample was put in.
SPLIT_COLUMNS = BASE_COLUMNS + ["fold", "split"]


def _read_index(index_path: Path) -> pd.DataFrame:
    """Read data/processed/index.csv with IDs/paths kept as text."""
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Processed index not found: {index_path}. Run 'python src/data/preprocess.py' first."
        )
    dtype = {
        "sample_id": str, "pathology_class": str, "source_image_id": str,
        "raw_image_path": str, "raw_mask_path": str,
        "processed_image": str, "processed_mask": str,
    }
    df = pd.read_csv(index_path, dtype=dtype)
    for col in ("raw_mask_path",):
        df[col] = df[col].fillna("")
    df["label"] = df["label"].astype(int)
    df["mask_area_pixels"] = df["mask_area_pixels"].fillna(0).astype(int)
    df["has_real_counterpart_on_disk"] = (
        df["has_real_counterpart_on_disk"].astype(str).str.lower().eq("true")
    )
    missing = [c for c in BASE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"index.csv is missing columns: {missing}")
    return df


def split_holdout(df: pd.DataFrame, holdout_pathology: str):
    """Separate the real 'normal' images (holdout) from the rows to split.

    Only rows with label == 0 AND the holdout pathology go to the holdout.
    Fakes (label == 1) always stay in the split rows, even if their real source
    was a normal radiograph.
    """
    is_holdout = (df["label"] == 0) & (df["pathology_class"] == holdout_pathology)
    holdout = df[is_holdout].reset_index(drop=True)
    splittable = df[~is_holdout].reset_index(drop=True)
    return holdout, splittable


def make_splits(split_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Assign every row to train/val/test with StratifiedGroupKFold.

    Returns a copy of split_df with two new columns: 'fold' (0..n_folds-1)
    and 'split' ('train' / 'val' / 'test').
    """
    df = split_df.reset_index(drop=True).copy()
    split_cfg = cfg["splitting"]
    n_folds = int(split_cfg["n_folds"])
    val_folds = int(split_cfg["val_folds"])
    test_folds = int(split_cfg["test_folds"])
    train_folds = n_folds - val_folds - test_folds
    if train_folds <= 0 or val_folds <= 0 or test_folds <= 0:
        raise ValueError("n_folds must leave a positive number of train, val and test folds.")

    # Check that the configured fold counts match the configured split ratios.
    ratios = cfg["data"]["split"]
    for name, count in (("train", train_folds), ("val", val_folds), ("test", test_folds)):
        if abs(count / n_folds - float(ratios[name])) > 0.01:
            raise ValueError(
                f"Fold counts give {name}={count}/{n_folds}={count / n_folds:.3f}, "
                f"which does not match data.split.{name}={ratios[name]}"
            )

    seed = int(cfg["project"]["seed"])
    # Stratify on label + pathology class combined, e.g. "0__Atelectasis" or
    # "1__Cardiomegaly". Groups (source_image_id) are never split across folds.
    strata = df["label"].astype(int).astype(str) + "__" + df["pathology_class"].astype(str)
    groups = df["source_image_id"].astype(str)

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1, dtype=int)
    # For each fold k, sklearn returns the rows that belong to fold k's test part;
    # every row appears in exactly one such part, so fold[row] is filled once.
    for k, (_, fold_idx) in enumerate(sgkf.split(df, strata, groups)):
        fold[fold_idx] = k
    if (fold < 0).any():
        raise RuntimeError("StratifiedGroupKFold did not assign every row to a fold.")

    df["fold"] = fold
    # Lower fold numbers -> train, next block -> val, last block -> test.
    df["split"] = np.select(
        [fold < train_folds, fold < train_folds + val_folds],
        ["train", "val"],
        default="test",
    )
    return df


def compute_class_weights(labels) -> tuple:
    """Return ({0: w_real, 1: w_fake}, {0: n_real, 1: n_fake}) using sklearn's 'balanced' formula.

    weight[c] = n_samples / (n_classes * count[c])
    With two nearly equal classes both weights are close to 1.0; if one class
    were rare its weight would be higher, so its mistakes count more in the loss.
    """
    y = np.asarray(labels, dtype=int)
    counts = np.bincount(y, minlength=2).astype(float)
    if (counts == 0).any():
        raise ValueError("Both classes (0=real, 1=fake) must be present to compute class weights.")
    n_samples = counts.sum()
    n_classes = 2.0
    weights = n_samples / (n_classes * counts)
    return ({0: float(weights[0]), 1: float(weights[1])},
            {0: int(counts[0]), 1: int(counts[1])})


def validate_splits(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
                    holdout: pd.DataFrame, holdout_pathology: str) -> None:
    """Hard checks that must pass before any split file is written.

    Raises AssertionError with a clear message when a rule is broken.
    """
    parts = {"train": train, "val": val, "test": test}
    for name, part in parts.items():
        assert len(part) > 0, f"{name} split is empty"
        labels = set(part["label"].astype(int).unique())
        assert labels.issubset({0, 1}), f"{name} split has labels other than 0/1: {sorted(labels)}"
        assert part["sample_id"].is_unique, f"{name} split contains duplicate sample_id values"

    ids = {name: set(part["sample_id"]) for name, part in parts.items()}
    groups = {name: set(part["source_image_id"]) for name, part in parts.items()}

    # 1. Zero group overlap AND zero sample overlap between every pair of splits.
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared_groups = groups[a] & groups[b]
        assert not shared_groups, (
            f"Group leakage: {len(shared_groups)} source_image_id value(s) appear in both {a} and {b}"
        )
        shared_samples = ids[a] & ids[b]
        assert not shared_samples, f"{len(shared_samples)} sample_id value(s) appear in both {a} and {b}"

    # 2. Normal holdout samples must not appear in train/val/test.
    holdout_ids = set(holdout["sample_id"])
    all_split_ids = ids["train"] | ids["val"] | ids["test"]
    overlap = holdout_ids & all_split_ids
    assert not overlap, f"{len(overlap)} normal-holdout sample(s) also appear in train/val/test"
    assert holdout["sample_id"].is_unique, "normal_holdout.csv contains duplicate sample_id values"
    assert set(holdout["label"].astype(int).unique()).issubset({0}), (
        "normal_holdout.csv must contain only real images (label 0)"
    )

    # 3. No real image of the holdout pathology class may leak into the splits.
    all_splits = pd.concat([train, val, test], ignore_index=True)
    leaked = all_splits[(all_splits["label"] == 0) &
                        (all_splits["pathology_class"] == holdout_pathology)]
    assert len(leaked) == 0, (
        f"{len(leaked)} real '{holdout_pathology}' image(s) were not held out of train/val/test"
    )

    # 4. Every sample appears in exactly one split or in the holdout.
    total = len(all_splits) + len(holdout)
    assert len(all_split_ids | holdout_ids) == total, (
        "Some sample_id was lost or duplicated between the splits and normal_holdout.csv"
    )


def print_report(full_splits: pd.DataFrame, train: pd.DataFrame, val: pd.DataFrame,
                 test: pd.DataFrame, holdout: pd.DataFrame, weights: dict,
                 train_counts: dict, holdout_pathology: str) -> None:
    """Print the split table, class table and balance information."""
    parts = {"train": train, "val": val, "test": test}
    total = len(full_splits)

    print("\n================ SPLIT SUMMARY ================")
    header = f"{'split':<8}{'rows':>7}{'%rows':>8}{'groups':>8}{'real':>7}{'fake':>7}{'real%':>8}{'fake%':>8}"
    print(header)
    print("-" * len(header))
    for name, part in parts.items():
        n = len(part)
        n_real = int((part["label"] == 0).sum())
        n_fake = int((part["label"] == 1).sum())
        print(f"{name:<8}{n:>7,}{100 * n / total:>7.1f}%{part['source_image_id'].nunique():>8,}"
              f"{n_real:>7,}{n_fake:>7,}{100 * n_real / n:>7.1f}%{100 * n_fake / n:>7.1f}%")
    print(f"{'TOTAL':<8}{total:>7,}{100.0:>7.1f}%{full_splits['source_image_id'].nunique():>8,}"
          f"{int((full_splits['label'] == 0).sum()):>7,}{int((full_splits['label'] == 1).sum()):>7,}")

    # Class table: images of each pathology class per split.
    class_table = pd.crosstab(full_splits["pathology_class"], full_splits["split"])
    class_table = class_table.reindex(columns=["train", "val", "test"], fill_value=0)
    class_table["total"] = class_table.sum(axis=1)
    print("\nImages per pathology class and split:")
    print(class_table.to_string())

    # Row-wise shares: each class should be split 70/15/15, just like the total.
    target = pd.Series({"train": float(train.shape[0]) / total,
                        "val": float(val.shape[0]) / total,
                        "test": float(test.shape[0]) / total})
    shares = class_table[["train", "val", "test"]].div(class_table["total"], axis=0)
    deviation = (shares - target).abs().max(axis=1) * 100.0
    print("\nLargest deviation from the overall split ratios per class: "
          f"{deviation.max():.2f} percentage points (class: {deviation.idxmax()})")

    # Label-wise shares.
    print("\nReal/fake distribution across splits (ideal = train/val/test overall ratios):")
    for label, name in ((0, "real"), (1, "fake")):
        sub = full_splits[full_splits["label"] == label]
        pieces = []
        for sp_name in ("train", "val", "test"):
            n = int((sub["split"] == sp_name).sum())
            pieces.append(f"{sp_name} {n:,} ({100 * n / len(sub):.1f}%)")
        print(f"  {name:<4}: " + " | ".join(pieces))

    # Normal holdout details.
    holdout_groups = set(holdout["source_image_id"])
    split_groups = set(full_splits["source_image_id"])
    shared_ids = holdout_groups & split_groups
    shared_rows = int(full_splits["source_image_id"].isin(shared_ids).sum())
    print(f"\nNormal holdout ('{holdout_pathology}', real only): {len(holdout):,} images, "
          f"{len(holdout_groups):,} groups -> NOT in train/val/test")
    print(f"  Note: {len(shared_ids)} of these source_image_id groups also have fake derivatives "
          f"({shared_rows:,} rows) inside train/val/test; those fakes stay in the splits (label 1).")

    print("\nClass weights (computed on the TRAIN split):")
    print(f"  train counts: real={train_counts[0]:,}  fake={train_counts[1]:,}")
    print(f"  weight[0=real] = {weights[0]:.4f}   weight[1=fake] = {weights[1]:.4f}")


def main():
    """Build and save the splits and class weights."""
    parser = argparse.ArgumentParser(description="Create leakage-free grouped 70/15/15 splits for MediScan-RAG.")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: project config).")
    args = parser.parse_args()
    cfg = load_config(args.config)

    processed_dir = resolve_path(cfg, cfg["paths"]["processed_data"])
    splits_dir = get_path(cfg, "paths.splits")
    splits_dir.mkdir(parents=True, exist_ok=True)

    index = _read_index(processed_dir / "index.csv")
    holdout_pathology = str(cfg["splitting"]["holdout_pathology"])
    holdout, splittable = split_holdout(index, holdout_pathology)
    print(f"Loaded {len(index):,} processed samples: holding out {len(holdout):,} real "
          f"'{holdout_pathology}' images, splitting {len(splittable):,} rows "
          f"(real={int((splittable['label'] == 0).sum()):,}, fake={int((splittable['label'] == 1).sum()):,})")

    full_splits = make_splits(splittable, cfg)
    train = full_splits[full_splits["split"] == "train"].reset_index(drop=True)
    val = full_splits[full_splits["split"] == "val"].reset_index(drop=True)
    test = full_splits[full_splits["split"] == "test"].reset_index(drop=True)

    # Hard checks - fail loudly before writing anything.
    validate_splits(train, val, test, holdout, holdout_pathology)

    # Save split CSVs (atomic: temp file then rename).
    outputs = {"train.csv": train[SPLIT_COLUMNS], "val.csv": val[SPLIT_COLUMNS],
               "test.csv": test[SPLIT_COLUMNS], "normal_holdout.csv": holdout[BASE_COLUMNS]}
    for filename, frame in outputs.items():
        out_path = splits_dir / filename
        tmp_path = splits_dir / (filename + ".tmp")
        frame.to_csv(tmp_path, index=False, encoding="utf-8")
        os.replace(tmp_path, out_path)

    # Class weights from the TRAIN split (used later by the training loss).
    weights, train_counts = compute_class_weights(train["label"])
    weights_path = resolve_path(cfg, cfg["splitting"]["class_weights_path"])
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    weights_payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "based_on": "train split only (data/splits/train.csv)",
        "formula": "weight[c] = n_samples / (n_classes * count[c])   (scikit-learn 'balanced')",
        "counts": {"0_real": train_counts[0], "1_fake": train_counts[1]},
        "class_weights": {"0": round(weights[0], 6), "1": round(weights[1], 6)},
        "note": ("MedForge subset is almost balanced (4,000 real vs 4,000 fake), so both "
                 "weights are close to 1.0. Use them as nn.CrossEntropyLoss(weight=[w0, w1])."),
    }
    with open(weights_path, "w", encoding="utf-8") as f:
        json.dump(weights_payload, f, indent=2)

    print_report(full_splits, train, val, test, holdout, weights, train_counts, holdout_pathology)

    print("\n================ CHECKS PASSED ================")
    print("  [OK] Zero source_image_id overlap between train, val and test")
    print("  [OK] No normal-holdout sample_id appears in train/val/test")
    print("  [OK] Labels contain only 0 (real) and 1 (fake)")
    print(f"\nSaved splits      : {splits_dir}")
    print(f"Saved class weights: {weights_path}")
    print("\nNext steps: python src/data/shortcut_check.py  ->  check notebooks/02_preprocessing_check.ipynb")


if __name__ == "__main__":
    main()
