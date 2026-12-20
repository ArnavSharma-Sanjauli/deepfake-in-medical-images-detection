"""
audit.py - inspect everything under data/raw and write a data audit report.

WHY THIS FILE EXISTS:
Before training any model we must know exactly what data we have: how many
real and fake images, their sizes and formats, whether localisation masks
exist, whether metadata contains source-image / patient IDs (needed to make
leakage-free train/val/test splits), and whether any files are duplicated or
corrupted. This script answers all of that automatically.

WHAT IT SCANS:
    data/raw/<dataset>/...        (or the Google Drive / MEDISCAN_DATA_ROOT folder)
Known dataset layouts are understood precisely:
  * medforge        - manifest.csv gives label/editor/forgery_type/disease/mask,
                      path fallback: real/... -> real, deepfake/... -> fake,
                      deepfake/*/gt/bbox_mask/**.png -> localisation masks.
  * medsynthdetect  - six folders (X-ray, AI_X-ray, CT Scan, AI_CT Scan, MRI,
                      AI_MRI) mapped to real/fake by src/data/medsynthdetect.py.
  * cxr_deepfake    - manifest.csv or train|test/<method>/*; every image is fake.
  * any other folder - label guessed from folder names containing "fake"/"ai"/
                      "synthetic" (fake) or "real"/"genuine" (real).

OUTPUT:
  * outputs/metrics/data_report.json  (machine-readable report)
  * A printed summary in the terminal.

WHAT IT CHECKS FOR EVERY IMAGE:
  * readability (PIL verify + full pixel load -> catches corrupted files)
  * width x height, format (JPEG/PNG...), colour mode (RGB/L...)
  * exact duplicates via SHA-256 hash of the file bytes
  * for masks: format, mode, size, binary values (sampled), match to fake image
  * metadata: are source-image IDs / patient IDs available?

HOW TO RUN:
    python src/data/audit.py
    python src/data/audit.py --raw-dir path/to/raw --out path/to/report.json
"""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image

from src.data.medsynthdetect import IMAGE_EXTENSIONS, classify_relative_path
from src.utils.config import get_data_root, load_config, resolve_path

# Folders that are never part of the data (caches, metadata, macOS junk).
SKIP_DIR_NAMES = {"__MACOSX", "_meta", "_zips"}

# File names inside dataset folders that are metadata, not images.
SKIP_FILE_NAMES = {"manifest.csv", "Reports.csv", "dataset_mapping.json"}


# ---------------------------------------------------------------------------
# 1. Small helpers: hashing, reading image headers, walking folders
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    """Return the SHA-256 hash (hex text) of a file, read in 1 MB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_image(path: Path, compute_hash: bool = True) -> dict:
    """Open one image, check that it is readable, and return facts about it.

    We call verify() first (checks file structure without decoding pixels) and
    then load() (decodes every pixel). Both are needed to catch truncated files.
    Any exception means the file is treated as corrupted.
    """
    info = {
        "valid": False, "width": None, "height": None, "format": None,
        "mode": None, "error": None, "sha256": None, "size_bytes": None,
    }
    try:
        info["size_bytes"] = path.stat().st_size
        with Image.open(path) as im:
            info["format"] = im.format
            info["mode"] = im.mode
            info["width"], info["height"] = im.size
            im.verify()                       # structural check
        with Image.open(path) as im:
            im.load()                         # full decode (catches truncation)
        info["valid"] = bool(info["width"] and info["height"])
        if not info["valid"]:
            info["error"] = "Image has zero width or height"
    except Exception as exc:                  # noqa: BLE001 - any failure = corrupted
        info["error"] = f"{type(exc).__name__}: {exc}"

    if compute_hash:
        try:
            info["sha256"] = sha256_file(path)
        except Exception as exc:              # noqa: BLE001
            info["error"] = info["error"] or f"hash failed: {exc}"
    return info


def walk_files(root: Path):
    """Yield all files under root, skipping hidden/cache folders and hidden files."""
    for current_dir, sub_dirs, file_names in os.walk(root):
        # Edit sub_dirs in place so os.walk does not enter skipped folders.
        sub_dirs[:] = sorted(
            d for d in sub_dirs if not d.startswith(".") and d not in SKIP_DIR_NAMES
        )
        for name in sorted(file_names):
            if name.startswith("."):          # .DS_Store, .gitkeep, ...
                continue
            yield Path(current_dir) / name


def counter_to_dict(counter: Counter) -> dict:
    """Convert a Counter to a normal dict sorted by key (for stable JSON)."""
    return {str(key): int(value) for key, value in sorted(counter.items(), key=lambda kv: str(kv[0]))}


# ---------------------------------------------------------------------------
# 2. Dataset-specific folder readers
#    Each returns: image_items (label + metadata), mask_paths, metadata facts
# ---------------------------------------------------------------------------

def read_manifest_lookup(manifest_path: Path) -> tuple:
    """Read a manifest.csv and return (lookup_by_image_path, dataframe_or_None)."""
    if not manifest_path.is_file():
        return {}, None
    df = pd.read_csv(manifest_path, dtype=str).fillna("")
    lookup = {row["image_path"]: row for row in df.to_dict("records")}
    return lookup, df


def collect_medforge(ds_dir: Path) -> tuple:
    """Collect image items and mask files from a downloaded MedForge folder."""
    lookup, df = read_manifest_lookup(ds_dir / "manifest.csv")
    items, mask_paths = [], []

    metadata = {
        "manifest_found": df is not None,
        "manifest_columns": list(df.columns) if df is not None else [],
        "source_image_ids": False,
        "source_id_column": None,
        "patient_ids": False,
        "unique_source_image_ids": 0,
        "source_ids_with_both_real_and_fake": 0,
        "note": "",
    }

    if df is not None and len(df):
        has_source = "source_image_id" in df.columns and (df["source_image_id"] != "").any()
        metadata["source_image_ids"] = bool(has_source)
        if has_source:
            metadata["source_id_column"] = "source_image_id"
            metadata["unique_source_image_ids"] = int(df["source_image_id"].nunique())
            # A source ID shared by a real and a fake image must stay in one split.
            both = df.groupby("source_image_id")["label"].nunique()
            metadata["source_ids_with_both_real_and_fake"] = int((both > 1).sum())
        metadata["patient_ids"] = any(
            token in col.lower() for col in df.columns for token in ("patient", "subject", "mrn")
        )
        metadata["note"] = (
            "MedForge gives each fake image's source real image (real_image_path); our "
            "manifest stores its file stem as source_image_id. There is no explicit "
            "patient ID, only the anonymised source filename (e.g. s50101829). "
            "source_image_id is the grouping key for leakage-free splits."
        )
    else:
        metadata["note"] = (
            "manifest.csv not found (run src/data/download_medforge.py). Without it, "
            "labels come from real/ vs deepfake/ folder names and source IDs are unknown. "
            "The official index dataset_mapping.json does contain real_image_path for "
            "every fake image."
        )

    for path in walk_files(ds_dir):
        rel = path.relative_to(ds_dir).as_posix()
        if path.name in SKIP_FILE_NAMES:
            continue

        # Localisation masks live under deepfake/<editor>/gt/bbox_mask/**.png
        if path.suffix.lower() == ".png" and "/gt/bbox_mask/" in f"/{rel}":
            mask_paths.append(path)
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue                          # .txt explanations etc.

        if rel in lookup:
            row = lookup[rel]
            label = int(row["label"]) if row.get("label") in ("0", "1") else None
            meta = {key: row.get(key, "") for key in
                    ("editor", "forgery_type", "disease", "source_image_id", "mask_path")}
        else:
            # Fallback when no manifest row exists: infer from the folder layout.
            parts = rel.split("/")
            label = 0 if parts[0] == "real" else (1 if parts[0] == "deepfake" else None)
            meta = {
                "editor": parts[1] if len(parts) > 2 and parts[0] == "deepfake" else "",
                "forgery_type": "",
                "disease": parts[-2] if len(parts) > 2 else "",
                "source_image_id": "",
                "mask_path": "",
            }
        items.append({"path": path, "rel": rel, "label": label, "meta": meta})

    return items, mask_paths, metadata


def collect_medsynthdetect(ds_dir: Path) -> tuple:
    """Collect image items from the six MedSynthDetect folders."""
    items, mask_paths = [], []
    for path in walk_files(ds_dir):
        if path.suffix.lower() not in IMAGE_EXTENSIONS or path.name in SKIP_FILE_NAMES:
            continue
        rel = path.relative_to(ds_dir).as_posix()
        info = classify_relative_path(rel.split("/"))
        if info is None:
            label, meta = None, {}
        else:
            label = info["label"]
            meta = {"modality": info["modality"], "generator": info["generator"],
                    "folder": info.get("folder", "")}
        items.append({"path": path, "rel": rel, "label": label, "meta": meta})

    metadata = {
        "manifest_found": (ds_dir / "manifest.csv").is_file(),
        "source_image_ids": False,
        "patient_ids": False,
        "note": (
            "MedSynthDetect images are only numbered sequentially (1.png, 2.png, ...). "
            "There is no patient ID and no source-image ID, so patient-level leakage-free "
            "splits are impossible; it is suitable only as a secondary / unseen-generator "
            "test set. No localisation masks are provided."
        ),
    }
    return items, mask_paths, metadata


def collect_cxr_deepfake(ds_dir: Path) -> tuple:
    """Collect image items from the optional CXR-Deepfake-Images folder."""
    lookup, df = read_manifest_lookup(ds_dir / "manifest.csv")
    items, mask_paths = [], []
    for path in walk_files(ds_dir):
        if path.suffix.lower() not in IMAGE_EXTENSIONS or path.name in SKIP_FILE_NAMES:
            continue
        rel = path.relative_to(ds_dir).as_posix()
        if rel in lookup:
            row = lookup[rel]
            label = int(row["label"]) if row.get("label") in ("0", "1") else None
            meta = {"split": row.get("split", ""), "generator": row.get("generator", "")}
        else:
            parts = rel.split("/")
            is_split = parts[0] in ("train", "test")
            label = 1 if is_split else None      # every CXR-Deepfake image is generated
            meta = {"split": parts[0] if is_split else "",
                    "generator": parts[1] if is_split and len(parts) > 2 else ""}
        items.append({"path": path, "rel": rel, "label": label, "meta": meta})

    metadata = {
        "manifest_found": df is not None,
        "source_image_ids": False,
        "patient_ids": False,
        "note": (
            "CXR-Deepfake-Images contains only synthetic images (no real class) with "
            "generated reports. Filenames are sequential; no patient or source-image IDs "
            "are provided. No localisation masks."
        ),
    }
    return items, mask_paths, metadata


def collect_generic(ds_dir: Path) -> tuple:
    """Collect images from an unknown folder; guess labels from path names."""
    items, mask_paths = [], []
    for path in walk_files(ds_dir):
        if path.suffix.lower() not in IMAGE_EXTENSIONS or path.name in SKIP_FILE_NAMES:
            continue
        rel = path.relative_to(ds_dir).as_posix()
        tokens = rel.lower().replace("-", "_").split("/")
        label = None
        if any(("fake" in t) or t.startswith("ai_") or ("synthetic" in t) for t in tokens[:-1]):
            label = 1
        elif any(("real" in t) or ("genuine" in t) or ("authentic" in t) for t in tokens[:-1]):
            label = 0
        items.append({"path": path, "rel": rel, "label": label, "meta": {}})

    metadata = {
        "manifest_found": False,
        "source_image_ids": False,
        "patient_ids": False,
        "note": "Unknown dataset layout: labels guessed from folder names only.",
    }
    return items, mask_paths, metadata


def collect_dataset(ds_type: str, ds_dir: Path) -> tuple:
    """Dispatch to the right reader based on the dataset folder name."""
    if ds_type == "medforge":
        return collect_medforge(ds_dir)
    if ds_type == "medsynthdetect":
        return collect_medsynthdetect(ds_dir)
    if ds_type == "cxr_deepfake":
        return collect_cxr_deepfake(ds_dir)
    return collect_generic(ds_dir)


# ---------------------------------------------------------------------------
# 3. Mask checks (MedForge)
# ---------------------------------------------------------------------------

def audit_masks(ds_dir: Path, mask_paths: list, items: list, max_examples: int, workers: int) -> dict:
    """Inspect localisation masks: count, format, size, values and pairing."""
    # Expected pairs = manifest rows that declare a mask for a fake image.
    expected_pairs = [(item["rel"], item["meta"].get("mask_path", ""))
                      for item in items if item["meta"].get("mask_path")]
    expected_mask_rels = {mask_rel for _img, mask_rel in expected_pairs}
    found_mask_rels = {p.relative_to(ds_dir).as_posix() for p in mask_paths}

    missing = [img_rel for img_rel, mask_rel in expected_pairs if mask_rel not in found_mask_rels]
    extra = sorted(found_mask_rels - expected_mask_rels)
    matched = len(expected_pairs) - len(missing)

    # Inspect all masks in parallel (no hashing needed for masks).
    with ThreadPoolExecutor(max_workers=workers) as pool:
        infos = list(pool.map(lambda p: inspect_image(p, compute_hash=False), mask_paths))

    formats = Counter(info["format"] for info in infos if info["valid"])
    modes = Counter(info["mode"] for info in infos if info["valid"])
    sizes = Counter(f"{info['width']}x{info['height']}" for info in infos if info["valid"])
    corrupted = [{"file": p.relative_to(ds_dir).as_posix(), "error": info["error"]}
                 for p, info in zip(mask_paths, infos) if not info["valid"]]

    # Image sizes (from the already-inspected image items, filled by caller).
    # We compare mask sizes to their fake images using a lookup passed via dict.
    mask_size_by_rel = {}
    for p, info in zip(mask_paths, infos):
        if info["valid"]:
            mask_size_by_rel[p.relative_to(ds_dir).as_posix()] = (info["width"], info["height"])

    # Sample up to 25 masks to see which pixel values they contain (0/255 = binary).
    value_sets = []
    for p in mask_paths[:25]:
        try:
            with Image.open(p) as im:
                arr = np.asarray(im)
            unique = np.unique(arr)
            if len(unique) <= 10:
                value_sets.append([int(v) for v in unique.tolist()])
            else:
                value_sets.append([int(arr.min()), int(arr.max()), f"{len(unique)} unique values"])
        except Exception:                     # noqa: BLE001 - already counted as corrupted
            continue
    distinct_value_sets = sorted({tuple(v) for v in value_sets}, key=str)

    all_binary = bool(value_sets) and all(set(v).issubset({0, 255}) for v in value_sets)

    how_stored = ""
    if mask_paths:
        how_stored = (
            "One PNG mask per fake image under "
            "deepfake/<editor>/gt/bbox_mask/chest-xray-<edit|remove>/<disease>/"
            "<fake_stem>_bbox_mask.png (path stored in manifest.csv column 'mask_path'). "
            f"Observed formats={counter_to_dict(formats)}, modes={counter_to_dict(modes)}, "
            f"sizes={counter_to_dict(sizes)}, binary_0_255_in_sampled_masks={all_binary}."
        )
    elif expected_pairs:
        how_stored = "Manifest expects masks, but no mask files were found on disk."

    return {
        "available": bool(mask_paths),
        "how_stored": how_stored,
        "count": len(mask_paths),
        "expected_for_fake_images": len(expected_pairs),
        "matched_to_fake_images": int(matched),
        "missing_masks_count": len(missing),
        "missing_masks_examples": missing[:max_examples],
        "extra_masks_count": len(extra),
        "formats": counter_to_dict(formats),
        "modes": counter_to_dict(modes),
        "sizes": counter_to_dict(sizes),
        "binary_0_255_sampled": all_binary,
        "pixel_value_sets_sample": [list(v) for v in distinct_value_sets][:5],
        "sampled_masks_for_values": len(value_sets),
        "corrupted_masks_count": len(corrupted),
        "corrupted_masks_examples": corrupted[:max_examples],
        "_mask_size_by_rel": mask_size_by_rel,   # removed before saving JSON
    }


# ---------------------------------------------------------------------------
# 4. Audit one dataset
# ---------------------------------------------------------------------------

def audit_dataset(ds_type: str, ds_dir: Path, max_examples: int, workers: int,
                  duplicate_check: bool) -> dict:
    """Inspect one dataset folder and return its audit dictionary."""
    items, mask_paths, metadata = collect_dataset(ds_type, ds_dir)

    # Inspect every image (hash + PIL checks) in parallel, keeping input order.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        infos = list(pool.map(lambda it: inspect_image(it["path"], compute_hash=duplicate_check), items))

    records = []
    for item, info in zip(items, infos):
        records.append({
            "rel": item["rel"], "label": item["label"], "meta": item["meta"],
            "valid": info["valid"], "width": info["width"], "height": info["height"],
            "format": info["format"], "mode": info["mode"], "sha256": info["sha256"],
            "size_bytes": info["size_bytes"], "error": info["error"],
        })

    valid = [r for r in records if r["valid"]]
    corrupted = [{"file": r["rel"], "error": r["error"]} for r in records if not r["valid"]]

    # ---- Counts per class ----------------------------------------------------
    class_counts = Counter()
    for r in valid:
        class_counts[{0: "real", 1: "fake"}.get(r["label"], "unknown")] += 1

    # ---- Sizes, formats, modes ----------------------------------------------
    sizes = Counter(f"{r['width']}x{r['height']}" for r in valid)
    formats = Counter(r["format"] for r in valid)
    modes = Counter(r["mode"] for r in valid)

    # ---- Breakdowns from metadata (MedForge editor / forgery type / disease) -
    by_editor = Counter(r["meta"].get("editor") for r in valid if r["meta"].get("editor"))
    by_forgery_type = Counter(r["meta"].get("forgery_type") for r in valid
                              if r["meta"].get("forgery_type"))
    by_disease = Counter(r["meta"].get("disease") for r in valid if r["meta"].get("disease"))
    by_modality = Counter(r["meta"].get("modality") for r in valid if r["meta"].get("modality"))
    by_folder = Counter(r["meta"].get("folder") for r in valid if r["meta"].get("folder"))
    by_generator = Counter(r["meta"].get("generator") for r in valid if r["meta"].get("generator"))

    # ---- Masks ---------------------------------------------------------------
    masks = audit_masks(ds_dir, mask_paths, items, max_examples, workers)
    mask_sizes = masks.pop("_mask_size_by_rel")       # keep JSON clean

    # Compare each fake image's size with its mask's size.
    image_size_by_rel = {r["rel"]: (r["width"], r["height"]) for r in valid}
    dimension_mismatches = []
    compared = 0
    for item in items:
        mask_rel = item["meta"].get("mask_path", "")
        if not mask_rel or mask_rel not in mask_sizes or item["rel"] not in image_size_by_rel:
            continue
        compared += 1
        if mask_sizes[mask_rel] != image_size_by_rel[item["rel"]]:
            dimension_mismatches.append({
                "image": item["rel"], "image_size": list(image_size_by_rel[item["rel"]]),
                "mask": mask_rel, "mask_size": list(mask_sizes[mask_rel]),
            })
    masks["dimension_checked_pairs"] = compared
    masks["dimension_mismatches_count"] = len(dimension_mismatches)
    masks["dimension_mismatch_examples"] = dimension_mismatches[:max_examples]

    # ---- Duplicates inside this dataset --------------------------------------
    hash_groups = defaultdict(list)
    if duplicate_check:
        for r in valid:
            if r["sha256"]:
                hash_groups[r["sha256"]].append(r)

    duplicate_groups = {h: recs for h, recs in hash_groups.items() if len(recs) > 1}
    dup_examples = []
    cross_class_in_dataset = 0
    for digest, recs in sorted(duplicate_groups.items(), key=lambda kv: -len(kv[1])):
        labels = {r["label"] for r in recs}
        if 0 in labels and 1 in labels:
            cross_class_in_dataset += 1
        if len(dup_examples) < max_examples:
            dup_examples.append({
                "sha256": digest,
                "count": len(recs),
                "files": [r["rel"] for r in recs[:6]],
                "labels": sorted({{0: "real", 1: "fake"}.get(r["label"], "unknown") for r in recs}),
            })

    total_bytes = sum(r["size_bytes"] or 0 for r in records)
    valid_bytes = sum(r["size_bytes"] or 0 for r in valid)

    report = {
        "present": True,
        "folder": str(ds_dir),
        "image_count": len(records),
        "valid_images": len(valid),
        "class_counts": {
            "real": int(class_counts.get("real", 0)),
            "fake": int(class_counts.get("fake", 0)),
            "unknown": int(class_counts.get("unknown", 0)),
        },
        "formats": counter_to_dict(formats),
        "modes": counter_to_dict(modes),
        "image_sizes": counter_to_dict(sizes),
        "total_size_mb": round(total_bytes / 1e6, 2),
        "valid_size_mb": round(valid_bytes / 1e6, 2),
        "masks": masks,
        "metadata": metadata,
        "duplicates": {
            "checked": bool(duplicate_check),
            "hash_algorithm": "sha256",
            "duplicate_groups": len(duplicate_groups),
            "duplicate_extra_files": int(sum(len(g) - 1 for g in duplicate_groups.values())),
            "cross_class_duplicate_groups": cross_class_in_dataset,
            "examples": dup_examples,
        },
        "corrupted_files_count": len(corrupted),
        "corrupted_files_examples": corrupted[:max_examples],
    }

    # Optional breakdowns (only added when they have content, to keep JSON tidy).
    for key, counter in (("by_editor", by_editor), ("by_forgery_type", by_forgery_type),
                         ("by_disease", by_disease), ("by_modality", by_modality),
                         ("by_folder", by_folder), ("by_generator", by_generator)):
        if counter:
            report[key] = counter_to_dict(counter)

    # Private fields used by run_audit for cross-dataset duplicate detection.
    report["_records"] = [{"dataset": ds_type, "rel": r["rel"], "label": r["label"],
                           "sha256": r["sha256"]} for r in valid if r["sha256"]]
    return report


# ---------------------------------------------------------------------------
# 5. Whole raw folder audit
# ---------------------------------------------------------------------------

def run_audit(cfg: dict, raw_dir: Path = None) -> dict:
    """Audit every dataset folder under raw_dir and return the full report dict."""
    raw_dir = Path(raw_dir) if raw_dir else get_data_root(cfg)
    audit_cfg = cfg["data"].get("audit", {})
    max_examples = int(audit_cfg.get("max_examples_per_list", 25))
    duplicate_check = bool(audit_cfg.get("duplicate_check", True))
    workers = int(cfg["data"]["medforge"].get("num_workers", 8))

    datasets = {}
    if raw_dir.exists():
        for child in sorted(raw_dir.iterdir()):
            if not child.is_dir() or child.name.startswith(".") or child.name in SKIP_DIR_NAMES:
                continue
            # Every immediate sub-folder of data/raw is treated as one dataset.
            ds_type = child.name  # "medforge", "medsynthdetect", "cxr_deepfake" or other
            datasets[ds_type] = audit_dataset(
                ds_type, child, max_examples=max_examples, workers=workers,
                duplicate_check=duplicate_check,
            )

    # ---- Cross-dataset duplicate check (real image vs fake image etc.) -------
    all_valid = [rec for ds in datasets.values() for rec in ds["_records"]]
    hash_groups = defaultdict(list)
    if duplicate_check:
        for rec in all_valid:
            hash_groups[rec["sha256"]].append(rec)
    global_dups = {h: recs for h, recs in hash_groups.items() if len(recs) > 1}
    cross_class = 0
    cross_dataset = 0
    global_examples = []
    for digest, recs in sorted(global_dups.items(), key=lambda kv: -len(kv[1])):
        labels = {r["label"] for r in recs}
        ds_names = {r["dataset"] for r in recs}
        if 0 in labels and 1 in labels:
            cross_class += 1
        if len(ds_names) > 1:
            cross_dataset += 1
        if len(global_examples) < max_examples:
            global_examples.append({
                "sha256": digest,
                "count": len(recs),
                "files": [f"{r['dataset']}/{r['rel']}" for r in recs[:6]],
                "labels": sorted({0: "real", 1: "fake"}.get(lbl, "unknown") for lbl in labels),
            })

    # Remove private per-record lists before returning the JSON-ready report.
    for ds in datasets.values():
        ds.pop("_records", None)

    total_real = sum(ds["class_counts"]["real"] for ds in datasets.values())
    total_fake = sum(ds["class_counts"]["fake"] for ds in datasets.values())
    total_unknown = sum(ds["class_counts"]["unknown"] for ds in datasets.values())

    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "project_root": str(PROJECT_ROOT),
        "raw_data_dir": str(raw_dir),
        "config_snapshot": {
            "seed": cfg["project"]["seed"],
            "image_size": cfg["project"]["image_size"],
            "subset_size": cfg["data"]["subset_size"],
            "split": cfg["data"]["split"],
        },
        "summary": {
            "datasets_found": list(datasets.keys()),
            "total_image_files": int(sum(ds["image_count"] for ds in datasets.values())),
            "valid_images": int(sum(ds["valid_images"] for ds in datasets.values())),
            "corrupted_files": int(sum(ds["corrupted_files_count"] for ds in datasets.values())),
            "real_images": int(total_real),
            "fake_images": int(total_fake),
            "unknown_label_images": int(total_unknown),
            "images_with_localisation_masks": int(sum(
                ds["masks"]["matched_to_fake_images"] for ds in datasets.values())),
            "duplicate_groups": len(global_dups),
            "duplicate_extra_files": int(sum(len(g) - 1 for g in global_dups.values())),
            "cross_class_duplicate_groups": cross_class,
            "cross_dataset_duplicate_groups": cross_dataset,
        },
        "datasets": datasets,
        "duplicates_overall": {
            "hash_algorithm": "sha256",
            "groups": len(global_dups),
            "cross_class_groups": cross_class,
            "cross_dataset_groups": cross_dataset,
            "examples": global_examples,
        },
        "notes": [],
    }

    if not datasets:
        report["notes"].append(
            "No dataset folder found under the raw data folder. Run "
            "'python src/data/download_medforge.py' or follow docs/MANUAL_DATA_STEPS.md."
        )
    if duplicate_check:
        report["notes"].append(
            "Duplicates are EXACT byte-for-byte duplicates (SHA-256). Near-duplicates and "
            "manipulated copies of the same source image are not flagged here; group-aware "
            "splitting by source_image_id is still required."
        )
    return report


# ---------------------------------------------------------------------------
# 6. Printing a human-readable summary
# ---------------------------------------------------------------------------

def print_summary(report: dict) -> None:
    """Print the audit report in a compact readable form."""
    line = "=" * 70
    print(f"\n{line}\nMediScan-RAG DATA AUDIT SUMMARY\n{line}")
    print(f"Raw data folder : {report['raw_data_dir']}")
    print(f"Datasets found  : {', '.join(report['summary']['datasets_found']) or 'none'}")

    for name, ds in report["datasets"].items():
        print(f"\n--- [{name}] {ds['folder']}")
        counts = ds["class_counts"]
        print(f"  Images: {ds['image_count']} files ({ds['valid_images']} valid, "
              f"{ds['corrupted_files_count']} corrupted, {ds['total_size_mb']} MB)")
        print(f"  Classes: real={counts['real']}  fake={counts['fake']}  unknown={counts['unknown']}")
        print(f"  Formats: {ds['formats']}")
        print(f"  Modes  : {ds['modes']}")
        sizes_text = ", ".join(f"{k} x{v}" for k, v in ds["image_sizes"].items())
        print(f"  Sizes  : {sizes_text or 'n/a'}")
        if "by_editor" in ds:
            print(f"  Editor : {ds['by_editor']}")
            print(f"  Forgery: {ds['by_forgery_type']}")
        if "by_folder" in ds:
            print(f"  Folders: {ds['by_folder']}")

        masks = ds["masks"]
        if masks["available"] or masks["expected_for_fake_images"]:
            print(f"  Masks  : found={masks['count']}, expected={masks['expected_for_fake_images']}, "
                  f"matched={masks['matched_to_fake_images']}, missing={masks['missing_masks_count']}, "
                  f"extra={masks['extra_masks_count']}")
            print(f"           formats={masks['formats']}, modes={masks['modes']}, "
                  f"sizes={masks['sizes']}, binary(0/255)={masks['binary_0_255_sampled']}")
            print(f"           masks same size as their fake image: "
                  f"{masks['dimension_checked_pairs'] - masks['dimension_mismatches_count']}"
                  f"/{masks['dimension_checked_pairs']}")
        else:
            print("  Masks  : none (no localisation annotations for this dataset)")

        meta = ds["metadata"]
        print(f"  Metadata: manifest={meta['manifest_found']}, "
              f"source_image_ids={'YES' if meta['source_image_ids'] else 'NO'}, "
              f"patient_ids={'YES' if meta['patient_ids'] else 'NO'}")
        if meta.get("source_image_ids"):
            print(f"            unique source IDs={meta['unique_source_image_ids']}, "
                  f"source IDs with both real+fake={meta['source_ids_with_both_real_and_fake']}")
        print(f"            note: {meta['note']}")

        dups = ds["duplicates"]
        print(f"  Duplicates (within dataset): groups={dups['duplicate_groups']} "
              f"(extra copies={dups['duplicate_extra_files']}, cross-class groups="
              f"{dups['cross_class_duplicate_groups']})")
        if ds["corrupted_files_count"]:
            print(f"  Corrupted examples: {ds['corrupted_files_examples'][:3]}")
        if dups["examples"]:
            print(f"  Duplicate examples: {dups['examples'][:2]}")

    s = report["summary"]
    print(f"\n{line}\nOVERALL")
    print(f"  Image files: {s['total_image_files']} | valid: {s['valid_images']} | "
          f"corrupted: {s['corrupted_files']}")
    print(f"  Real: {s['real_images']} | Fake: {s['fake_images']} | Unknown label: {s['unknown_label_images']}")
    print(f"  Exact duplicate groups: {s['duplicate_groups']} "
          f"(extra copies: {s['duplicate_extra_files']}, cross-class: "
          f"{s['cross_class_duplicate_groups']}, cross-dataset: {s['cross_dataset_duplicate_groups']})")
    for note in report["notes"]:
        print(f"  NOTE: {note}")
    print(line)


def main():
    """Parse command-line options, run the audit and save the JSON report."""
    parser = argparse.ArgumentParser(description="Audit the raw datasets and write data_report.json.")
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument("--raw-dir", default=None, help="Folder to scan (default: raw data folder from config).")
    parser.add_argument("--out", default=None, help="Path of the JSON report (default from config).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    report = run_audit(cfg, raw_dir=args.raw_dir)

    out_path = Path(args.out) if args.out else resolve_path(cfg, cfg["data"]["audit"]["report_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print_summary(report)
    print(f"JSON report saved to: {out_path}\n")


if __name__ == "__main__":
    main()
