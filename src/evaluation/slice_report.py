"""
slice_report.py - per-slice sanity check of the classifier on VALIDATION (Phase 3).

WHY THIS FILE EXISTS:
  One overall validation number can hide weak spots. Here we look at the
  calibrated validation predictions separately for:
    * each manipulation EDITOR (10 editors, from the raw path stored in
      data/splits/val.csv -> raw_image_path, e.g.
      "medforge/deepfake/gemini/chest-xray-edit/<class>/<file>.jpeg"),
    * compression groups: editors whose raw JPEG quantisation tables were
      "heavy" (1858/2780) vs the "same quality as the real images" group
      (369/558). Both come from outputs/metrics/shortcut_report.json
      (raw_data.categorical_traits.quantization and raw_data.fakes_by_editor);
      nothing is hard-coded here,
    * each pathology class.
  Every slice compares the real validation images with the fakes of that slice
  (for editors / compression groups) or all validation images of that class
  (for pathology classes).

WHAT IS REPORTED per slice:
  n, n_real, n_fake, accuracy (calibrated probability >= 0.5) and AUROC.
  A slice is FLAGGED when its AUROC differs from the OVERALL validation AUROC
  by more than 0.10 (absolute difference, strictly greater).

WHAT IT WRITES (normal run; --smoke uses outputs/smoke/...):
  outputs/metrics/val_slice_report.json
  A clear table is printed to the screen.

THE VALIDATION SPLIT IS USED HERE; THE HELD-OUT TEST SPLIT IS NOT READ IN
PHASE 3 (it is evaluated once, in Phase 4).

HOW TO RUN:
  python src/evaluation/slice_report.py
  python src/evaluation/slice_report.py --smoke

Preliminary screening research only - not a medical diagnostic tool.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Make "from src... import ..." work when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.models.calibration import apply_temperature
from src.models.classifier import collect_logits, load_trained_classifier
from src.models.training_utils import (
    binary_auroc,
    build_val_loader,
    get_device,
    get_output_dirs,
    restore_from_drive,
    save_json,
    sync_to_drive,
)
from src.utils.config import get_path, load_config

# A slice is flagged when |AUROC(slice) - AUROC(overall)| exceeds this value.
FLAG_THRESHOLD = 0.10

# Accuracy is computed at this calibrated probability threshold.
ACCURACY_THRESHOLD = 0.5


def editor_from_raw_path(raw_path: str) -> str:
    """Return the editor name from a raw MedForge path ("real" for real images).

    Examples
    --------
    medforge/deepfake/gemini/chest-xray-edit/Atelectasis/s123-edit.jpeg -> "gemini"
    medforge/real/chest-xray/Atelectasis/s123.jpeg                      -> "real"
    """
    parts = str(raw_path).replace("\\", "/").split("/")
    if "deepfake" in parts:
        index = parts.index("deepfake")
        if index + 1 < len(parts):
            return parts[index + 1]
        return "unknown"
    if "real" in parts:
        return "real"
    return "unknown"


def compression_groups_from_report(cfg: dict) -> tuple:
    """Read the shortcut report and group every editor by raw JPEG quality.

    Returns
    -------
    real_tables : sorted list of JPEG quantisation-table keys used by the real
                  images (e.g. ["369/558"]).
    group_by_editor : dict editor -> "heavy_compression" (different tables from
                  the real images) or "same_quality" (same tables as the reals).
    """
    report_path = get_path(cfg, "paths.metrics") / "shortcut_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(
            f"{report_path} not found. Run 'python src/data/shortcut_check.py' first."
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    raw = report["raw_data"]
    quant_counts = raw["categorical_traits"]["quantization"]["counts"]
    real_tables = sorted(key for key, counts in quant_counts.items()
                         if int(counts.get("real", 0)) > 0)
    group_by_editor = {}
    for editor, info in raw.get("fakes_by_editor", {}).items():
        tables = str(info.get("jpeg_quantization", ""))
        group_by_editor[editor] = "same_quality" if tables in real_tables else "heavy_compression"
    return real_tables, group_by_editor


def _slice_metrics(labels, probs, mask, overall_auroc: float) -> dict:
    """Accuracy, AUROC and flag for one slice mask."""
    labels = np.asarray(labels, dtype=int)[mask]
    probs = np.asarray(probs, dtype=float)[mask]
    n = int(len(labels))
    n_real = int((labels == 0).sum())
    n_fake = int((labels == 1).sum())
    if n == 0:
        return {"n": 0, "n_real": 0, "n_fake": 0, "accuracy": None, "auroc": None,
                "delta_auroc_vs_overall": None, "flagged": False, "small_slice": True,
                "flag_reason": "empty slice"}
    accuracy = float(np.mean((probs >= ACCURACY_THRESHOLD).astype(int) == labels))
    auroc = binary_auroc(labels, probs)
    # AUROC is very noisy when a slice has fewer than ~10 images of one class
    # (with 1 fake it can only be 0.0 or 1.0). The flag rule is still applied,
    # but such slices are marked so the table is not over-interpreted.
    small_slice = bool(min(n_real, n_fake) < 10)
    if not np.isfinite(auroc):
        return {"n": n, "n_real": n_real, "n_fake": n_fake, "accuracy": round(accuracy, 6),
                "auroc": None, "delta_auroc_vs_overall": None, "flagged": False,
                "small_slice": small_slice,
                "flag_reason": "AUROC undefined (slice has only one class)"}
    delta = float(auroc - overall_auroc)
    flagged = bool(abs(delta) > FLAG_THRESHOLD)
    reason = ""
    if flagged:
        direction = "above" if delta > 0 else "below"
        reason = f"AUROC {direction} overall by {abs(delta):.3f} (> {FLAG_THRESHOLD:.2f})"
    return {"n": n, "n_real": n_real, "n_fake": n_fake, "accuracy": round(accuracy, 6),
            "auroc": round(float(auroc), 6), "delta_auroc_vs_overall": round(delta, 6),
            "flagged": flagged, "small_slice": small_slice,
            "flag_reason": reason}


def build_slice_tables(cfg: dict, labels, probs, sample_ids) -> tuple:
    """Join predictions with validation metadata and compute every slice.

    Returns (tables, overall, extra) where tables = {"by_editor": {...},
    "by_compression_group": {...}, "by_pathology_class": {...}}.
    """
    splits_dir = get_path(cfg, "paths.splits")
    val_path = splits_dir / "val.csv"
    if not val_path.is_file():
        raise FileNotFoundError(f"Validation split not found: {val_path}. Run 'python src/data/split.py' first.")
    val_df = pd.read_csv(val_path, dtype={"sample_id": str, "pathology_class": str,
                                          "source_image_id": str, "raw_image_path": str})
    val_df["raw_image_path"] = val_df["raw_image_path"].fillna("")
    meta = val_df.set_index("sample_id")

    pred_df = pd.DataFrame({
        "sample_id": list(sample_ids),
        "label": np.asarray(labels, dtype=int),
        "prob": np.asarray(probs, dtype=float),
    })
    missing = [sid for sid in pred_df["sample_id"] if sid not in meta.index]
    if missing:
        raise ValueError(f"{len(missing)} predicted sample_ids are not in val.csv, e.g. {missing[:3]}")
    pred_df["pathology_class"] = pred_df["sample_id"].map(meta["pathology_class"])
    pred_df["raw_image_path"] = pred_df["sample_id"].map(meta["raw_image_path"])

    real_tables, editor_group = compression_groups_from_report(cfg)
    pred_df["editor"] = pred_df["raw_image_path"].map(editor_from_raw_path)
    pred_df["compression_group"] = np.where(
        pred_df["label"].to_numpy() == 0,
        "real",
        pred_df["editor"].map(editor_group).fillna("unknown"),
    )

    y_all = pred_df["label"].to_numpy()
    p_all = pred_df["prob"].to_numpy()
    overall_auroc = binary_auroc(y_all, p_all)
    overall = {
        "n": int(len(y_all)),
        "n_real": int((y_all == 0).sum()),
        "n_fake": int((y_all == 1).sum()),
        "accuracy": round(float(np.mean((p_all >= ACCURACY_THRESHOLD).astype(int) == y_all)), 6),
        "auroc": round(float(overall_auroc), 6),
    }

    tables = {"by_editor": {}, "by_compression_group": {}, "by_pathology_class": {}}

    # 1) Per manipulation editor: all real validation images vs the fakes of that editor.
    editors = sorted(set(pred_df.loc[pred_df["label"] == 1, "editor"]))
    for editor in editors:
        mask = ((pred_df["label"] == 0) | (pred_df["editor"] == editor)).to_numpy()
        entry = _slice_metrics(y_all, p_all, mask, overall_auroc)
        entry["compression_group"] = editor_group.get(editor, "unknown")
        tables["by_editor"][editor] = entry

    # 2) Compression groups: all reals vs fakes whose raw files were saved heavy / same quality.
    groups_present = ["heavy_compression", "same_quality"]
    for extra_group in sorted(set(pred_df["compression_group"]) - {"real", *groups_present}):
        groups_present.append(extra_group)
    for group in groups_present:
        mask = ((pred_df["label"] == 1) & (pred_df["compression_group"] == group)).to_numpy()
        if not mask.any():
            continue
        slice_mask = (pred_df["label"] == 0).to_numpy() | mask
        entry = _slice_metrics(y_all, p_all, slice_mask, overall_auroc)
        entry["editors"] = sorted(ed for ed, grp in editor_group.items() if grp == group)
        tables["by_compression_group"][group] = entry

    # 3) Per pathology class: every validation image of that class (real and fake).
    for cls in sorted(pred_df["pathology_class"].dropna().unique()):
        mask = (pred_df["pathology_class"] == cls).to_numpy()
        tables["by_pathology_class"][str(cls)] = _slice_metrics(y_all, p_all, mask, overall_auroc)

    extra = {"real_jpeg_tables": real_tables, "group_by_editor": editor_group}
    return tables, overall, extra


def print_slice_table(report: dict) -> None:
    """Print a clear, aligned table of every slice and the flagged slices."""
    overall = report["overall"]
    print("=" * 96)
    print(f"VALIDATION SLICE REPORT  (n={overall['n']:,}: {overall['n_real']:,} real, "
          f"{overall['n_fake']:,} fake)   overall accuracy={overall['accuracy']:.4f}   "
          f"overall AUROC={overall['auroc']:.4f}")
    print(f"Temperature T = {report['temperature']:.4f} | flag rule: |AUROC(slice) - AUROC(overall)| "
          f"> {report['flag_threshold']:.2f}")
    header = f"{'Group':<22} {'Slice':<40} {'n':>5} {'Real':>5} {'Fake':>5} {'Acc':>7} {'AUROC':>7} {'Delta':>7}  Flag"
    titles = {"by_editor": "Editor (real vs its fakes)",
              "by_compression_group": "Compression group",
              "by_pathology_class": "Pathology class"}
    any_small_flagged = False
    for group_key in ("by_editor", "by_compression_group", "by_pathology_class"):
        print("\n" + titles[group_key])
        print(header)
        print("-" * len(header))
        for name, s in report["slices"][group_key].items():
            auroc = f"{s['auroc']:.3f}" if s["auroc"] is not None else "  n/a"
            delta = f"{s['delta_auroc_vs_overall']:+.3f}" if s["delta_auroc_vs_overall"] is not None else "  n/a"
            flag = "FLAG" if s["flagged"] else ""
            if s["flagged"] and s.get("small_slice"):
                flag = "FLAG*"
                any_small_flagged = True
            print(f"{group_key:<22} {name:<40} {s['n']:>5} {s['n_real']:>5} {s['n_fake']:>5} "
                  f"{s['accuracy']:>7.4f} {auroc:>7} {delta:>7}  {flag}")
    flagged = report["flagged_slices"]
    print("\n" + "=" * 96)
    if any_small_flagged:
        print("  * = flagged slice has fewer than 10 validation images in its smaller class "
              "(real or fake), so its AUROC is very noisy - for example 1 fake can only give 0.0 or 1.0.")
    if flagged:
        print(f"FLAGGED slices ({len(flagged)}) - AUROC differs from overall by more than "
              f"{report['flag_threshold']:.2f}:")
        for item in flagged:
            star = "*" if item.get("small_slice") else ""
            print(f"  - {item['group']} / {item['slice']}{star}: AUROC {item['auroc']:.3f} "
                  f"(overall {overall['auroc']:.3f}, delta {item['delta_auroc_vs_overall']:+.3f}) - "
                  f"{item['flag_reason']}")
    else:
        print(f"No slice exceeds the flag threshold (|AUROC - overall| > {report['flag_threshold']:.2f}).")
    print("=" * 96)


def run_slice_report(cfg: dict, smoke: bool = False) -> dict:
    """Compute the validation slice report, save the JSON and print the table."""
    device = get_device(smoke=smoke)
    dirs = get_output_dirs(cfg, smoke=smoke)
    temp_path = dirs["models"] / "temperature.json"
    restore_from_drive(cfg, temp_path, smoke)   # bring it back after a Colab disconnect
    if not temp_path.is_file():
        raise FileNotFoundError(
            f"{temp_path} not found. Run 'python src/models/calibration.py"
            + (" --smoke" if smoke else "") + "' first."
        )
    temperature = float(json.loads(temp_path.read_text(encoding="utf-8"))["temperature"])

    best_path = dirs["models"] / "classifier_best.pt"
    model, checkpoint = load_trained_classifier(cfg, best_path, device, smoke=smoke)
    val_loader = build_val_loader(cfg, smoke=smoke)
    labels, logits, sample_ids = collect_logits(model, val_loader, device)
    probs = apply_temperature(logits, temperature)

    tables, overall, extra = build_slice_tables(cfg, labels, probs, sample_ids)
    flagged_slices = []
    for group_key, slices in tables.items():
        for name, entry in slices.items():
            if entry["flagged"]:
                flagged_slices.append({
                    "group": group_key,
                    "slice": name,
                    "auroc": entry["auroc"],
                    "overall_auroc": overall["auroc"],
                    "delta_auroc_vs_overall": entry["delta_auroc_vs_overall"],
                    "small_slice": bool(entry.get("small_slice", False)),
                    "flag_reason": entry["flag_reason"],
                })

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "validation",
        "note": ("Computed on the validation split only (data/splits/val.csv); the held-out test split "
                 "is not used in Phase 3. Calibrated probability p = sigmoid(logit / T); accuracy at "
                 "p >= 0.5; AUROC compares real images (label 0) with the fakes of the slice (label 1). "
                 "Editor slices reuse the real images; pathology slices use all rows of that class."),
        "temperature": float(temperature),
        "checkpoint": best_path.name,
        "checkpoint_epoch": int(checkpoint.get("epoch", 0)),
        "flag_threshold": FLAG_THRESHOLD,
        "accuracy_threshold": ACCURACY_THRESHOLD,
        "smoke": bool(smoke),
        "n_samples": overall["n"],
        "overall": overall,
        "compression_groups": extra,
        "slices": tables,
        "flagged_slices": flagged_slices,
    }
    out_path = save_json(dirs["metrics"] / "val_slice_report.json", report)
    sync_to_drive(cfg, out_path, smoke)
    print_slice_table(report)
    print(f"Saved: {out_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Per-slice validation sanity check (Phase 3).")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: project config).")
    parser.add_argument("--smoke", action="store_true", help="Use the smoke-test checkpoint and val subset.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_slice_report(cfg, smoke=args.smoke)


if __name__ == "__main__":
    main()
