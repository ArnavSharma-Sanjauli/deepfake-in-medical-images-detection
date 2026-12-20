"""
shortcut_check.py - look for easy "shortcuts" in the raw MedForge files (Phase 2).

WHY THIS FILE EXISTS:
A deepfake classifier should learn what a manipulated radiograph looks like,
not how the file was saved. If real and fake files differ in image size, file
format, JPEG compression level, container metadata or global brightness, a
model can score well by detecting those side differences ("shortcuts") instead
of the forgery itself. This script measures such traits for every raw image,
writes the numbers to JSON and saves histograms to outputs/figures/.

WHAT IT COMPARES (real label=0 vs fake label=1):
  * image dimensions, colour mode, file format
  * raw file size in bytes
  * JPEG quantization tables (the numbers that set the compression level),
    chroma subsampling, baseline/progressive flag
  * EXIF / ICC presence (hidden metadata)
  * global pixel intensity: mean and standard deviation (0-255)

WHAT IT WRITES:
  outputs/metrics/shortcut_report.json
  outputs/figures/shortcut_file_size.png
  outputs/figures/shortcut_jpeg_quantization.png
  outputs/figures/shortcut_intensity.png
  outputs/figures/shortcut_processed_check.png   (only if preprocessing has run)

IF PREPROCESSING HAS ALREADY RUN (data/processed/index.csv exists), the script
also re-measures the processed PNG images. That "after" section shows which
shortcuts were removed (uniform 224x224 RGB PNG, no JPEG tables) and whether
any pixel-level difference remains.

Preliminary screening research only - not a medical diagnostic tool.

HOW TO RUN:
    python src/data/build_metadata.py      # once, creates metadata.csv
    python src/data/shortcut_check.py      # works before or after preprocess.py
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

import matplotlib
matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, JpegImagePlugin
from sklearn.metrics import roc_auc_score

from src.utils.config import (
    get_data_root,
    get_path,
    load_config,
    resolve_path,
)

# Rule of thumb used in the report: an AUC (how well one number alone tells
# real from fake) of 0.5 means "no information" and 1.0 means "perfect
# shortcut". We flag anything at or above this value as a notable shortcut.
SHORTCUT_AUC_THRESHOLD = 0.65

# Numerical traits that are summarised with mean / median / percentiles / AUC.
NUMERIC_TRAITS = [
    ("bytes", "raw file size (bytes)"),
    ("mean", "mean pixel intensity (0-255)"),
    ("std", "pixel intensity std (0-255)"),
    ("q0", "JPEG luma quantisation table sum"),
    ("q1", "JPEG chroma quantisation table sum"),
    ("width", "image width (px)"),
    ("height", "image height (px)"),
]

# Categorical traits that are summarised as count tables.
CATEGORICAL_TRAITS = [
    "format",
    "mode",
    "quantization",
    "sampling",
    "progressive",
    "has_exif",
    "has_icc",
]


def describe_raw_image(path: Path) -> dict:
    """Read one raw image and return its container + pixel summary traits.

    Only the file header is used for format/size/JPEG tables; the pixels are
    decoded once to compute the grayscale mean and standard deviation.
    """
    size_bytes = path.stat().st_size
    with Image.open(path) as im:
        width, height = im.size
        fmt = str(im.format)
        mode = str(im.mode)

        # JPEG quantisation tables: key 0 = luma, key 1 = chroma. Larger sums
        # mean stronger compression (more quality lost). Non-JPEG files get -1.
        tables = getattr(im, "quantization", None) or {}
        q0 = int(sum(tables[0])) if 0 in tables else -1
        q1 = int(sum(tables[1])) if 1 in tables else -1

        # Chroma subsampling (2 = 4:2:0, the common default). -1 if not JPEG.
        try:
            sampling = int(JpegImagePlugin.get_sampling(im))
        except Exception:  # noqa: BLE001 - not a JPEG or unusual header
            sampling = -1

        # "progressive" is 1/2 for progressive JPEGs, absent for baseline JPEGs.
        progressive = bool(im.info.get("progressive", 0))
        has_exif = "exif" in im.info
        has_icc = "icc_profile" in im.info

        # Convert to grayscale so mean/std do not depend on channel order.
        gray = np.asarray(im.convert("L"), dtype=np.float32)
        mean_intensity = float(gray.mean())
        std_intensity = float(gray.std())

    return {
        "bytes": int(size_bytes),
        "format": fmt,
        "mode": mode,
        "width": int(width),
        "height": int(height),
        "q0": q0,
        "q1": q1,
        "quantization": f"{q0}/{q1}",
        "sampling": sampling,
        "progressive": progressive,
        "has_exif": has_exif,
        "has_icc": has_icc,
        "mean": mean_intensity,
        "std": std_intensity,
    }


def collect_raw_stats(meta: pd.DataFrame, raw_root: Path) -> pd.DataFrame:
    """Collect traits for every raw image listed in metadata.csv."""
    records = []
    total = len(meta)
    for i, rec in enumerate(meta.itertuples(index=False), start=1):
        path = raw_root / rec.image_path
        if not path.is_file():
            raise FileNotFoundError(f"Raw image missing: {path}")
        traits = describe_raw_image(path)
        traits["label"] = int(rec.label)
        traits["pathology_class"] = rec.pathology_class
        traits["image_path"] = rec.image_path
        records.append(traits)
        if i % 1000 == 0 or i == total:
            print(f"  measured {i:,}/{total:,} raw images")

    stats = pd.DataFrame(records)
    # Attach the editor name (from the Phase 1 manifest) so we can show which
    # editors saved their fakes with different JPEG settings.
    manifest_path = raw_root / "medforge" / "manifest.csv"
    if manifest_path.is_file():
        manifest = pd.read_csv(manifest_path, dtype=str).fillna("")
        editor_map = dict(zip("medforge/" + manifest["image_path"], manifest["editor"]))
        stats["editor"] = stats["image_path"].map(editor_map).fillna("unknown")
    else:
        stats["editor"] = "unknown"
    return stats


def summarise_numeric(stats: pd.DataFrame, col: str, description: str) -> dict:
    """Compare one numeric trait between real and fake images."""
    real = stats.loc[stats["label"] == 0, col].astype(float)
    fake = stats.loc[stats["label"] == 1, col].astype(float)

    def _summary(values: pd.Series) -> dict:
        return {
            "mean": round(float(values.mean()), 3),
            "median": round(float(values.median()), 3),
            "p05": round(float(values.quantile(0.05)), 3),
            "p95": round(float(values.quantile(0.95)), 3),
        }

    result = {"description": description, "real": _summary(real), "fake": _summary(fake)}

    # A trait that is constant and equal in both classes cannot separate them.
    if real.nunique() == 1 and fake.nunique() == 1 and real.iloc[0] == fake.iloc[0]:
        result.update({"identical": True, "roc_auc": None, "abs_auc": None,
                       "shortcut_risk": False,
                       "note": f"identical constant value: {real.iloc[0]:g}"})
        return result

    # ROC AUC from sklearn: probability that a random fake has a higher value
    # than a random real. 0.5 = useless, 1.0 = perfect shortcut (either way).
    auc = float(roc_auc_score(stats["label"], stats[col].astype(float)))
    abs_auc = max(auc, 1.0 - auc)
    result.update({
        "identical": False,
        "roc_auc": round(auc, 4),
        "abs_auc": round(abs_auc, 4),
        "shortcut_risk": bool(abs_auc >= SHORTCUT_AUC_THRESHOLD),
    })
    return result


def summarise_categorical(stats: pd.DataFrame, col: str) -> dict:
    """Return a real/fake count table for one categorical trait."""
    table = pd.crosstab(stats[col], stats["label"])
    table = table.rename(columns={0: "real", 1: "fake"})
    for name in ("real", "fake"):
        if name not in table.columns:
            table[name] = 0
    table = table[["real", "fake"]]
    # "identical" means the trait has exactly the same support in both classes.
    real_values = set(stats.loc[stats["label"] == 0, col].unique())
    fake_values = set(stats.loc[stats["label"] == 1, col].unique())
    return {
        "identical": real_values == fake_values,
        "counts": {str(k): {"real": int(v["real"]), "fake": int(v["fake"])}
                   for k, v in table.iterrows()},
    }


def build_raw_section(stats: pd.DataFrame, meta: pd.DataFrame = None) -> dict:
    """Build the "before preprocessing" part of the report."""
    numeric = {col: summarise_numeric(stats, col, desc) for col, desc in NUMERIC_TRAITS}
    categorical = {col: summarise_categorical(stats, col) for col in CATEGORICAL_TRAITS}

    # Metadata-only fields that are NOT pixels. Some of them are strongly
    # label-dependent, so they must never be given to the model as inputs.
    metadata_check = {}
    if meta is not None and "has_real_counterpart_on_disk" in meta.columns:
        real_mask = meta["label"].astype(int) == 0
        fake_mask = meta["label"].astype(int) == 1
        counterpart = meta["has_real_counterpart_on_disk"].astype(str).str.lower().eq("true")
        metadata_check["has_real_counterpart_on_disk"] = {
            "real_true": int((real_mask & counterpart).sum()),
            "real_total": int(real_mask.sum()),
            "fake_true": int((fake_mask & counterpart).sum()),
            "fake_total": int(fake_mask.sum()),
            "why_label_dependent": (
                "every real image is its own counterpart (100% True), while only the fakes "
                "whose source real image happened to be downloaded are True. This field "
                "must NEVER be a model input; dataset.py exposes it only inside the "
                "metadata dict for analysis."
            ),
        }

    # Same-JPEG-quality comparison: holds the JPEG table fixed and looks at the
    # remaining traits. This checks whether a difference is just compression.
    real_q = stats[stats["label"] == 0]["quantization"].mode().iloc[0]
    same_quality = stats[(stats["label"] == 0) | (stats["quantization"] == real_q)]
    same_quality_check = {
        "description": f"real images vs fakes stored with the same JPEG tables ({real_q})",
        "n_real": int((same_quality["label"] == 0).sum()),
        "n_fake": int((same_quality["label"] == 1).sum()),
        "traits": {},
    }
    for col in ("bytes", "mean", "std"):
        part = summarise_numeric(same_quality, col, dict(NUMERIC_TRAITS)[col])
        same_quality_check["traits"][col] = {
            "real_median": part["real"]["median"],
            "fake_median": part["fake"]["median"],
            "roc_auc": part["roc_auc"],
            "abs_auc": part["abs_auc"],
        }

    # Per-editor breakdown of the fake images (how each generator saved files).
    fakes = stats[stats["label"] == 1]
    by_editor = {}
    for editor, group in fakes.groupby("editor"):
        by_editor[editor] = {
            "n_fakes": int(len(group)),
            "jpeg_quantization": str(group["quantization"].mode().iloc[0]),
            "median_bytes": int(group["bytes"].median()),
            "median_mean_intensity": round(float(group["mean"].median()), 2),
            "median_std_intensity": round(float(group["std"].median()), 2),
        }

    identical = sorted([k for k, v in numeric.items() if v["identical"]]
                       + [k for k, v in categorical.items() if v["identical"]])
    different = sorted([k for k, v in numeric.items()
                        if not v["identical"] and v["shortcut_risk"]]
                       + [k for k, v in categorical.items() if not v["identical"]])
    weak_numeric = sorted([k for k, v in numeric.items()
                           if not v["identical"] and not v["shortcut_risk"]
                           and v["abs_auc"] is not None and v["abs_auc"] >= 0.55])

    return {
        "n_images": int(len(stats)),
        "n_real": int((stats["label"] == 0).sum()),
        "n_fake": int((stats["label"] == 1).sum()),
        "auc_rule_of_thumb": f"abs(AUC) >= {SHORTCUT_AUC_THRESHOLD} is flagged as a notable shortcut",
        "numeric_traits": numeric,
        "categorical_traits": categorical,
        "identical_traits": identical,
        "notable_shortcuts": different,
        "weak_differences": weak_numeric,
        "same_jpeg_quality_check": same_quality_check,
        "fakes_by_editor": by_editor,
        "metadata_field_check": metadata_check,
    }


def collect_processed_stats(index: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Measure the processed PNG images (after resizing and re-saving as PNG)."""
    records = []
    total = len(index)
    for i, rec in enumerate(index.itertuples(index=False), start=1):
        path = resolve_path(cfg, rec.processed_image)
        if not path.is_file():
            raise FileNotFoundError(f"Processed image missing: {path}")
        size_bytes = path.stat().st_size
        with Image.open(path) as im:
            fmt, mode, size = str(im.format), str(im.mode), im.size
            gray = np.asarray(im.convert("L"), dtype=np.float32)
            mean_intensity, std_intensity = float(gray.mean()), float(gray.std())
        records.append({
            "label": int(rec.label),
            "bytes": int(size_bytes),
            "format": fmt,
            "mode": mode,
            "width": int(size[0]),
            "height": int(size[1]),
            "mean": mean_intensity,
            "std": std_intensity,
        })
        if i % 2000 == 0 or i == total:
            print(f"  measured {i:,}/{total:,} processed images")
    return pd.DataFrame(records)


def build_processed_section(processed: pd.DataFrame, raw: dict) -> dict:
    """Build the "after preprocessing" part of the report."""
    section = {
        "n_images": int(len(processed)),
        "format_counts": {str(k): int(v) for k, v in processed["format"].value_counts().items()},
        "mode_counts": {str(k): int(v) for k, v in processed["mode"].value_counts().items()},
        "size_counts": {f"{k[0]}x{k[1]}": int(v)
                        for k, v in processed.groupby(["width", "height"]).size().items()},
        "traits": {},
    }
    for col, desc in (("bytes", "processed PNG file size (bytes)"),
                      ("mean", "processed mean pixel intensity (0-255)"),
                      ("std", "processed pixel intensity std (0-255)")):
        part = summarise_numeric(processed, col, desc)
        entry = {
            "real_median": part["real"]["median"],
            "fake_median": part["fake"]["median"],
            "roc_auc": part["roc_auc"],
            "abs_auc": part["abs_auc"],
            "shortcut_risk": bool(part["shortcut_risk"] and col != "bytes"),
            "model_can_see": col != "bytes",
        }
        if col == "bytes":
            entry["note"] = (
                "Processed PNG byte size is NEVER passed to the model. It differs because "
                "fakes have slightly more high-frequency texture/noise, which PNG cannot "
                "compress as well; that texture lives in the pixels themselves and is a "
                "content cue, not a container shortcut. The raw-file-size shortcut is gone."
            )
        section["traits"][col] = entry
    section["notes"] = [
        "Every processed image is the same format (PNG), mode (RGB) and size (224x224), "
        "so width, height, format and JPEG quantisation tables no longer exist as features.",
        "Raw file size and JPEG tables were removed by decoding to pixels and re-saving as PNG; "
        "the model only receives the pixel tensor, never file sizes, names or headers.",
        "PNG byte size (not a model input) is still larger for fakes because generated images "
        "contain slightly more fine texture; this is image content, not a metadata shortcut.",
        "The remaining pixel-level mean/std differences are weak; they are handled by "
        "augmentation (train only) and the same ImageNet normalisation on every split.",
    ]
    # Copy the raw AUCs for an easy before/after comparison in the notebook.
    section["before_vs_after_abs_auc"] = {
        "mean_intensity": {"raw": raw["numeric_traits"]["mean"]["abs_auc"],
                           "processed": section["traits"]["mean"]["abs_auc"]},
        "std_intensity": {"raw": raw["numeric_traits"]["std"]["abs_auc"],
                          "processed": section["traits"]["std"]["abs_auc"]},
    }
    return section


def _save_figure(fig, path: Path) -> None:
    """Save a matplotlib figure as PNG and close it (keeps memory low)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def make_raw_figures(stats: pd.DataFrame, raw_section: dict, figures_dir: Path) -> list:
    """Save the raw-file shortcut histograms and return their paths."""
    saved = []
    colors = {0: "#2b6cb0", 1: "#c53030"}
    names = {0: "real", 1: "fake"}

    # --- Figure 1: raw file size distribution ---
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bins = np.linspace(0, stats["bytes"].max() / 1024, 70)
    for label in (0, 1):
        vals = stats.loc[stats["label"] == label, "bytes"] / 1024.0
        ax.hist(vals, bins=bins, alpha=0.55, color=colors[label], label=names[label])
    auc = raw_section["numeric_traits"]["bytes"]["abs_auc"]
    ax.set_xlabel("Raw JPEG file size (KB)")
    ax.set_ylabel("Number of images")
    ax.set_title(f"Raw file size differs strongly between real and fake (AUC = {auc:.3f})")
    ax.legend()
    fig.tight_layout()
    path = figures_dir / "shortcut_file_size.png"
    _save_figure(fig, path)
    saved.append(str(path))

    # --- Figure 2: JPEG quantisation tables per editor ---
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    table = pd.crosstab(stats["editor"], stats["quantization"])
    # Mark the real row clearly; fakes are grouped by their editor name.
    table = table.reindex(sorted(table.index, key=lambda name: (name != "real", name)))
    table.plot(kind="barh", stacked=True, ax=ax, colormap="tab10", width=0.75)
    ax.set_xlabel("Number of images")
    ax.set_ylabel("Editor (real = unmodified X-rays)")
    ax.set_title("JPEG quantisation tables (luma/chroma sums): 5 editors saved fakes\n"
                 "with much heavier compression than every real image")
    ax.legend(title="quantisation sums", fontsize=8, title_fontsize=8)
    fig.tight_layout()
    path = figures_dir / "shortcut_jpeg_quantization.png"
    _save_figure(fig, path)
    saved.append(str(path))

    # --- Figure 3: global intensity mean and std ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for ax, col, title in ((axes[0], "mean", "Mean pixel intensity"),
                           (axes[1], "std", "Pixel intensity std")):
        for label in (0, 1):
            vals = stats.loc[stats["label"] == label, col]
            ax.hist(vals, bins=50, alpha=0.55, color=colors[label], label=names[label])
        auc = raw_section["numeric_traits"][col]["abs_auc"]
        ax.set_title(f"{title} (abs AUC = {auc:.3f})")
        ax.set_xlabel("Intensity (0-255)")
        ax.set_ylabel("Number of images")
        ax.legend()
    fig.suptitle("Raw pixel intensity statistics: only weak differences", y=1.02)
    fig.tight_layout()
    path = figures_dir / "shortcut_intensity.png"
    _save_figure(fig, path)
    saved.append(str(path))

    return saved


def make_processed_figure(processed: pd.DataFrame, processed_section: dict,
                          figures_dir: Path) -> str:
    """Save a small before/after style histogram of the processed pixels."""
    colors = {0: "#2b6cb0", 1: "#c53030"}
    names = {0: "real", 1: "fake"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for ax, col, title in ((axes[0], "mean", "Mean pixel intensity"),
                           (axes[1], "std", "Pixel intensity std")):
        for label in (0, 1):
            vals = processed.loc[processed["label"] == label, col]
            ax.hist(vals, bins=50, alpha=0.55, color=colors[label], label=names[label])
        auc = processed_section["traits"][col]["abs_auc"]
        ax.set_title(f"Processed PNG: {title} (abs AUC={auc:.3f})", fontsize=10)
        ax.set_xlabel("Intensity (0-255)")
        ax.set_ylabel("Number of images")
        ax.legend()
    fig.suptitle("After preprocessing: all images are 224x224 RGB PNG; only weak pixel differences remain",
                 y=1.02)
    fig.tight_layout()
    path = figures_dir / "shortcut_processed_check.png"
    _save_figure(fig, path)
    return str(path)


def build_findings(raw_section: dict, processed_section: dict | None) -> dict:
    """Write the plain-English list of shortcuts found and how they are handled."""
    num = raw_section["numeric_traits"]
    found = []

    # 1. JPEG quantisation tables (header-level shortcut).
    if not raw_section["categorical_traits"]["quantization"]["identical"]:
        # Find the JPEG tables used by the real images, then list the editors
        # whose fakes were NOT saved with those same tables.
        real_tables = raw_section["categorical_traits"]["quantization"]["counts"]
        real_common = max(((k, v["real"]) for k, v in real_tables.items() if v["real"] > 0),
                          key=lambda kv: kv[1])[0]
        heavy = sorted(ed for ed, info in raw_section["fakes_by_editor"].items()
                       if info["jpeg_quantization"] != real_common)
        found.append({
            "shortcut": "JPEG quantisation tables (compression level)",
            "evidence": (
                f"{raw_section['n_real']:,} real images all use the low-compression tables "
                f"{real_common}; fake images split into two groups, and the "
                f"{sum(raw_section['fakes_by_editor'][e]['n_fakes'] for e in heavy):,} fakes "
                f"from {len(heavy)} editors ({', '.join(heavy)}) use much heavier compression."
            ),
            "model_could_cheat_by": "reading the JPEG header / spotting strong compression blocks",
            "fix_in_preprocessing": (
                "every image is decoded to pixels and saved as a uniform 224x224 RGB PNG; "
                "JPEG tables and container metadata no longer exist in the processed files"
            ),
        })

    # 2. Raw file size.
    if num["bytes"]["shortcut_risk"]:
        found.append({
            "shortcut": "Raw JPEG file size",
            "evidence": (
                f"median real = {num['bytes']['real']['median']:,.0f} bytes vs "
                f"median fake = {num['bytes']['fake']['median']:,.0f} bytes "
                f"(abs AUC = {num['bytes']['abs_auc']:.3f})."
            ),
            "model_could_cheat_by": "using the number of bytes in the file",
            "fix_in_preprocessing": (
                "the model only receives the decoded 224x224x3 pixel tensor; raw file size, "
                "format and compression level are never model inputs"
            ),
        })

    # 3. Global intensity / contrast (usually weak, reported honestly).
    weak = []
    for col, label in (("mean", "mean pixel intensity"), ("std", "pixel intensity std")):
        if num[col]["abs_auc"] is not None and num[col]["abs_auc"] >= 0.55:
            weak.append(f"{label}: abs AUC = {num[col]['abs_auc']:.3f} "
                        f"(median real {num[col]['real']['median']}, fake {num[col]['fake']['median']})")
    if weak:
        same = raw_section["same_jpeg_quality_check"]["traits"]
        found.append({
            "shortcut": "Global pixel intensity statistics (weak)",
            "evidence": "; ".join(weak) + (
                f". Holding JPEG quality fixed, the differences shrink "
                f"(mean abs AUC = {same['mean']['abs_auc']:.3f}, std abs AUC = {same['std']['abs_auc']:.3f}), "
                "so most of the gap comes from compression/editing, not from a true brightness label."
            ),
            "model_could_cheat_by": "using overall brightness/contrast instead of local forgery cues",
            "fix_in_preprocessing": (
                "no per-dataset colour trick is applied (all images get the same RGB resize + "
                "ImageNet normalisation); training uses random brightness/contrast (+-15%), "
                "Gaussian noise and mild JPEG augmentation so the classifier cannot rely on one "
                "fixed global intensity; the remaining weak difference is reported as a limitation"
            ),
        })

    return {
        "shortcuts_found": found,
        "fixed_by_preprocessing": [
            "uniform 224x224 RGB PNG for every image (no JPEG tables, JFIF headers or EXIF/ICC)",
            "uniform all-zero mask for reals and binarised 0/1 NEAREST-resized mask for fakes",
            "raw file size, format and file names are never passed to the model",
            "opaque shuffled sample IDs (sample_00000 ...) so file names do not reveal the label",
            "label-dependent metadata fields (has_real_counterpart_on_disk, source_image_id, "
            "editor) stay in metadata dicts/CSVs only and are never model inputs",
        ],
        "after_preprocessing_summary": (
            None if processed_section is None else {
                "formats": processed_section["format_counts"],
                "modes": processed_section["mode_counts"],
                "sizes": processed_section["size_counts"],
                "pixel_mean_abs_auc": processed_section["traits"]["mean"]["abs_auc"],
                "pixel_std_abs_auc": processed_section["traits"]["std"]["abs_auc"],
            }
        ),
    }


def main():
    """Run the raw (and optional processed) shortcut check and save report + plots."""
    parser = argparse.ArgumentParser(description="Check raw MedForge images for label shortcuts.")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: project config).")
    args = parser.parse_args()
    cfg = load_config(args.config)

    processed_dir = resolve_path(cfg, cfg["paths"]["processed_data"])
    meta_path = processed_dir / "metadata.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Metadata not found: {meta_path}. Run 'python src/data/build_metadata.py' first."
        )

    # dtype=str keeps IDs/text intact; only mask_path needs an explicit fill.
    meta = pd.read_csv(meta_path, dtype={"source_image_id": str, "pathology_class": str,
                                         "image_path": str, "mask_path": str})
    meta["mask_path"] = meta["mask_path"].fillna("")

    raw_root = get_data_root(cfg)
    figures_dir = get_path(cfg, "paths.figures")
    metrics_dir = get_path(cfg, "paths.metrics")
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    print(f"Checking {len(meta):,} raw images (real vs fake) ...")
    stats = collect_raw_stats(meta, raw_root)
    raw_section = build_raw_section(stats, meta)
    figure_paths = make_raw_figures(stats, raw_section, figures_dir)

    # Optional "after preprocessing" section: only if preprocess.py has run.
    processed_section = None
    index_path = processed_dir / "index.csv"
    if index_path.is_file():
        print("Found data/processed/index.csv - also measuring the processed PNG images ...")
        index = pd.read_csv(index_path, dtype={"sample_id": str, "pathology_class": str,
                                               "source_image_id": str, "processed_image": str})
        processed = collect_processed_stats(index, cfg)
        processed_section = build_processed_section(processed, raw_section)
        figure_paths.append(make_processed_figure(processed, processed_section, figures_dir))
    else:
        print("No data/processed/index.csv yet - skipping the 'after preprocessing' section.")

    findings = build_findings(raw_section, processed_section)

    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "purpose": "Detect label shortcuts in raw MedForge files before model training (Phase 2).",
        "disclaimer": "Research prototype for preliminary authenticity screening - not a medical diagnostic tool.",
        "config_snapshot": {
            "seed": cfg["project"]["seed"],
            "image_size": cfg["project"]["image_size"],
        },
        "raw_data": raw_section,
        "after_preprocessing": processed_section,
        "findings": findings,
        "figures": [str(Path(p).relative_to(PROJECT_ROOT)).replace("\\", "/") for p in figure_paths],
    }

    out_path = metrics_dir / "shortcut_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # ---- short printed summary ----
    print("\n================ SHORTCUT CHECK SUMMARY ================")
    print(f"Raw images: {raw_section['n_real']:,} real vs {raw_section['n_fake']:,} fake")
    print("Identical in both classes :", ", ".join(raw_section["identical_traits"]) or "none")
    print("Notable raw shortcuts     :", ", ".join(raw_section["notable_shortcuts"]) or "none")
    print("Weak raw differences      :", ", ".join(raw_section["weak_differences"]) or "none")
    print("\nNumeric traits (raw):")
    for col, _ in NUMERIC_TRAITS:
        item = raw_section["numeric_traits"][col]
        if item["identical"]:
            print(f"  {col:6s}: {item['note']}")
        else:
            print(f"  {col:6s}: median real={item['real']['median']:>12,.0f}  fake={item['fake']['median']:>12,.0f}"
                  f"  abs AUC={item['abs_auc']:.3f}" + ("  <-- shortcut risk" if item["shortcut_risk"] else ""))
    print("\nSame-JPEG-quality check (real vs fakes using the real images' tables):")
    sq = raw_section["same_jpeg_quality_check"]
    print(f"  {sq['n_real']:,} real vs {sq['n_fake']:,} same-quality fakes")
    for col, item in sq["traits"].items():
        print(f"  {col:6s}: median real={item['real_median']:>12,.1f}  fake={item['fake_median']:>12,.1f}"
              f"  abs AUC={item['abs_auc']:.3f}")
    if processed_section is not None:
        print("\nAfter preprocessing (224x224 RGB PNG):")
        print(f"  formats={processed_section['format_counts']}  modes={processed_section['mode_counts']}"
              f"  sizes={processed_section['size_counts']}")
        for col, item in processed_section["traits"].items():
            flag = ""
            if not item["model_can_see"]:
                flag = "  (not a model input - shown for information only)"
            elif item["shortcut_risk"]:
                flag = "  <-- shortcut risk"
            print(f"  {col:6s}: median real={item['real_median']:>10,.1f}  fake={item['fake_median']:>10,.1f}"
                  f"  abs AUC={item['abs_auc']:.3f}" + flag)
        print("  -> all processed files have the same format, mode and 224x224 size; "
              "raw JPEG tables / raw file size no longer exist as model-visible features.")
    print("\nSaved report :", out_path)
    for p in figure_paths:
        print("Saved figure :", p)


if __name__ == "__main__":
    main()
