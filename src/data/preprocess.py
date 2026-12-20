"""
preprocess.py - turn raw MedForge images and masks into uniform 224x224 PNGs.

WHAT IT DOES (for every row of data/processed/metadata.csv):
  image : raw JPEG (1024x1024 RGB) -> RGB -> resize to image_size (224x224)
          -> saved as data/processed/images/<sample_id>.png   (lossless PNG)
  mask  : fake images : raw mask PNG (0/255, 1024x1024) -> resize with NEAREST
          interpolation to 224x224 -> binarise to 0/1 -> saved as
          data/processed/masks/<sample_id>.png
          real images : an all-zero 224x224 mask is saved instead (so every
          sample has an image + mask pair with the same shape).
  check : every saved image and mask is re-opened and checked:
            - image is RGB PNG, mask is PNG with values only 0 or 1
            - mask height/width EQUAL image height/width (224x224)
            - fake masks are not empty; real masks are completely zero

WHY PNG FOR EVERYTHING:
  shortcut_check.py found that raw real and fake JPEG files differ in JPEG
  quantisation tables and file size. Decoding every image to pixels and
  re-saving all of them in the same lossless format removes those file-level
  shortcuts. All images become 224x224x3 and all masks 224x224x1.

SAMPLE IDS:
  <sample_id> is an opaque name such as "sample_00042". IDs are handed out in
  a shuffled order (seed from config.yaml), so neither the file name nor the
  order of files tells you whether an image is real or fake. (The raw manifest
  lists all 4,000 reals first and all 4,000 fakes after them.)

OUTPUTS:
  data/processed/images/<sample_id>.png
  data/processed/masks/<sample_id>.png
  data/processed/index.csv   (sample_id -> label, class, group, raw + processed paths)

SAFE TO RE-RUN: images/masks that already exist are skipped (then re-verified),
and every file is written to a temporary name before being moved into place,
so an interrupted run never leaves a half-written PNG behind.

Preliminary screening research only - not a medical diagnostic tool.

HOW TO RUN:
    python src/data/build_metadata.py     # first, creates data/processed/metadata.csv
    python src/data/preprocess.py
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Make "from src... import ..." work when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image

from src.utils.config import (
    get_data_root,
    get_project_root,
    load_config,
    resolve_path,
)

# Columns of data/processed/index.csv, in order. mask_area_pixels is the number
# of foreground (1) pixels in the 224x224 processed mask (0 for real images).
INDEX_COLUMNS = [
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


def _project_relative(cfg: dict, path: Path) -> str:
    """Return path relative to the project root as POSIX text when possible."""
    path = Path(path).resolve()
    try:
        return path.relative_to(get_project_root().resolve()).as_posix()
    except ValueError:
        # Path lies outside the project (e.g. a custom absolute folder):
        # keep the full path so it still resolves correctly.
        return path.as_posix()


def build_index(metadata: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Assign opaque sample_ids in shuffled order and processed file paths.

    Shuffling with the configured seed breaks the raw manifest order
    (all reals first, then all fakes), so sample_00000 -> sample_07999 carry
    no label information.
    """
    seed = int(cfg["project"]["seed"])
    image_subdir = cfg["preprocess"]["images_subdir"]
    mask_subdir = cfg["preprocess"]["masks_subdir"]
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_data"])

    # rng.permutation returns a shuffled list of row positions 0..N-1.
    order = np.random.default_rng(seed).permutation(len(metadata))
    rows = []
    for new_pos, old_pos in enumerate(order):
        rec = metadata.iloc[int(old_pos)]
        sample_id = f"sample_{new_pos:05d}"
        image_out = processed_dir / image_subdir / f"{sample_id}.png"
        mask_out = processed_dir / mask_subdir / f"{sample_id}.png"
        rows.append({
            "sample_id": sample_id,
            "label": int(rec["label"]),
            "pathology_class": str(rec["pathology_class"]),
            "source_image_id": str(rec["source_image_id"]),
            "has_real_counterpart_on_disk": bool(rec["has_real_counterpart_on_disk"]),
            "raw_image_path": str(rec["image_path"]),
            "raw_mask_path": str(rec["mask_path"]) if str(rec["mask_path"]) else "",
            "processed_image": _project_relative(cfg, image_out),
            "processed_mask": _project_relative(cfg, mask_out),
            "mask_area_pixels": 0,  # filled in by the verification pass below
        })
    return pd.DataFrame(rows, columns=INDEX_COLUMNS)


def _atomic_save_png(pil_image: Image.Image, out_path: Path, compress_level: int) -> None:
    """Save a PNG to a temporary file first, then move it into place.

    If the process is killed mid-save, only a .tmp file is left behind and
    the real output file never looks finished when it is not.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    pil_image.save(tmp_path, format="PNG", compress_level=int(compress_level))
    os.replace(tmp_path, out_path)


def _convert_one(task: dict):
    """Worker: resize one image + mask pair and save both as PNG.

    Returns (sample_id, mask_area_pixels, error_message). error_message is an
    empty string on success; the caller collects any failures and stops with
    a clear list instead of silently skipping samples.
    """
    sample_id = task["sample_id"]
    try:
        size = int(task["image_size"])
        compress_level = int(task["compress_level"])
        is_fake = bool(task["is_fake"])

        raw_image_path = Path(task["raw_image_path"])
        out_image_path = Path(task["out_image_path"])
        out_mask_path = Path(task["out_mask_path"])

        # ---------- image: decode -> RGB -> 224x224 -> PNG ----------
        with Image.open(raw_image_path) as raw_image:
            raw_size = raw_image.size  # e.g. (1024, 1024), needed for the mask check
            image = raw_image.convert("RGB")
        if image.size != (size, size):
            # LANCZOS is a high-quality downscaling filter (PIL's resize is
            # antialiased, so a 1024 -> 224 resize does not alias badly).
            image = image.resize((size, size), Image.Resampling.LANCZOS)
        _atomic_save_png(image, out_image_path, compress_level)

        # ---------- mask: resize with NEAREST, binarise, PNG (0/1) ----------
        if is_fake:
            raw_mask_path = Path(task["raw_mask_path"])
            with Image.open(raw_mask_path) as raw_mask:
                mask = raw_mask.convert("L")
                # The raw mask must describe the same 1024x1024 pixels as its
                # fake image before we resize both independently.
                if mask.size != raw_size:
                    return sample_id, -1, (
                        f"raw mask size {mask.size} != raw image size {raw_size} for {raw_mask_path}"
                    )
            if mask.size != (size, size):
                # NEAREST copies real mask pixels (no new gray values), so a
                # binary 0/255 mask stays binary after resizing.
                mask = mask.resize((size, size), Image.Resampling.NEAREST)
            # Binarise: >= 128 becomes 1 (foreground), everything else 0.
            # Values in the saved processed mask are therefore strictly 0 or 1.
            mask_array = (np.asarray(mask, dtype=np.uint8) >= 128).astype(np.uint8)
        else:
            # Real images have no forgery mask: use an all-zero mask.
            mask_array = np.zeros((size, size), dtype=np.uint8)

        mask_image = Image.fromarray(mask_array, mode="L")
        _atomic_save_png(mask_image, out_mask_path, compress_level)
        return sample_id, int(mask_array.sum()), ""
    except Exception as exc:  # noqa: BLE001 - report the failing sample clearly
        return sample_id, -1, f"{type(exc).__name__}: {exc}"


def _verify_one(task: dict):
    """Worker: re-open a processed image + mask pair and check it.

    Checks: both exist and are PNG; image is RGB; mask is L; BOTH have exactly
    the configured image_size shape (height == width == image_size) and the
    SAME (height, width); mask pixels are only 0 or 1.

    Returns (sample_id, mask_area_pixels, error_message).
    """
    sample_id = task["sample_id"]
    try:
        size = int(task["image_size"])
        image_path = Path(task["processed_image"])
        mask_path = Path(task["processed_mask"])

        if not image_path.is_file():
            return sample_id, -1, f"processed image missing: {image_path}"
        if not mask_path.is_file():
            return sample_id, -1, f"processed mask missing: {mask_path}"

        with Image.open(image_path) as im:
            image_format, image_mode, image_size = im.format, im.mode, im.size
            im.load()  # fully decode to catch truncated/corrupt PNGs
        with Image.open(mask_path) as mk:
            mask_format, mask_mode, mask_size = mk.format, mk.mode, mk.size
            mask_array = np.asarray(mk)  # decoding also catches corrupt PNGs

        if image_format != "PNG" or image_mode != "RGB":
            return sample_id, -1, f"image is {image_format}/{image_mode}, expected PNG/RGB"
        if mask_format != "PNG" or mask_mode != "L":
            return sample_id, -1, f"mask is {mask_format}/{mask_mode}, expected PNG/L"
        if image_size != (size, size):
            return sample_id, -1, f"image shape {image_size}, expected {(size, size)}"
        if mask_size != (size, size):
            return sample_id, -1, f"mask shape {mask_size}, expected {(size, size)}"
        # The explicit "mask shape equals image shape" check requested for Phase 2.
        if mask_array.shape != (image_size[1], image_size[0]):
            return sample_id, -1, (
                f"mask height/width {mask_array.shape} != image height/width "
                f"{(image_size[1], image_size[0])}"
            )
        unique_values = set(np.unique(mask_array).tolist())
        if not unique_values.issubset({0, 1}):
            return sample_id, -1, f"mask contains values other than 0/1: {sorted(unique_values)}"

        return sample_id, int((mask_array > 0).sum()), ""
    except Exception as exc:  # noqa: BLE001 - report the failing sample clearly
        return sample_id, -1, f"{type(exc).__name__}: {exc}"


def _run_pool(worker, tasks: list, num_workers: int, label: str) -> list:
    """Run a worker function over tasks in parallel and return (sid, area, error)."""
    if not tasks:
        return []
    results = []
    total = len(tasks)
    # chunksize keeps IPC overhead low; processes return small tuples only.
    with ProcessPoolExecutor(max_workers=max(1, num_workers)) as pool:
        for i, result in enumerate(pool.map(worker, tasks, chunksize=16), start=1):
            results.append(result)
            if i % 500 == 0 or i == total:
                print(f"  {label}: {i:,}/{total:,} done")
    return results


def run_preprocess(cfg: dict) -> pd.DataFrame:
    """Run the full preprocessing pipeline and return the processed index table."""
    t0 = time.time()
    size = int(cfg["project"]["image_size"])
    compress_level = int(cfg["preprocess"]["png_compress_level"])
    num_workers = int(cfg["preprocess"].get("num_workers", 4))

    processed_dir = resolve_path(cfg, cfg["paths"]["processed_data"])
    metadata_path = processed_dir / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadata not found: {metadata_path}. Run 'python src/data/build_metadata.py' first."
        )

    metadata = pd.read_csv(
        metadata_path,
        dtype={"source_image_id": str, "pathology_class": str,
               "image_path": str, "mask_path": str},
    )
    metadata["mask_path"] = metadata["mask_path"].fillna("")
    if not set(metadata["label"].astype(int).unique()).issubset({0, 1}):
        raise ValueError("metadata.csv labels must be only 0 (real) or 1 (fake).")

    raw_root = get_data_root(cfg).resolve()
    index = build_index(metadata, cfg)
    print(f"Metadata rows: {len(index):,}  |  image_size: {size}x{size}  |  workers: {num_workers}")

    # ---------- Step 1: convert every pair that is not already on disk ----------
    convert_tasks = []
    skipped = 0
    for rec in index.itertuples(index=False):
        out_image = resolve_path(cfg, rec.processed_image)
        out_mask = resolve_path(cfg, rec.processed_mask)
        if out_image.is_file() and out_mask.is_file() and out_image.stat().st_size > 0 and out_mask.stat().st_size > 0:
            skipped += 1
            continue
        is_fake = int(rec.label) == 1
        if is_fake and not rec.raw_mask_path:
            raise ValueError(f"Fake sample without a raw mask path: {rec.sample_id}")
        convert_tasks.append({
            "sample_id": rec.sample_id,
            "image_size": size,
            "compress_level": compress_level,
            "is_fake": is_fake,
            "raw_image_path": str(raw_root / rec.raw_image_path),
            "raw_mask_path": str(raw_root / rec.raw_mask_path) if is_fake else "",
            "out_image_path": str(out_image),
            "out_mask_path": str(out_mask),
        })

    print(f"\nStep 1 - converting images + masks: {len(convert_tasks):,} to do, {skipped:,} already processed")
    t1 = time.time()
    convert_results = _run_pool(_convert_one, convert_tasks, num_workers, "converted")
    errors = [(sid, err) for sid, _, err in convert_results if err]
    if errors:
        preview = "\n  ".join(f"{sid}: {err}" for sid, err in errors[:10])
        raise RuntimeError(f"{len(errors)} image(s) failed during preprocessing, e.g.:\n  {preview}")
    if convert_tasks:
        print(f"  converted {len(convert_tasks):,} pairs in {time.time() - t1:.1f}s")

    # ---------- Step 2: verify EVERY processed pair (incl. previously skipped) ----------
    print("\nStep 2 - verifying every processed image + mask pair ...")
    t2 = time.time()
    verify_tasks = [{
        "sample_id": rec.sample_id,
        "image_size": size,
        "processed_image": str(resolve_path(cfg, rec.processed_image)),
        "processed_mask": str(resolve_path(cfg, rec.processed_mask)),
    } for rec in index.itertuples(index=False)]
    verify_results = _run_pool(_verify_one, verify_tasks, num_workers, "verified")
    errors = [(sid, err) for sid, _, err in verify_results if err]
    if errors:
        preview = "\n  ".join(f"{sid}: {err}" for sid, err in errors[:10])
        raise RuntimeError(f"{len(errors)} processed pair(s) failed verification, e.g.:\n  {preview}")

    area_by_id = {sid: area for sid, area, _ in verify_results}
    index["mask_area_pixels"] = index["sample_id"].map(area_by_id).astype(int)

    # Label-specific mask checks: fakes must have a non-empty mask; reals all zero.
    real_rows = index[index["label"] == 0]
    fake_rows = index[index["label"] == 1]
    if not (real_rows["mask_area_pixels"] == 0).all():
        raise RuntimeError("A real image got a non-empty mask.")
    empty_fakes = fake_rows[fake_rows["mask_area_pixels"] == 0]
    if len(empty_fakes) > 0:
        raise RuntimeError(
            f"{len(empty_fakes)} fake image(s) have an all-zero mask after resizing, e.g. "
            + ", ".join(empty_fakes["sample_id"].head(5).tolist())
        )
    print(f"  verified {len(index):,} pairs in {time.time() - t2:.1f}s")

    # ---------- Step 3: save the index table ----------
    index_path = processed_dir / "index.csv"
    tmp_index = processed_dir / "index.csv.tmp"
    index.to_csv(tmp_index, index=False, encoding="utf-8")
    os.replace(tmp_index, index_path)

    # ---------- Summary ----------
    print("\n================ PREPROCESS SUMMARY ================")
    print(f"Total samples        : {len(index):,}  (real={len(real_rows):,}, fake={len(fake_rows):,})")
    print(f"Converted this run   : {len(convert_tasks):,}  (skipped existing: {skipped:,})")
    print(f"Images               : RGB PNG, {size}x{size}  -> {processed_dir / cfg['preprocess']['images_subdir']}")
    print(f"Masks                : mode L PNG, 0/1, {size}x{size} -> {processed_dir / cfg['preprocess']['masks_subdir']}")
    print("Image/mask shape check: every mask has the same height/width as its image (0 failures)")
    areas = fake_rows["mask_area_pixels"]
    area_pct = 100.0 * areas / float(size * size)
    print(f"Fake masks non-empty : {len(fake_rows) - len(empty_fakes):,}/{len(fake_rows):,}")
    print(f"Fake mask area (px)  : min={areas.min():,}  median={int(areas.median()):,}  max={areas.max():,}"
          f"  (median {area_pct.median():.1f}% of the image)")
    print(f"Real masks           : all-zero ({len(real_rows):,}/{len(real_rows):,})")
    print(f"Index table          : {index_path}")
    print(f"Done in {time.time() - t0:.1f}s")
    print("\nNext steps: python src/data/shortcut_check.py  ->  python src/data/split.py")
    return index


def main():
    """Parse command-line options and run preprocessing."""
    parser = argparse.ArgumentParser(description="Resize MedForge images/masks to 224x224 PNGs for MediScan-RAG.")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: project config).")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_preprocess(cfg)


if __name__ == "__main__":
    main()
