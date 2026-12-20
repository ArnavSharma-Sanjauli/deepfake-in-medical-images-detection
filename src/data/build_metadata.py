"""
build_metadata.py - build the master metadata table for MediScan-RAG (Phase 2).

WHY THIS FILE EXISTS:
The raw manifest written in Phase 1 (data/raw/medforge/manifest.csv) is about
where files came from (editor, forgery type, explanation ...). For the next
steps we need ONE tidy table with exactly the facts every later script uses:
the image path, its label, its disease class, the source-image group, the
mask, the original pixel size, the file format, and whether the real "before"
image of a fake is actually on disk.

WHAT IT READS:
    data/raw/medforge/manifest.csv        (8,000 rows, written by download_medforge.py)
    the raw image files themselves        (only their headers: size + format)

WHAT IT WRITES:
    data/processed/metadata.csv with these columns:
      image_path                 raw image path relative to the raw-data root
                                 (e.g. "medforge/real/chest-xray/Atelectasis/s50000230.jpeg")
      label                      0 = real, 1 = fake
      pathology_class            the disease folder name (11 diseases + "normal")
      source_image_id            group key: the real image a fake was derived from
                                 (for real images: its own file stem)
      mask_path                  raw mask path relative to the raw-data root for fakes;
                                 EMPTY string for real images (they have no mask)
      original_width             image width in pixels  (from the file header)
      original_height            image height in pixels (from the file header)
      file_format                "JPEG" / "PNG" ... (from the file header)
      has_real_counterpart_on_disk
                                 True / False: does the real source image exist on disk?
                                 (for a real image: itself; for a fake: its source real image)

PATH CONVENTION: raw paths in this table are relative to the raw-data folder
(data/raw locally, or the Google Drive folder on Colab), so the table stays
valid when the data folder moves. Use get_data_root(cfg) / image_path to open
a raw file.

HOW TO RUN:
    python src/data/build_metadata.py
    python src/data/build_metadata.py --config path/to/config.yaml --out path/to/metadata.csv
"""

import argparse
import sys
from pathlib import Path

# Make "from src... import ..." work when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from PIL import Image, UnidentifiedImageError

from src.utils.config import get_data_root, get_dataset_dir, load_config, resolve_path

# The columns of the master metadata table, in the order they are written.
METADATA_COLUMNS = [
    "image_path",
    "label",
    "pathology_class",
    "source_image_id",
    "mask_path",
    "original_width",
    "original_height",
    "file_format",
    "has_real_counterpart_on_disk",
]


def read_image_header(path: Path):
    """Return (width, height, format) by reading only the image header.

    Image.open() reads the file header without decoding all pixels, so this
    is fast even for 1024x1024 images. The file is still fully checked later
    by preprocess.py (every image is decoded) and by the Phase 1 audit.
    """
    try:
        with Image.open(path) as im:
            return int(im.width), int(im.height), str(im.format)
    except (UnidentifiedImageError, OSError) as exc:
        raise RuntimeError(f"Cannot read image header of {path}: {exc}") from exc


def build_metadata(cfg: dict) -> pd.DataFrame:
    """Read the MedForge manifest and return the master metadata DataFrame."""
    raw_root = get_data_root(cfg)
    medforge_dir = get_dataset_dir(cfg, "medforge")
    manifest_path = medforge_dir / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. Run 'python src/data/download_medforge.py' first."
        )

    # dtype=str keeps IDs as text (never numbers); fillna("") turns missing cells into "".
    manifest = pd.read_csv(manifest_path, dtype=str).fillna("")
    print(f"Reading manifest: {manifest_path} ({len(manifest):,} rows)")

    raw_root = raw_root.resolve()
    rows = []
    missing_images = []
    for rec in manifest.itertuples(index=False):
        label = int(rec.label)
        image_file = medforge_dir / rec.image_path
        if not image_file.is_file():
            missing_images.append(rec.image_path)
            continue

        width, height, file_format = read_image_header(image_file)

        # Raw paths are stored relative to the raw-data root, e.g.
        # "medforge/real/chest-xray/Atelectasis/s50000230.jpeg".
        image_rel = (medforge_dir / rec.image_path).relative_to(raw_root).as_posix()
        mask_rel = ""
        if label == 1 and rec.mask_path:
            mask_rel = (medforge_dir / rec.mask_path).relative_to(raw_root).as_posix()
            if not (medforge_dir / rec.mask_path).is_file():
                missing_images.append(rec.mask_path)

        # Does the real "before" image (the fake's source) exist on disk?
        # For real images source_real_path equals the image's own path, so this
        # is True for every real image that exists. For fakes it is True only
        # for the subset whose source real image was also downloaded.
        counterpart_on_disk = (medforge_dir / rec.source_real_path).is_file()

        rows.append({
            "image_path": image_rel,
            "label": label,
            "pathology_class": rec.disease,
            "source_image_id": rec.source_image_id,
            "mask_path": mask_rel,
            "original_width": width,
            "original_height": height,
            "file_format": file_format,
            "has_real_counterpart_on_disk": bool(counterpart_on_disk),
        })

    if missing_images:
        # A manifest row without its file means the download is incomplete.
        # Fail loudly instead of silently training on a smaller dataset.
        preview = "\n  ".join(missing_images[:10])
        raise FileNotFoundError(
            f"{len(missing_images)} files listed in the manifest are missing on disk, e.g.:\n  {preview}\n"
            "Run 'python src/data/download_medforge.py' again to finish the download."
        )

    df = pd.DataFrame(rows, columns=METADATA_COLUMNS)
    df["label"] = df["label"].astype(int)
    df["has_real_counterpart_on_disk"] = df["has_real_counterpart_on_disk"].astype(bool)
    return df


def validate_metadata(df: pd.DataFrame) -> None:
    """Sanity checks that must hold before the table is saved."""
    # 1. Labels are only 0 and 1.
    assert set(df["label"].unique()).issubset({0, 1}), "label must contain only 0 and 1"
    # 2. No empty group keys.
    assert (df["source_image_id"].str.len() > 0).all(), "empty source_image_id found"
    # 3. Every fake has a mask path; no real image has one.
    fake_rows = df[df["label"] == 1]
    real_rows = df[df["label"] == 0]
    assert (fake_rows["mask_path"].str.len() > 0).all(), "a fake image has no mask_path"
    assert (real_rows["mask_path"] == "").all(), "a real image should not have a mask_path"
    # 4. No duplicated raw image paths.
    assert not df["image_path"].duplicated().any(), "duplicate image_path values found"
    # 5. All images are the same warm-up sanity check: at least non-zero size.
    assert (df["original_width"] > 0).all() and (df["original_height"] > 0).all()


def print_summary(df: pd.DataFrame) -> None:
    """Print a compact overview of the metadata table."""
    print("\n================ METADATA SUMMARY ================")
    print(f"Rows            : {len(df):,}")
    print(f"Real / Fake     : {int((df['label'] == 0).sum()):,} real, {int((df['label'] == 1).sum()):,} fake")
    print(f"Unique groups   : {df['source_image_id'].nunique():,} source_image_id groups")
    sizes = (df["original_width"].astype(str) + "x" + df["original_height"].astype(str)).value_counts()
    print(f"Sizes           : {sizes.to_dict()}")
    print(f"Formats         : {df['file_format'].value_counts().to_dict()}")
    print(f"Fakes with real source image on disk : "
          f"{int(df.loc[df['label'] == 1, 'has_real_counterpart_on_disk'].sum()):,} / {len(df[df['label'] == 1]):,}")

    table = pd.crosstab(df["pathology_class"], df["label"].map({0: "real", 1: "fake"}))
    table["total"] = table.sum(axis=1)
    print("\nImages per pathology class:")
    print(table.to_string())


def main():
    """Parse command-line options, build the metadata table and save it as CSV."""
    parser = argparse.ArgumentParser(description="Build data/processed/metadata.csv from the raw MedForge manifest.")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: project config).")
    parser.add_argument("--out", default=None, help="Output CSV path (default: <processed data>/metadata.csv).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_data"])
    out_path = Path(args.out) if args.out else processed_dir / "metadata.csv"

    df = build_metadata(cfg)
    validate_metadata(df)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    print_summary(df)
    print(f"\nSaved metadata: {out_path}")
    print("Next step: python src/data/shortcut_check.py")


if __name__ == "__main__":
    main()
