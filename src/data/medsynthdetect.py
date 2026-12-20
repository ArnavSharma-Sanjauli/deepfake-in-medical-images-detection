"""
medsynthdetect.py - read the MedSynthDetect dataset and build a manifest CSV.

WHAT IS MedSynthDetect?
  * Mendeley Data, DOI 10.17632/3vjbk4rw2x.1 (CC BY 4.0)
  * Page: https://data.mendeley.com/datasets/3vjbk4rw2x/1
  * It has 512x512 PNG images generated with ChatGPT and real images collected
    from public sources, in six folders (verified from the official page):
        X-ray        real X-ray            (500 images)
        AI_X-ray     ChatGPT-generated     (500 images)
        CT Scan      real CT               (500 images)
        AI_CT Scan   ChatGPT-generated     (500 images)
        MRI          real MRI              (496 images)
        AI_MRI       ChatGPT-generated     (385 images)
  * Images are numbered sequentially (1.png, 2.png, ...). There are NO patient
    IDs and NO source-image IDs, and there are NO localisation masks.
  * Mendeley requires a manual browser download; we do not automate it (the
    direct file endpoint returned HTTP 403 during our checks). See
    docs/MANUAL_DATA_STEPS.md for the numbered manual steps.

WHAT THIS FILE DOES:
  It does NOT download anything. After you place the extracted folders at
  data/raw/medsynthdetect/, run this script to scan the six folders and write
  data/raw/medsynthdetect/manifest.csv with one row per image:
      dataset, image_path, label, class_name, modality, generator,
      source_image_id, folder
  The folder names are matched case-insensitively and ignore spaces,
  underscores and hyphens, so "AI_X-ray", "AI X-ray" and "ai-xray" all work.

HOW TO RUN:
    python src/data/medsynthdetect.py
    python src/data/medsynthdetect.py --root "D:/data/medsynthdetect"
"""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.utils.config import get_data_root, load_config

# Image file extensions we treat as samples (MedSynthDetect uses PNG).
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

# Folder name (after normalisation) -> what it contains.
# label: 0 = real, 1 = fake (AI-generated).
FOLDER_INFO = {
    "xray":    {"label": 0, "class_name": "real", "modality": "xray", "generator": "real"},
    "aixray":  {"label": 1, "class_name": "fake", "modality": "xray", "generator": "chatgpt"},
    "ctscan":  {"label": 0, "class_name": "real", "modality": "ct",   "generator": "real"},
    "aictscan": {"label": 1, "class_name": "fake", "modality": "ct",  "generator": "chatgpt"},
    "mri":     {"label": 0, "class_name": "real", "modality": "mri",  "generator": "real"},
    "aimri":   {"label": 1, "class_name": "fake", "modality": "mri",  "generator": "chatgpt"},
}

MANIFEST_COLUMNS = [
    "dataset", "image_path", "label", "class_name",
    "modality", "generator", "source_image_id", "folder",
]


def normalise_folder_name(name: str) -> str:
    """Lower-case a folder name and remove spaces, underscores and hyphens.

    Examples: "AI_X-ray" -> "aixray", "CT Scan" -> "ctscan", "AI_CT Scan" -> "aictscan".
    """
    for char in (" ", "_", "-", "."):
        name = name.replace(char, "")
    return name.strip().lower()


def find_class_folders(root: Path) -> dict:
    """Find the six MedSynthDetect folders anywhere inside root.

    Returns a dict {normalised_name: Path}. We walk the tree but do not
    descend into a folder once it is recognised (so nested sub-folders do not
    confuse us). This tolerates archives that unzip into an extra top folder.
    """
    root = Path(root)
    if not root.exists():
        return {}

    found = {}
    for current_dir, sub_dirs, _files in os.walk(root):
        current_path = Path(current_dir)
        key = normalise_folder_name(current_path.name)
        if key in FOLDER_INFO and key not in found:
            found[key] = current_path
            sub_dirs[:] = []          # recognised folder - do not go deeper
            continue
        # Skip hidden/system folders such as .ipynb_checkpoints or __MACOSX.
        sub_dirs[:] = [d for d in sub_dirs if not d.startswith(".") and d != "__MACOSX"]
    return found


def classify_relative_path(rel_parts) -> dict | None:
    """Return FOLDER_INFO (+ the matched folder name) for a relative path.

    rel_parts is a sequence of folder/file names, e.g.
    ("MedSynthDetect", "AI_X-ray", "1.png"). Returns None if no folder matches.
    """
    for part in rel_parts[:-1]:       # the file name itself is never a folder
        key = normalise_folder_name(part)
        if key in FOLDER_INFO:
            info = dict(FOLDER_INFO[key])
            info["folder"] = part     # keep the original folder name, e.g. "AI_X-ray"
            return info
    return None


def build_manifest(root: Path) -> pd.DataFrame:
    """Scan the six folders under root and return a manifest DataFrame."""
    root = Path(root)
    folders = find_class_folders(root)

    missing = [name for name in FOLDER_INFO if name not in folders]
    if len(folders) == 0:
        raise FileNotFoundError(
            f"No MedSynthDetect folders found under {root}. Expected six folders: "
            "X-ray, AI_X-ray, CT Scan, AI_CT Scan, MRI, AI_MRI. "
            "Follow docs/MANUAL_DATA_STEPS.md first."
        )
    if missing:
        print(f"WARNING: {len(missing)} of 6 folders are missing: {missing}")

    rows = []
    for key in sorted(folders):
        folder_path = folders[key]
        info = FOLDER_INFO[key]
        # rglob finds images even if a folder has an extra nested directory.
        for image_path in sorted(folder_path.rglob("*")):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            rel_path = image_path.relative_to(root).as_posix()
            rows.append({
                "dataset": "medsynthdetect",
                "image_path": rel_path,
                "label": info["label"],
                "class_name": info["class_name"],
                "modality": info["modality"],
                "generator": info["generator"],
                # Only a sequential number exists (e.g. "1"); there is no patient ID.
                "source_image_id": image_path.stem,
                "folder": folder_path.name,
            })

    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def save_manifest(df: pd.DataFrame, out_csv: Path) -> None:
    """Save the manifest as a CSV file (creating parent folders if needed)."""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)


def main():
    """Parse command-line options, scan the six folders and write manifest.csv."""
    parser = argparse.ArgumentParser(description="Build a manifest for the manually downloaded MedSynthDetect dataset.")
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument("--root", default=None, help="Folder containing the six MedSynthDetect folders.")
    parser.add_argument("--out", default=None, help="Where to write manifest.csv.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = Path(args.root) if args.root else get_data_root(cfg) / cfg["data"]["medsynthdetect"]["local_dir"]
    out_csv = Path(args.out) if args.out else root / "manifest.csv"

    print(f"Scanning MedSynthDetect folder: {root}")
    df = build_manifest(root)
    save_manifest(df, out_csv)

    print(f"Manifest saved: {out_csv}")
    print(f"Images found : {len(df)}")
    if len(df):
        counts = df.groupby(["folder", "class_name"]).size()
        print("Images per folder:")
        for (folder, class_name), count in counts.items():
            print(f"  {folder:14s} ({class_name:4s}) {count}")
        print(f"Totals: real={int((df['label'] == 0).sum())}, fake={int((df['label'] == 1).sum())}")


if __name__ == "__main__":
    main()
