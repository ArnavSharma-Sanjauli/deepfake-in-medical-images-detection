"""
download_cxr_deepfake.py - download the optional CXR-Deepfake-Images dataset.

DOES "CXR-Deepfake-Images" EXIST?  YES.
  * Hugging Face: https://huggingface.co/datasets/AI4Med-Lab/CXR-Deepfake-Images
    (public, not gated, paper arXiv:2503.23149 "Fake-X-RayVerse").
  * License on the dataset card: "other" - read the card before using it.
  * Verified repository layout (file names and sizes from the Hugging Face API):
        train/Reports.csv, train/cxrirgen.zip, train/progemu.zip, train/qwen.zip
        test/Reports.csv,  test/cxrirgen.zip,  test/progemu.zip,  test/qwen.zip
    Total size about 2.7 GB (the two qwen.zip files alone are ~1.1 GB each).
  * Reports.csv has two columns: image_name, report (generated radiology report).
  * Each zip holds 1000 chest X-ray images for one generation method
    (CXR-IRGen, ProgEmu, Qwen editing pipeline). Example member path inside
    test/cxrirgen.zip: "cxrirgen/test_cxrirgen_01000.jpg".
    NOTE: the files are named ".jpg" but (checked on a real sample) the bytes
    are PNG, 256x256 RGB. Always open images with PIL/OpenCV, never trust the
    extension.
  * IMPORTANT: every image in this dataset is SYNTHETIC (generated). There are
    NO real images here. It is useful as an optional unseen-generator fake
    test set, not as a balanced dataset on its own.

WHAT THIS SCRIPT DOES:
  1. Downloads the selected split/method zips plus Reports.csv (from config).
  2. Extracts each zip into data/raw/cxr_deepfake/<split>/<method>/ and
     removes the zip afterwards to save disk space.
  3. Builds data/raw/cxr_deepfake/manifest.csv with one row per image:
         dataset, image_path, label(=1), class_name(=fake), split, generator,
         source_image_id, report
  4. Applies the max_images cap (round-robin over split x method, seeded), and
     deletes any extracted images beyond the cap.

HOW TO RUN:
    python src/data/download_cxr_deepfake.py                 # config defaults
    python src/data/download_cxr_deepfake.py --split train test --methods cxrirgen progemu
"""

import argparse
import random
import shutil
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import disable_progress_bars

from src.utils.config import get_dataset_dir, load_config
from src.utils.seed import set_seed

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MANIFEST_COLUMNS = [
    "dataset", "image_path", "label", "class_name",
    "split", "generator", "source_image_id", "report",
]


def extract_zip(zip_path: Path, dest_dir: Path) -> int:
    """Extract a zip into dest_dir, stripping a single top-level folder.

    The CXR-Deepfake zips store files as "<method>/<image>.jpg". We remove that
    first part so images land directly in dest_dir/<image>.jpg. Returns the
    number of files extracted. Unsafe names (".." or absolute paths) are skipped.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        # Only strip when every member sits inside the same single top folder.
        top_levels = {m.filename.split("/")[0] for m in members}
        strip_top = len(top_levels) == 1 and all("/" in m.filename for m in members)

        count = 0
        for member in members:
            name = member.filename
            # Ignore macOS resource forks and hidden files.
            if name.startswith("__MACOSX/") or Path(name).name.startswith("."):
                continue
            if strip_top:
                name = name.split("/", 1)[1]
            if not name:
                continue
            # Basic zip-slip protection: never write outside dest_dir.
            parts = Path(name).parts
            if ".." in parts or Path(name).is_absolute():
                continue

            target = dest_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def folder_has_images(folder: Path) -> bool:
    """Return True if the folder already contains at least one image file."""
    if not folder.exists():
        return False
    return any(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in folder.rglob("*"))


def download_method(repo_id: str, split: str, method: str, raw_dir: Path) -> Path:
    """Download and extract one split/method zip unless it is already extracted."""
    dest_dir = raw_dir / split / method
    if folder_has_images(dest_dir):
        print(f"[skip] {split}/{method} already extracted ({dest_dir})")
        return dest_dir

    zips_dir = raw_dir / "_zips"
    zips_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {split}/{method}.zip ...")
    zip_path = Path(hf_hub_download(
        repo_id=repo_id,
        filename=f"{split}/{method}.zip",
        repo_type="dataset",
        local_dir=str(zips_dir),
    ))
    n_files = extract_zip(zip_path, dest_dir)
    # The zip is no longer needed once extracted; removing it keeps Drive tidy.
    zip_path.unlink(missing_ok=True)
    print(f"[extract]  {split}/{method}: {n_files} files -> {dest_dir}")
    return dest_dir


def round_robin_pick(groups: dict, n: int, rng: random.Random) -> list:
    """Pick n items, taking one item from each group per round (fair coverage)."""
    keys = sorted(groups.keys())
    pools = {}
    for key in keys:
        pool = list(groups[key])
        rng.shuffle(pool)
        pools[key] = pool

    picked = []
    while len(picked) < n:
        progressed = False
        for key in keys:
            if pools[key] and len(picked) < n:
                picked.append(pools[key].pop())
                progressed = True
        if not progressed:
            break
    return picked


def main():
    """Parse command-line options, download/extract the chosen splits and write the manifest."""
    parser = argparse.ArgumentParser(description="Download the optional CXR-Deepfake-Images dataset from Hugging Face.")
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument("--split", nargs="+", default=None, help="Splits to download (default from config: test).")
    parser.add_argument("--methods", nargs="+", default=None,
                        help="Methods to download (default from config: cxrirgen progemu).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    ds_cfg = cfg["data"]["cxr_deepfake"]

    repo_id = ds_cfg["repo_id"]
    splits = args.split or list(ds_cfg.get("splits", ["test"]))
    methods = args.methods or list(ds_cfg.get("methods", ["cxrirgen", "progemu"]))
    max_images = int(ds_cfg.get("max_images", 0) or 0)

    raw_dir = get_dataset_dir(cfg, "cxr_deepfake")
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"Dataset folder: {raw_dir}")
    print(f"Plan: splits={splits}, methods={methods}, max_images={max_images or 'no cap'}")

    # ---- 1. Reports.csv (small) and the chosen zips -------------------------
    disable_progress_bars()
    for split in splits:
        # Reports.csv is small; download it into raw_dir/<split>/Reports.csv
        hf_hub_download(repo_id=repo_id, filename=f"{split}/Reports.csv",
                        repo_type="dataset", local_dir=str(raw_dir))

    # Extract zips one at a time (less disk/RAM pressure than all at once).
    for split in splits:
        for method in methods:
            download_method(repo_id, split, method, raw_dir)

    # ---- 2. Load the generated reports (image_name -> report text) ----------
    reports = {}
    for split in splits:
        csv_path = raw_dir / split / "Reports.csv"
        if csv_path.exists():
            table = pd.read_csv(csv_path)
            for row in table.itertuples(index=False):
                reports[str(row.image_name)] = str(row.report)

    # ---- 3. Scan extracted images and collect them by (split, method) --------
    groups = defaultdict(list)
    for split in splits:
        for method in methods:
            folder = raw_dir / split / method
            if not folder.exists():
                continue
            for image_path in sorted(folder.rglob("*")):
                if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                    groups[(split, method)].append(image_path)

    all_paths = [p for paths in groups.values() for p in paths]
    print(f"Extracted images found: {len(all_paths)}")

    # ---- 4. Apply the max_images cap (if needed) -----------------------------
    selected = all_paths
    if max_images > 0 and len(all_paths) > max_images:
        rng = random.Random(cfg["project"]["seed"])
        selected = round_robin_pick(groups, max_images, rng)
        keep = {p.resolve() for p in selected}
        removed = 0
        for path in all_paths:
            if path.resolve() not in keep:
                path.unlink()         # delete images beyond the cap to free disk
                removed += 1
        print(f"Cap applied: kept {len(selected)} of {len(all_paths)} images (removed {removed} files)")
        selected_set = keep
    else:
        selected_set = {p.resolve() for p in selected}

    # ---- 5. Build and save the manifest -------------------------------------
    rows = []
    for (split, method), paths in sorted(groups.items()):
        for image_path in paths:
            if image_path.resolve() not in selected_set:
                continue
            rows.append({
                "dataset": "cxr_deepfake",
                "image_path": image_path.relative_to(raw_dir).as_posix(),
                "label": 1,                     # every image here is generated
                "class_name": "fake",
                "split": split,
                "generator": method,
                "source_image_id": "",          # not provided by the dataset
                "report": reports.get(image_path.name, ""),
            })

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    manifest_path = raw_dir / "manifest.csv"
    df.to_csv(manifest_path, index=False)

    print(f"\nManifest saved: {manifest_path}")
    print(f"Images in manifest: {len(df)}")
    if len(df):
        print("Images per (split, generator):")
        for (split, generator), count in df.groupby(["split", "generator"]).size().items():
            print(f"  {split:5s} {generator:10s} {count}")
    print("\nReminder: CXR-Deepfake-Images is 100% synthetic (no real images).")
    print("Next step: python src/data/audit.py")


if __name__ == "__main__":
    main()
