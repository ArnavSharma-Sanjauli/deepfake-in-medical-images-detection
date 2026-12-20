"""
download_medforge.py - download the chest X-ray part of MedForge-90K.

WHERE THE DATA COMES FROM (verified on the official sources):
  * GitHub repo (code + README): https://github.com/richardChenzhihui/ACL2026-MedForge
    The README points to Hugging Face as the canonical place where the full
    MedForge-90K benchmark is hosted (the GitHub repo itself does NOT hold the
    images). Dataset page: https://huggingface.co/datasets/RichardChenZH/MedForge-90K
  * Dataset card license: C-UDA (NOT CC BY 4.0). Research use only.
  * Repository layout on Hugging Face:
        real/chest-xray/<disease>/<source_id>.jpeg           (12,000 real images)
        real/gt/explanation/chest-xray/<disease>/<id>.txt     (real explanations)
        deepfake/<editor>/chest-xray-edit/<disease>/*.jpeg
        deepfake/<editor>/chest-xray-remove/<disease>/*.jpeg
        deepfake/<editor>/gt/bbox_mask/chest-xray-*/<disease>/*_bbox_mask.png
        deepfake/<editor>/gt/explanation/chest-xray-*/<disease>/*.txt
        dataset_mapping.json   <- 113 MB index with one record per image
  * Each record in dataset_mapping.json looks like:
        {
          "key": "deepfake/gemini/chest-xray-edit/Atelectasis/s50101829-...-edit.jpeg",
          "image_path": "deepfake/gemini/chest-xray-edit/...",
          "real_image_path": "real/chest-xray/Atelectasis/s50101829.jpeg",  # source image
          "mask_path": "deepfake/gemini/gt/bbox_mask/chest-xray-edit/..._bbox_mask.png",
          "explain_path": "deepfake/gemini/gt/explanation/...txt",
          "model": "gemini", "dataset": "chest-xray",
          "disease": "Atelectasis", "type": "edit"          # or "remove" / "real"
        }
    The "real" records have the same fields but no "real_image_path" and a
    mask_path of None. Verified counts for chest-xray: 12,000 real records and
    22,332 fake records (10 editors x {edit, remove}).

WHAT THIS SCRIPT DOES (and what it deliberately does NOT do):
  1. Downloads dataset_mapping.json once (metadata only, ~113 MB).
  2. Keeps only records whose "dataset" is "chest-xray".
  3. Picks a balanced subset (default 4000 real + 4000 fake, from config.yaml):
       - real images: spread evenly over the 12 disease folders;
       - fake images: spread evenly over the 20 (editor, edit/remove) groups.
     The random generator is seeded (seed=42) so the subset is reproducible.
  4. Downloads ONLY the selected files, keeping MedForge's folder layout:
       - real images: the .jpeg file;
       - fake images: the .jpeg file + its _bbox_mask.png + its .txt explanation.
     Each file is fetched from the official Hugging Face "resolve" URL of the
     dataset repository (https://huggingface.co/datasets/RichardChenZH/MedForge-90K),
     using a pool of worker threads that each reuse one HTTP connection.
     Blob files (.DS_Store, other modalities, the other 60K+ images) are never
     downloaded, so we stay far below the full 22.5 GB dataset.
  5. Writes data/raw/medforge/manifest.csv - one row per downloaded image with
     label (0=real, 1=fake), source_image_id, editor, forgery type, disease,
     mask path and explanation path. Phase 2 will build leakage-free splits
     from the source_image_id column.

HOW TO RUN:
    python src/data/download_medforge.py                  # full configured subset
    python src/data/download_medforge.py --limit 16       # quick smoke test
    python src/data/download_medforge.py --local-source D:/medforge_full
        (uses a manually downloaded copy of the repo - see docs/MANUAL_DATA_STEPS.md)

The script is resumable: files that already exist are skipped, so you can
safely re-run it after an interruption or a Colab disconnect.
"""

import argparse
import csv
import json
import os
import random
import shutil
import sys
import threading
import time
import urllib.parse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Make sure "from src.utils..." works when this file is run directly
# (python src/data/download_medforge.py). Without this, Python would only
# search the src/data folder for imports.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import disable_progress_bars
from tqdm import tqdm

from src.utils.config import get_dataset_dir, load_config
from src.utils.seed import set_seed

MAPPING_FILE = "dataset_mapping.json"     # index file on Hugging Face
META_DIR_NAME = "_meta"                   # we store the index under <dataset>/_meta/
MANIFEST_NAME = "manifest.csv"            # our own tidy table for later phases
MANIFEST_COLUMNS = [
    "dataset", "image_path", "label", "class_name", "source_image_id",
    "source_real_path", "editor", "forgery_type", "disease",
    "mask_path", "explanation_path",
]


def download_mapping(raw_dir: Path, repo_id: str, local_source: Path = None) -> list:
    """Get dataset_mapping.json (reuse, copy from local_source, or download) and parse it."""
    meta_dir = raw_dir / META_DIR_NAME
    meta_dir.mkdir(parents=True, exist_ok=True)
    local_path = meta_dir / MAPPING_FILE

    if local_source is not None:
        # Manual mode: copy the index from the folder you downloaded by hand.
        source_file = Path(local_source) / MAPPING_FILE
        if not local_path.is_file():
            if not source_file.is_file():
                raise FileNotFoundError(f"dataset_mapping.json not found in {local_source}")
            print("Step 1/4: copying dataset_mapping.json from the local source ...")
            shutil.copy2(source_file, local_path)
    elif not (local_path.is_file() and local_path.stat().st_size > 0):
        print("Step 1/4: fetching dataset_mapping.json (~113 MB, cached after the first run) ...")
        # hf_hub_download handles redirects, caching and resume for us.
        local_path = Path(hf_hub_download(
            repo_id=repo_id,
            filename=MAPPING_FILE,
            repo_type="dataset",
            local_dir=str(meta_dir),
        ))

    with open(local_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    items = mapping["items"]          # list with 95,276 records for the full dataset
    print(f"           index loaded: {len(items):,} records in total")
    return items


def group_by(items: list, key_function) -> dict:
    """Group a list of records into a dict {key: [records...]}."""
    groups = defaultdict(list)
    for item in items:
        groups[key_function(item)].append(item)
    return dict(groups)


def round_robin_pick(groups: dict, n: int, rng: random.Random) -> list:
    """Pick n records while spreading them as evenly as possible over the groups.

    Example: 20 fake-image groups (editor x edit/remove) and n=4000 gives
    exactly 200 images per group. Each group is shuffled with our seeded RNG.
    """
    keys = sorted(groups.keys())              # sorted => deterministic order
    pools = {}
    for key in keys:
        pool = list(groups[key])
        rng.shuffle(pool)
        pools[key] = pool

    picked = []
    while len(picked) < n:
        made_progress = False
        for key in keys:                      # one item from every group per round
            if pools[key] and len(picked) < n:
                picked.append(pools[key].pop())
                made_progress = True
        if not made_progress:                 # all groups are empty
            break
    return picked


def select_items(chest_items: list, n_real: int, n_fake: int, seed: int):
    """Choose n_real real records and n_fake fake records from the chest records."""
    rng = random.Random(seed)

    real_pool = [it for it in chest_items if it.get("type") == "real"]
    fake_pool = [it for it in chest_items if it.get("type") in ("edit", "remove")]

    if n_real > len(real_pool):
        print(f"WARNING: asked for {n_real} real images but only {len(real_pool)} exist; using all.")
        n_real = len(real_pool)
    if n_fake > len(fake_pool):
        print(f"WARNING: asked for {n_fake} fake images but only {len(fake_pool)} exist; using all.")
        n_fake = len(fake_pool)

    # Real images: spread over disease folders. Fake images: spread over
    # (editor, forgery_type) groups so every generator is represented.
    real_groups = group_by(real_pool, lambda it: it.get("disease") or "unknown")
    fake_groups = group_by(fake_pool, lambda it: (it.get("model"), it.get("type")))

    selected_real = round_robin_pick(real_groups, n_real, rng)
    selected_fake = round_robin_pick(fake_groups, n_fake, rng)
    return selected_real, selected_fake


def make_row(item: dict, include_masks: bool, include_explanations: bool):
    """Turn one mapping record into (manifest_row_dict, files_to_download_list)."""
    is_real = item.get("type") == "real"

    # For real images the source is the image itself; for fakes the record
    # tells us which real image was manipulated.
    source_real_path = item.get("real_image_path") or item["image_path"]
    source_image_id = Path(source_real_path).stem     # e.g. "s50101829"

    # "real/chest-xray/Atelectasis/s50101829.jpeg" -> "Atelectasis"
    disease = item.get("disease") or Path(item["image_path"]).parts[-2]

    row = {
        "dataset": "medforge",
        "image_path": item["image_path"],
        "label": 0 if is_real else 1,
        "class_name": "real" if is_real else "fake",
        "source_image_id": source_image_id,
        "source_real_path": source_real_path,
        "editor": "real" if is_real else item.get("model", "unknown"),
        "forgery_type": "none" if is_real else item.get("type", "unknown"),
        "disease": disease,
        "mask_path": "",
        "explanation_path": "",
    }

    files = [item["image_path"]]
    if not is_real:
        if include_masks and item.get("mask_path"):
            row["mask_path"] = item["mask_path"]
            files.append(item["mask_path"])
        if include_explanations and item.get("explain_path"):
            row["explanation_path"] = item["explain_path"]
            files.append(item["explain_path"])
    return row, files


# Each worker thread keeps its own requests.Session in this thread-local box.
# (A thread-local variable gives every thread a separate value, so threads
# never share the same session object.)
_thread_local = threading.local()


def get_session() -> requests.Session:
    """Return this thread's own requests.Session, creating it on first use.

    A Session keeps the network connection open between requests (HTTP
    keep-alive). Reusing one connection per thread makes downloading ~16,000
    small files several times faster than opening a new connection per file.
    """
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        # Ask for uncompressed bytes so Content-Length always equals the number
        # of bytes we write to disk (easy integrity check below).
        session.headers["Accept-Encoding"] = "identity"
        # Public datasets need no login, but if HF_TOKEN is set we send it
        # (only needed for private or gated repositories).
        token = os.environ.get("HF_TOKEN")
        if token:
            session.headers["Authorization"] = f"Bearer {token}"
        _thread_local.session = session
    return session


def file_url(repo_id: str, rel_path: str) -> str:
    """Build the official Hugging Face download URL of one file in a dataset repo.

    Example: https://huggingface.co/datasets/RichardChenZH/MedForge-90K/resolve/main/real/...
    The path is percent-encoded so special characters can never break the URL.
    """
    quoted_path = urllib.parse.quote(rel_path)
    return f"https://huggingface.co/datasets/{repo_id}/resolve/main/{quoted_path}"


def download_one(rel_path: str, repo_id: str, dest_dir: Path, retries: int = 5):
    """Download a single file from the dataset repo into dest_dir.

    Returns (rel_path, error_message_or_None). Files that already exist with a
    non-zero size are skipped, which makes the script resumable. Bytes go to
    a temporary "*.part" file first and are renamed into place only when the
    download is complete, so an interrupted run never leaves a half-written
    file that looks finished.
    """
    local_file = dest_dir / rel_path
    if local_file.is_file() and local_file.stat().st_size > 0:
        return rel_path, None                      # already downloaded earlier

    local_file.parent.mkdir(parents=True, exist_ok=True)
    part_file = local_file.with_name(local_file.name + ".part")
    url = file_url(repo_id, rel_path)

    last_error = None
    for attempt in range(retries):
        try:
            with get_session().get(url, stream=True, timeout=60) as response:
                response.raise_for_status()        # raises on 404, 500, ...
                expected = response.headers.get("Content-Length")
                written = 0
                with open(part_file, "wb") as out:
                    # Read the body in 256 KB chunks instead of one huge block.
                    for chunk in response.iter_content(chunk_size=256 * 1024):
                        if chunk:
                            out.write(chunk)
                            written += len(chunk)

            # An empty or short body means the connection dropped mid-file.
            if written == 0 or (expected and expected.isdigit() and written != int(expected)):
                raise IOError(f"incomplete download ({written} of {expected} bytes)")

            os.replace(part_file, local_file)      # atomic: file appears complete
            return rel_path, None
        except Exception as exc:                   # noqa: BLE001 - report any failure
            last_error = f"{type(exc).__name__}: {exc}"
            # Wait a little longer before every retry (2s, 4s, 6s, ...). If the
            # server sent a "Retry-After" header (HTTP 429 = too many requests),
            # we wait at least that long so we do not keep hammering it.
            wait = 2 * (attempt + 1)
            response = getattr(exc, "response", None)
            retry_after = response.headers.get("Retry-After") if response is not None else None
            if retry_after and str(retry_after).isdigit():
                wait = max(wait, int(retry_after))
            time.sleep(wait)

    part_file.unlink(missing_ok=True)              # never leave junk behind
    return rel_path, last_error


def copy_one(rel_path: str, local_source: Path, dest_dir: Path):
    """Copy one file from a manually downloaded repo copy into dest_dir.

    Used with --local-source. Returns (rel_path, error_message_or_None).
    """
    local_file = dest_dir / rel_path
    if local_file.is_file() and local_file.stat().st_size > 0:
        return rel_path, None

    source_file = Path(local_source) / rel_path
    if not source_file.is_file():
        return rel_path, f"File not found in local source: {source_file}"
    local_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_file, local_file)     # copy2 also keeps timestamps
    return rel_path, None


def write_manifest(rows: list, manifest_path: Path) -> None:
    """Write the manifest rows to a CSV file (UTF-8, comma separated)."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Parse command-line options, download the selected subset and write manifest.csv."""
    parser = argparse.ArgumentParser(description="Download the chest X-ray subset of MedForge-90K.")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: project config).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Optional smaller subset size for a quick test (overrides config).")
    parser.add_argument("--local-source", default=None,
                        help="Folder with a manually downloaded copy of MedForge-90K "
                             "(same layout as on Hugging Face); files are copied from there.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])

    ds_cfg = cfg["data"]["medforge"]
    repo_id = ds_cfg["repo_id"]
    modality = ds_cfg["modality"]
    seed = cfg["project"]["seed"]
    local_source = Path(args.local_source) if args.local_source else None

    # Where files will be stored: data/raw/medforge (or the Drive folder on Colab).
    raw_dir = get_dataset_dir(cfg, "medforge")
    raw_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Read the index -------------------------------------------------
    items = download_mapping(raw_dir, repo_id, local_source)
    chest_items = [it for it in items if it.get("dataset") == modality]
    print(f"Step 2/4: chest-xray records in the index: {len(chest_items):,}")

    # ---- 2. Decide how many real / fake images we want ----------------------
    subset_size = args.limit if args.limit is not None else int(cfg["data"]["subset_size"])
    data_cfg = cfg["data"]
    n_real = int(round(subset_size * float(data_cfg.get("real_fraction", 0.5))))
    n_fake = subset_size - n_real
    print(f"Step 3/4: selecting {n_real} real + {n_fake} fake images (seed={seed}) ...")

    selected_real, selected_fake = select_items(chest_items, n_real, n_fake, seed)
    selected = selected_real + selected_fake

    rows = []
    tasks = []
    for item in selected:
        row, files = make_row(item, ds_cfg.get("include_masks", True),
                              ds_cfg.get("include_explanations", True))
        rows.append(row)
        for rel_path in files:
            if rel_path not in tasks:          # avoid duplicates (safety)
                tasks.append(rel_path)

    print(f"           {len(rows)} images -> {len(tasks)} files to download "
          f"(images + masks + explanations)")

    # ---- 3. Download files in parallel -------------------------------------
    print("Step 4/4: downloading (existing files are skipped) ...")
    disable_progress_bars()                    # hide per-file bars; we show one overall bar
    failures = {}
    workers = int(ds_cfg.get("num_workers", 8))

    if local_source is not None:
        print(f"           source: local copy at {local_source}")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        if local_source is not None:
            futures = [executor.submit(copy_one, rel, local_source, raw_dir) for rel in tasks]
        else:
            futures = [executor.submit(download_one, rel, repo_id, raw_dir) for rel in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), unit="file", desc="Downloading"):
            rel_path, error = future.result()
            if error:
                failures[rel_path] = error

    # ---- 4. Keep only complete samples in the manifest ----------------------
    complete_rows = []
    incomplete = []
    for row in rows:
        needed = [row["image_path"]]
        if row["mask_path"]:
            needed.append(row["mask_path"])
        if row["explanation_path"]:
            needed.append(row["explanation_path"])

        all_present = all((raw_dir / rel).is_file() and (raw_dir / rel).stat().st_size > 0
                          for rel in needed)
        if all_present:
            complete_rows.append(row)
        else:
            incomplete.append(row["image_path"])

    manifest_path = raw_dir / MANIFEST_NAME
    write_manifest(complete_rows, manifest_path)

    # ---- Print a short summary ----------------------------------------------
    print("\n================ MEDFORGE DOWNLOAD SUMMARY ================")
    print(f"Dataset folder : {raw_dir}")
    print(f"Manifest       : {manifest_path}")
    print(f"Complete images: {len(complete_rows)} "
          f"(real={sum(r['label'] == 0 for r in complete_rows)}, "
          f"fake={sum(r['label'] == 1 for r in complete_rows)})")
    print(f"Failed files   : {len(failures)}")
    print(f"Incomplete     : {len(incomplete)}")

    by_editor = Counter((r["editor"], r["forgery_type"]) for r in complete_rows)
    print("Images per (editor, forgery_type):")
    for (editor, ftype), count in sorted(by_editor.items()):
        print(f"  {editor:38s} {ftype:7s} {count}")

    if failures or incomplete:
        print("\nSome files failed. Re-run the same command to retry them (files already "
              "downloaded are skipped). First few errors:")
        for rel, err in list(failures.items())[:5]:
            print(f"  - {rel}: {err[:120]}")

    print("\nNext step: python src/data/audit.py")


if __name__ == "__main__":
    main()
