"""
dataset.py - PyTorch Dataset and DataLoader builder for MediScan-RAG (Phase 2).

WHAT IT READS:
  data/splits/train.csv, val.csv, test.csv  (written by split.py)
  data/processed/images/<sample_id>.png     (224x224 RGB PNG, from preprocess.py)
  data/processed/masks/<sample_id>.png      (224x224 0/1 mask, all-zero for real)

WHAT __getitem__ RETURNS (one sample):
  image_tensor : torch.float32 [3, 224, 224]  ImageNet-normalised; augmented for train
  label        : torch.int64   scalar          0 = real, 1 = fake
  mask_tensor  : torch.float32 [1, 224, 224]   values 0.0 / 1.0 (all zeros for real)
  metadata     : dict of non-model information:
                 sample_id, pathology_class, source_image_id,
                 has_real_counterpart_on_disk, processed_image, processed_mask
                 (never passed into the model - analysis/visualisation only)

TRAIN vs VAL/TEST:
  train=True  -> augment_pair() (rotation applied to image+mask together,
                 then image-only brightness/contrast/noise/JPEG)
  train=False -> eval_pair() only (resize if needed) + ImageNet normalisation

HOW TO USE:
    from src.data.dataset import build_dataloaders
    loaders = build_dataloaders(cfg)          # dict: {"train": ..., "val": ..., "test": ...}
    for images, labels, masks, meta in loaders["train"]:
        ...

Preliminary screening research only - not a medical diagnostic tool.
"""

import sys
from pathlib import Path

# Make "from src... import ..." work when this file is run directly or imported from tests.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.augmentation import augment_pair, eval_pair, mask_to_tensor, to_normalized_tensor
from src.utils.config import get_path, load_config, resolve_path

# Text columns read from a split CSV (kept as strings).
_TEXT_COLUMNS = [
    "sample_id", "pathology_class", "source_image_id",
    "processed_image", "processed_mask",
]


class ChestXrayDataset(Dataset):
    """Map-style dataset of preprocessed chest X-rays, labels and masks.

    Parameters
    ----------
    split_csv : path to train.csv / val.csv / test.csv (or normal_holdout.csv).
    cfg       : parsed config.yaml dictionary.
    train     : True -> apply training augmentation; False -> eval preprocessing only.
    seed      : optional random seed for augmentation (default: cfg["project"]["seed"]).
    """

    def __init__(self, split_csv, cfg: dict, train: bool = False, seed=None):
        self.split_csv = Path(split_csv)
        if not self.split_csv.is_file():
            raise FileNotFoundError(
                f"Split file not found: {self.split_csv}. Run 'python src/data/split.py' first."
            )
        self.cfg = cfg
        self.train = bool(train)
        self.seed = int(cfg["project"]["seed"] if seed is None else seed)

        self.df = pd.read_csv(self.split_csv, dtype={c: str for c in _TEXT_COLUMNS})
        for col in _TEXT_COLUMNS:
            self.df[col] = self.df[col].fillna("")
        required = ["sample_id", "label", "pathology_class", "source_image_id",
                    "processed_image", "processed_mask"]
        missing = [c for c in required if c not in self.df.columns]
        if missing:
            raise ValueError(f"{self.split_csv.name} is missing required columns: {missing}")
        self.df["label"] = self.df["label"].astype(int)
        self.df["has_real_counterpart_on_disk"] = (
            self.df["has_real_counterpart_on_disk"].astype(str).str.lower().eq("true")
        )

        # Random generator used only for training augmentation. When DataLoader
        # workers are used, _seed_worker() replaces it with a per-worker seed.
        self.rng = np.random.default_rng(self.seed)

    def __len__(self) -> int:
        return len(self.df)

    def _load_pair(self, row) -> tuple:
        """Open the processed image and mask PNGs for one row."""
        image_path = resolve_path(self.cfg, row["processed_image"])
        mask_path = resolve_path(self.cfg, row["processed_mask"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Processed image not found: {image_path}")
        if not mask_path.is_file():
            raise FileNotFoundError(f"Processed mask not found: {mask_path}")
        # Open inside 'with' blocks so file handles are closed immediately.
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        with Image.open(mask_path) as mk:
            mask = mk.convert("L")
        return image, mask

    def __getitem__(self, idx: int):
        """Return (image_tensor, label_tensor, mask_tensor, metadata_dict)."""
        row = self.df.iloc[idx]
        image, mask = self._load_pair(row)

        if self.train:
            # Training: light random augmentation (shared rotation for image+mask).
            image, mask = augment_pair(image, mask, self.cfg, rng=self.rng)
        else:
            # Validation/test: deterministic resize (no-op at 224) + binarise mask.
            image, mask = eval_pair(image, mask, self.cfg)

        # Safety check: image and mask must always have identical height/width.
        if image.size != mask.size:
            raise RuntimeError(
                f"Image size {image.size} != mask size {mask.size} for sample {row['sample_id']}"
            )

        image_tensor = to_normalized_tensor(image, self.cfg)  # float32 [3, H, W]
        mask_tensor = mask_to_tensor(mask)                    # float32 [1, H, W], 0/1
        label_tensor = torch.tensor(int(row["label"]), dtype=torch.long)

        metadata = {
            "sample_id": row["sample_id"],
            "pathology_class": row["pathology_class"],
            "source_image_id": row["source_image_id"],
            "has_real_counterpart_on_disk": bool(row["has_real_counterpart_on_disk"]),
            "processed_image": row["processed_image"],
            "processed_mask": row["processed_mask"],
        }
        return image_tensor, label_tensor, mask_tensor, metadata


def _seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker process its own augmentation RNG.

    PyTorch already sets a different torch.initial_seed() per worker; we reuse
    it so augmentation is different in each worker and reproducible per run.
    """
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None and hasattr(worker_info.dataset, "rng"):
        worker_info.dataset.rng = np.random.default_rng(int(torch.initial_seed() % (2 ** 32)))


def build_dataloaders(cfg: dict, split_names=("train", "val", "test"),
                      batch_size=None, num_workers=None) -> dict:
    """Build DataLoaders for the requested splits using values from config.yaml.

    Parameters
    ----------
    cfg         : parsed config.yaml.
    split_names : which split CSV files to load, e.g. ("train", "val", "test").
    batch_size  : override cfg["training"]["batch_size"] if given.
    num_workers : override cfg["training"]["num_workers"] if given
                  (use 0 on Windows if multiprocessing gives trouble).

    Returns
    -------
    dict mapping split name -> torch.utils.data.DataLoader.
    Only the training loader shuffles and augments; val/test are deterministic.
    """
    splits_dir = get_path(cfg, "paths.splits")
    train_cfg = cfg["training"]
    batch_size = int(train_cfg["batch_size"] if batch_size is None else batch_size)
    num_workers = int(train_cfg["num_workers"] if num_workers is None else num_workers)
    seed = int(cfg["project"]["seed"])

    # A fixed per-split offset keeps each loader's shuffle seed independent.
    seed_offsets = {"train": 0, "val": 1, "test": 2, "normal_holdout": 3}
    loaders = {}
    for name in split_names:
        csv_path = splits_dir / f"{name}.csv"
        dataset = ChestXrayDataset(csv_path, cfg, train=(name == "train"))

        generator = torch.Generator()
        generator.manual_seed(seed + seed_offsets.get(name, 0))

        loaders[name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(name == "train"),      # never shuffle val/test
            num_workers=num_workers,
            pin_memory=False,               # CPU training; harmless to keep False
            drop_last=False,                # keep the last smaller batch
            worker_init_fn=_seed_worker if num_workers > 0 else None,
            generator=generator,            # fixes the shuffle order for seed 42
        )
    return loaders


if __name__ == "__main__":
    # Tiny smoke test: print the shape of one batch from every split.
    cfg = load_config()
    loaders = build_dataloaders(cfg, batch_size=4, num_workers=0)
    for split_name, loader in loaders.items():
        images, labels, masks, meta = next(iter(loader))
        print(f"{split_name:<5}: images={tuple(images.shape)} {images.dtype}  "
              f"labels={tuple(labels.shape)} {labels.dtype}  masks={tuple(masks.shape)} {masks.dtype}  "
              f"batch sample_ids={meta['sample_id']}")
