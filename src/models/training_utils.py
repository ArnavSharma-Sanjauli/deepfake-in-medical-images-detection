"""
training_utils.py - shared helpers for Phase 3 training and evaluation.

WHY THIS FILE EXISTS:
  train_classifier.py, train_unet.py, calibration.py, abstain.py and
  slice_report.py all need the same small jobs:
    * pick the device (GPU on Colab, CPU for --smoke),
    * choose output folders (outputs/... normally, outputs/smoke/... for --smoke),
    * save checkpoints atomically and copy them to Google Drive (Colab),
    * restore a checkpoint / log from Drive after a Colab disconnect,
    * build ONLY the train and validation DataLoaders (the test split is
      never read in Phase 3),
    * log one row per epoch to a CSV file,
    * compute simple metrics (AUROC, accuracy, Dice, IoU).

DRIVE MIRROR (Colab):
  Set paths.drive_outputs in config.yaml, or the environment variable
  MEDISCAN_DRIVE_OUTPUTS, to e.g. "/content/drive/MyDrive/mediscan-rag/outputs".
  Every file saved under outputs/ is then ALSO copied to the same relative path
  inside that Drive folder. When a local file is missing (fresh Colab VM after
  a disconnect) the loaders copy it back from Drive automatically.

Preliminary screening research only - not a medical diagnostic tool.
"""

import csv
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.dataset import ChestXrayDataset, _seed_worker
from src.utils.config import get_path, resolve_path

# Environment variable that can override paths.drive_outputs from config.yaml.
DRIVE_OUTPUTS_ENV_VAR = "MEDISCAN_DRIVE_OUTPUTS"

# The three output folders used throughout Phase 3.
OUTPUT_KINDS = ("models", "metrics", "figures")

# Columns written to outputs/metrics/classifier_log.csv.
CLASSIFIER_LOG_COLUMNS = [
    "epoch", "train_loss", "val_loss", "val_auroc", "val_accuracy", "lr", "epoch_time_s",
]

# Columns written to outputs/metrics/unet_log.csv.
UNET_LOG_COLUMNS = [
    "epoch", "train_loss", "val_loss", "val_dice_fake", "val_iou_fake", "lr", "epoch_time_s",
]


# ---------------------------------------------------------------------------
# Device and output folders
# ---------------------------------------------------------------------------

def get_device(smoke: bool = False) -> torch.device:
    """Return the device to train on: CPU for --smoke, else GPU when available."""
    if smoke:
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_output_dirs(cfg: dict, smoke: bool = False) -> dict:
    """Return the folders for models / metrics / figures and create them.

    Normal run : outputs/models, outputs/metrics, outputs/figures
    Smoke run  : outputs/smoke/models, outputs/smoke/metrics, outputs/smoke/figures
    Smoke outputs are kept separate so a quick local test can never overwrite
    real trained checkpoints or reports.
    """
    dirs = {}
    if smoke:
        root = resolve_path(cfg, cfg["paths"].get("smoke_dir", "outputs/smoke"))
        dirs["root"] = root
        dirs["models"] = root / "models"
        dirs["metrics"] = root / "metrics"
        dirs["figures"] = root / "figures"
    else:
        dirs["root"] = resolve_path(cfg, cfg["paths"]["outputs"])
        dirs["models"] = get_path(cfg, "paths.models")
        dirs["metrics"] = get_path(cfg, "paths.metrics")
        dirs["figures"] = get_path(cfg, "paths.figures")
    for kind in OUTPUT_KINDS:
        dirs[kind].mkdir(parents=True, exist_ok=True)
    return dirs


def get_drive_outputs(cfg: dict):
    """Return the Google Drive outputs folder, or None when it is not set.

    Priority: environment variable MEDISCAN_DRIVE_OUTPUTS, then the value of
    paths.drive_outputs in config.yaml. An empty string means "no Drive copy".
    """
    env_value = os.environ.get(DRIVE_OUTPUTS_ENV_VAR)
    raw = env_value if env_value else cfg.get("paths", {}).get("drive_outputs", "")
    raw = str(raw or "").strip()
    return Path(raw) if raw else None


def _relative_to_outputs(cfg: dict, path: Path):
    """Return path relative to the project's outputs/ folder (or None)."""
    outputs_root = resolve_path(cfg, cfg["paths"]["outputs"]).resolve()
    try:
        return Path(path).resolve().relative_to(outputs_root)
    except ValueError:
        return None


def sync_to_drive(cfg: dict, path, smoke: bool = False):
    """Copy outputs/<rel> to <drive_outputs>/<rel>. Returns the Drive path or None.

    Failures are printed as a warning but never stop training: a Drive hiccup
    should not kill a long run. Smoke-test files are never mirrored.
    """
    if smoke:
        return None
    drive_root = get_drive_outputs(cfg)
    if drive_root is None:
        return None
    path = Path(path)
    rel = _relative_to_outputs(cfg, path)
    # Only mirror real outputs (not outputs/smoke/... and not foreign files).
    if rel is None or rel.parts[0] == "smoke" or not path.is_file():
        return None
    dest = drive_root / rel
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    except OSError as exc:
        print(f"[drive] WARNING: could not copy {rel.as_posix()} to Drive: {exc}")
        return None
    return dest


def restore_from_drive(cfg: dict, local_path, smoke: bool = False) -> bool:
    """If local_path is missing but its Drive copy exists, copy it back.

    Returns True when the file is available locally afterwards.
    """
    local_path = Path(local_path)
    if local_path.is_file():
        return True
    if smoke:
        return False
    drive_root = get_drive_outputs(cfg)
    if drive_root is None:
        return False
    rel = _relative_to_outputs(cfg, local_path)
    if rel is None:
        return False
    src = drive_root / rel
    if not src.is_file():
        return False
    local_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, local_path)
    print(f"[drive] restored {rel.as_posix()} from Drive")
    return True


# ---------------------------------------------------------------------------
# Checkpoints and JSON files (atomic = write to a temp file, then rename)
# ---------------------------------------------------------------------------

def save_checkpoint(cfg: dict, path, payload: dict, smoke: bool = False) -> Path:
    """Save a checkpoint dict safely, then mirror it to Drive.

    Writing to "<name>.tmp" first and renaming with os.replace() means a crash
    or Colab disconnect during the save leaves the previous good checkpoint
    intact instead of a half-written file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    sync_to_drive(cfg, path, smoke)
    return path


def load_checkpoint(cfg: dict, path, device, smoke: bool = False):
    """Load a checkpoint from disk (restoring from Drive if needed), or None.

    weights_only=True only allows plain tensors and Python values, which is
    exactly what our checkpoints contain (no custom classes).
    """
    path = Path(path)
    restore_from_drive(cfg, path, smoke)
    if not path.is_file():
        return None
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint {path} is not a dictionary")
    return checkpoint


def save_json(path, payload) -> Path:
    """Write a JSON file atomically (indent=2 so it is easy to read)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def move_optimizer_state_to_device(optimizer, device) -> None:
    """After optimizer.load_state_dict(), make sure its tensors live on device."""
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def make_grad_scaler(device) -> torch.amp.GradScaler:
    """GradScaler for mixed precision. Disabled automatically on CPU."""
    return torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))


# ---------------------------------------------------------------------------
# DataLoaders (train + validation ONLY - the test split is never touched)
# ---------------------------------------------------------------------------

def _stratified_subset_indices(labels, n_total: int, seed: int) -> list:
    """Pick n_total row positions with ~half real (0) and half fake (1).

    Deterministic for a fixed seed. Used only by --smoke so the tiny subset
    still contains both classes (otherwise AUROC and Dice would be undefined).
    """
    labels = np.asarray(labels, dtype=int)
    n_total = min(int(n_total), len(labels))
    n_real_target = n_total // 2
    n_fake_target = n_total - n_real_target
    rng = np.random.default_rng(int(seed))
    chosen = []
    for cls, want in ((0, n_real_target), (1, n_fake_target)):
        positions = np.flatnonzero(labels == cls)
        if len(positions) == 0 and want > 0:
            raise ValueError(f"--smoke needs both classes, but label {cls} is missing")
        take = min(want, len(positions))
        chosen.extend(rng.choice(positions, size=take, replace=False).tolist())
    # If one class was short, top up from the remaining rows of the other class.
    if len(chosen) < n_total:
        remaining = np.setdiff1d(np.arange(len(labels)), np.asarray(chosen, dtype=int))
        extra = rng.choice(remaining, size=n_total - len(chosen), replace=False).tolist()
        chosen.extend(extra)
    return sorted(int(i) for i in chosen)


def _smoke_settings(cfg: dict) -> dict:
    """Small smoke-test sizes from config.yaml (64 images = 48 train + 16 val)."""
    smoke_cfg = cfg["training"].get("smoke", {})
    num_images = int(smoke_cfg.get("num_images", 64))
    num_train = int(smoke_cfg.get("num_train", 48))
    batch_size = int(smoke_cfg.get("batch_size", 8))
    return {"num_images": num_images, "num_train": num_train, "num_val": num_images - num_train,
            "batch_size": batch_size}


def _build_val_dataset(cfg: dict, smoke: bool = False):
    """Validation dataset (deterministic, never augmented); subset for --smoke."""
    seed = int(cfg["project"]["seed"])
    splits_dir = get_path(cfg, "paths.splits")
    val_ds = ChestXrayDataset(splits_dir / "val.csv", cfg, train=False, seed=seed)
    if smoke:
        sizes = _smoke_settings(cfg)
        indices = _stratified_subset_indices(val_ds.df["label"], sizes["num_val"], seed + 1)
        val_ds = Subset(val_ds, indices)
    return val_ds


def build_val_loader(cfg: dict, smoke: bool = False, batch_size=None, num_workers: int = 0):
    """DataLoader for the VALIDATION split only (no shuffling, no augmentation)."""
    seed = int(cfg["project"]["seed"])
    val_ds = _build_val_dataset(cfg, smoke=smoke)
    if batch_size is None:
        batch_size = _smoke_settings(cfg)["batch_size"] if smoke else int(cfg["training"]["batch_size"])
    return DataLoader(val_ds, batch_size=int(batch_size), shuffle=False,
                      num_workers=int(num_workers), drop_last=False)


def build_train_val_loaders(cfg: dict, smoke: bool = False, batch_size=None, num_workers=None):
    """Return (train_loader, val_loader) built from train.csv and val.csv only.

    The test split is deliberately NOT loaded anywhere in Phase 3.
    --smoke uses 64 images (48 train + 16 val), batch size 8 and 0 workers.
    """
    seed = int(cfg["project"]["seed"])
    splits_dir = get_path(cfg, "paths.splits")

    if smoke:
        sizes = _smoke_settings(cfg)
        if batch_size is None:
            batch_size = sizes["batch_size"]
        if num_workers is None:
            num_workers = 0
    else:
        if batch_size is None:
            batch_size = int(cfg["training"]["batch_size"])
        if num_workers is None:
            num_workers = int(cfg["training"]["num_workers"])

    train_ds = ChestXrayDataset(splits_dir / "train.csv", cfg, train=True, seed=seed)
    if smoke:
        train_indices = _stratified_subset_indices(train_ds.df["label"], sizes["num_train"], seed)
        train_ds = Subset(train_ds, train_indices)
    val_ds = _build_val_dataset(cfg, smoke=smoke)

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=int(batch_size), shuffle=True, num_workers=int(num_workers),
        drop_last=False, worker_init_fn=_seed_worker if int(num_workers) > 0 else None,
        generator=train_generator,
    )
    val_loader = DataLoader(val_ds, batch_size=int(batch_size), shuffle=False,
                            num_workers=int(num_workers), drop_last=False)
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# CSV epoch logger
# ---------------------------------------------------------------------------

class EpochCSVLogger:
    """Append one row per epoch to a CSV log, and support --resume.

    When resuming, rows with epoch <= resume_epoch are kept and the rest are
    dropped, so the CSV always matches the checkpoint that training resumes from.
    """

    def __init__(self, csv_path, columns, resume: bool = False, resume_epoch: int = 0):
        self.csv_path = Path(csv_path)
        self.columns = list(columns)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        kept_rows = []
        if resume and self.csv_path.is_file():
            with open(self.csv_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames == self.columns:
                    for row in reader:
                        try:
                            if int(float(row["epoch"])) <= int(resume_epoch):
                                kept_rows.append(row)
                        except (TypeError, ValueError):
                            continue  # ignore a broken/partial line
        # Rewrite the file with the header plus any kept rows.
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.columns)
            writer.writeheader()
            for row in kept_rows:
                writer.writerow({k: row.get(k, "") for k in self.columns})
        self._file = open(self.csv_path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.columns)

    def log(self, row: dict) -> None:
        """Write one epoch row and flush it to disk immediately."""
        clean = {}
        for key in self.columns:
            value = row.get(key, "")
            clean[key] = f"{value:.6f}" if isinstance(value, float) else value
        self._writer.writerow(clean)
        self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def binary_auroc(labels, probs) -> float:
    """Area under the ROC curve for binary labels; NaN if only one class is present."""
    labels = np.asarray(labels, dtype=int).reshape(-1)
    probs = np.asarray(probs, dtype=float).reshape(-1)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Mann-Whitney U statistic with tie handling (no sklearn needed here).
    order = np.argsort(probs, kind="mergesort")
    sorted_probs = probs[order]
    sorted_labels = labels[order]
    ranks = np.empty(len(probs), dtype=float)
    i = 0
    while i < len(probs):
        j = i
        while j + 1 < len(probs) and sorted_probs[j + 1] == sorted_probs[i]:
            j += 1
        average_rank = (i + j) / 2.0 + 1.0  # ranks are 1-based
        ranks[i:j + 1] = average_rank
        i = j + 1
    rank_sum_pos = ranks[sorted_labels == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def binary_dice_iou(probs, targets, threshold: float = 0.5) -> tuple:
    """Dice and IoU over a batch of masks at the given probability threshold.

    probs, targets : torch tensors with the same shape [N, 1, H, W] (probabilities 0..1).
    Counts are summed over the whole batch, so this is the usual dataset-level
    segmentation score. Both scores are in [0, 1]; 1.0 means pixel-perfect.
    """
    probs = torch.as_tensor(probs, dtype=torch.float32)
    targets = torch.as_tensor(targets, dtype=torch.float32)
    pred = (probs >= float(threshold)).float()
    tp = float((pred * targets).sum().item())
    fp = float((pred * (1.0 - targets)).sum().item())
    fn = float(((1.0 - pred) * targets).sum().item())
    eps = 1e-9
    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    return float(dice), float(iou)
