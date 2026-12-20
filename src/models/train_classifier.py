"""
train_classifier.py - train the EfficientNet-B0 real/fake classifier (Phase 3).

WHAT IT DOES (per epoch):
  1. Trains on the TRAIN split (augmented: rotation + brightness/contrast +
     noise + optional JPEG, all identical for real and fake images).
  2. Evaluates on the VALIDATION split (no augmentation).
  3. Logs train loss, val loss, val AUROC and val accuracy to
     outputs/metrics/classifier_log.csv (one row per epoch).
  4. Saves the LAST checkpoint after every epoch and the BEST checkpoint
     (highest validation AUROC) to outputs/models/.
  5. Mirrors checkpoints, log and curves to the Drive folder when configured
     (paths.drive_outputs or env MEDISCAN_DRIVE_OUTPUTS) so a Colab disconnect
     loses nothing.

TRAINING SETTINGS (config.yaml -> training.classifier):
  * Loss      : BCEWithLogitsLoss with pos_weight = w_fake / w_real, computed
                from outputs/metrics/class_weights.json (balanced training).
  * Optimiser : AdamW, lr 1e-4, weight decay 1e-4, cosine learning-rate
                schedule over max_epochs.
  * Mixed precision (torch.amp) on GPU; automatically disabled on CPU.
  * Max epochs: 15. Early stopping patience 4 epochs without val AUROC gain.
  * Model selection is ALWAYS on validation AUROC, never on training loss.

THE VALIDATION SPLIT IS USED FOR MODEL SELECTION; THE HELD-OUT TEST SPLIT IS
NOT READ ANYWHERE IN PHASE 3 (it is evaluated once, in Phase 4).

HOW TO RUN:
  Local smoke test (64 images, 1 epoch, CPU, writes to outputs/smoke/):
      python src/models/train_classifier.py --smoke
  Google Colab (free T4) / full training (resume-safe, writes to outputs/):
      python src/models/train_classifier.py --resume
  Start over from scratch (ignore an old last checkpoint):
      python src/models/train_classifier.py

Preliminary screening research only - not a medical diagnostic tool.
"""

import argparse
import json
import sys
import time
from pathlib import Path

# Make "from src... import ..." work when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")  # draw figures without opening a window (works on Colab/servers)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models.classifier import build_classifier
from src.models.training_utils import (
    CLASSIFIER_LOG_COLUMNS,
    EpochCSVLogger,
    binary_auroc,
    build_train_val_loaders,
    get_device,
    get_output_dirs,
    load_checkpoint,
    make_grad_scaler,
    move_optimizer_state_to_device,
    restore_from_drive,
    save_checkpoint,
    sync_to_drive,
)
from src.utils.config import load_config, resolve_path
from src.utils.seed import set_seed


def load_pos_weight(cfg: dict) -> tuple:
    """Return (pos_weight, path) from outputs/metrics/class_weights.json.

    The JSON file stores the balanced per-class weights w0 (real) and w1 (fake),
    both inversely proportional to class counts. BCEWithLogitsLoss takes a
    single positive-class weight, so:
        pos_weight = w_fake / w_real = count_real / count_fake
    With 2,572 real and 2,797 fake training images: 0.959778 / 1.04374 = 0.91956.
    """
    path = resolve_path(cfg, cfg["training"]["classifier"]["pos_weight_path"])
    if not path.is_file():
        raise FileNotFoundError(
            f"class_weights.json not found: {path}. Run 'python src/data/split.py' first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    weights = payload["class_weights"]
    pos_weight = float(weights["1"]) / float(weights["0"])
    return pos_weight, path


def evaluate(model, loader, criterion, device) -> dict:
    """Evaluate the classifier on a loader and return loss, AUROC and accuracy."""
    model.eval()
    total_loss, n_seen = 0.0, 0
    all_logits, all_labels = [], []
    with torch.no_grad():
        for images, labels, _masks, _meta in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images).squeeze(1)              # [B, 1] -> [B]
                loss = criterion(logits, labels.float())
            total_loss += float(loss.item()) * len(labels)
            n_seen += len(labels)
            all_logits.append(logits.float().cpu().numpy())
            all_labels.append(labels.cpu().numpy().astype(int))

    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    # Stable sigmoid without overflow warnings: 1 / (1 + exp(-x)).
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -88.0, 88.0)))
    return {
        "loss": total_loss / max(n_seen, 1),
        "auroc": binary_auroc(labels, probs),
        "accuracy": float(np.mean((probs >= 0.5).astype(int) == labels)),
        "n": int(n_seen),
    }


def plot_training_curves(cfg: dict, log_path: Path, out_path: Path, best_epoch=None,
                         smoke: bool = False) -> None:
    """Draw loss curves and validation AUROC/accuracy from the epoch CSV."""
    log_df = pd.read_csv(log_path)
    if len(log_df) == 0:
        return
    epochs = log_df["epoch"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    # Left: losses (training loss can keep falling while validation loss rises = overfitting).
    axes[0].plot(epochs, log_df["train_loss"], marker="o", color="#2b6cb0", label="train loss")
    axes[0].plot(epochs, log_df["val_loss"], marker="s", color="#c53030", label="val loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("BCE loss (with pos_weight)")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Right: validation metrics used for model selection (AUROC) and reporting (accuracy).
    axes[1].plot(epochs, log_df["val_auroc"], marker="o", color="#2b6cb0", label="val AUROC")
    axes[1].plot(epochs, log_df["val_accuracy"], marker="s", color="#2f855a", label="val accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("score")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_title("Validation metrics")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.3)
    if best_epoch:
        for ax in axes:
            ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1,
                       label=f"best epoch {int(best_epoch)}")
        axes[1].legend(loc="lower right")
    if len(epochs) <= 20:
        for ax in axes:
            ax.set_xticks(epochs)

    tag = "SMOKE (64 images, CPU)" if smoke else "full training"
    fig.suptitle(f"Classifier training curves - {tag}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    sync_to_drive(cfg, out_path, smoke)


def train_classifier(cfg: dict, smoke: bool = False, resume: bool = False) -> dict:
    """Run (or resume) classifier training and return a small summary dict."""
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    device = get_device(smoke=smoke)
    dirs = get_output_dirs(cfg, smoke=smoke)
    clf_cfg = cfg["training"]["classifier"]

    max_epochs = int(cfg["training"].get("smoke", {}).get("max_epochs", 1)) if smoke \
        else int(clf_cfg["max_epochs"])
    patience = int(clf_cfg["patience"])
    lr = float(clf_cfg["lr"])
    weight_decay = float(clf_cfg["weight_decay"])
    pos_weight_value, pos_weight_file = load_pos_weight(cfg)

    best_path = dirs["models"] / "classifier_best.pt"
    last_path = dirs["models"] / "classifier_last.pt"
    log_path = dirs["metrics"] / "classifier_log.csv"
    curves_path = dirs["figures"] / "classifier_curves.png"

    train_loader, val_loader = build_train_val_loaders(cfg, smoke=smoke)
    print("=" * 78)
    print(f"Classifier training  |  smoke={smoke}  resume={resume}  device={device}")
    print(f"  train images: {len(train_loader.dataset):,}   val images: {len(val_loader.dataset):,}   "
          f"batch: {train_loader.batch_size}   workers: {train_loader.num_workers}")
    print(f"  AdamW lr={lr:g} weight_decay={weight_decay:g} | max_epochs={max_epochs} patience={patience}")
    print(f"  pos_weight={pos_weight_value:.6f} (w_fake / w_real from {pos_weight_file.name})")
    print(f"  outputs -> {dirs['root']}")

    # ------------------------------------------------------------------
    # 1) Optional resume: restore the last checkpoint and the epoch log.
    # ------------------------------------------------------------------
    checkpoint = load_checkpoint(cfg, last_path, device, smoke) if resume else None
    if resume and checkpoint is None:
        print("  [resume] no previous 'classifier_last.pt' found -> starting from scratch.")

    start_epoch = 0
    best_auroc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_early = False

    # Build the network. When resuming we skip the ImageNet download because
    # every weight is overwritten by the checkpoint.
    use_pretrained = bool(clf_cfg.get("pretrained", True)) and checkpoint is None
    model = build_classifier(cfg, pretrained=use_pretrained).to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    use_amp = device.type == "cuda"
    scaler = make_grad_scaler(device)

    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        move_optimizer_state_to_device(optimizer, device)
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        if checkpoint.get("scaler_state") is not None:
            scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = int(checkpoint["epoch"])
        best_auroc = float(checkpoint["best_auroc"])
        best_epoch = int(checkpoint["best_epoch"])
        epochs_without_improvement = int(checkpoint["epochs_without_improvement"])
        stopped_early = bool(checkpoint["stopped_early"])
        print(f"  [resume] restored epoch {start_epoch}/{max_epochs}, best val AUROC {best_auroc:.4f} "
              f"(epoch {best_epoch})")
        # After a Colab disconnect the CSV log might only exist on Drive: bring it back.
        restore_from_drive(cfg, log_path, smoke)

    # If training already finished in an earlier session, do nothing (the
    # Colab notebook re-runs every cell, so this must be a fast no-op).
    if resume and checkpoint is not None and (start_epoch >= max_epochs or stopped_early):
        print(f"  [resume] training already finished at epoch {start_epoch} "
              f"(stopped_early={stopped_early}); nothing to do.")
        if not curves_path.is_file() and log_path.is_file():
            plot_training_curves(cfg, log_path, curves_path, best_epoch=best_epoch, smoke=smoke)
        sync_to_drive(cfg, log_path, smoke)
        return {"epochs_run": 0, "best_epoch": best_epoch, "best_val_auroc": best_auroc,
                "finished_already": True, "smoke": smoke}

    # Resuming keeps the rows up to the restored epoch; a fresh start rewrites the CSV.
    logger = EpochCSVLogger(log_path, CLASSIFIER_LOG_COLUMNS,
                            resume=(checkpoint is not None), resume_epoch=start_epoch)

    # Snapshot of the settings that matter for reproducing this model (stored in checkpoints).
    config_snapshot = json.dumps({
        "seed": seed,
        "image_size": cfg["project"]["image_size"],
        "training": cfg["training"],
        "augmentation": cfg["augmentation"],
        "imagenet": cfg["imagenet"],
    }, sort_keys=True)

    def make_payload(epoch: int, val_metrics: dict) -> dict:
        """Everything needed to resume or to evaluate the model later."""
        return {
            "epoch": int(epoch),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "best_auroc": float(best_auroc),
            "best_epoch": int(best_epoch),
            "epochs_without_improvement": int(epochs_without_improvement),
            "stopped_early": bool(stopped_early),
            "metrics": {k: float(v) for k, v in val_metrics.items()},
            "pos_weight": float(pos_weight_value),
            "smoke": bool(smoke),
            "max_epochs": int(max_epochs),
            "config_snapshot": config_snapshot,
        }

    # ------------------------------------------------------------------
    # 2) Epoch loop: train -> validate -> scheduler -> save -> log -> plot
    # ------------------------------------------------------------------
    epochs_run = 0
    for epoch in range(start_epoch + 1, max_epochs + 1):
        if stopped_early:
            break
        epoch_start = time.time()

        # ---- train one epoch ----
        model.train()
        train_loss_sum, n_train_seen = 0.0, 0
        for images, labels, _masks, _meta in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images).squeeze(1)
                loss = criterion(logits, labels.float())
            if use_amp:
                scaler.scale(loss).backward()       # mixed precision on GPU
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()                     # plain float32 on CPU
                optimizer.step()
            train_loss_sum += float(loss.item()) * len(labels)
            n_train_seen += len(labels)
        train_loss = train_loss_sum / max(n_train_seen, 1)

        # ---- validate (no augmentation, model in eval mode) ----
        val = evaluate(model, val_loader, criterion, device)
        lr_used = float(optimizer.param_groups[0]["lr"])
        scheduler.step()                            # cosine schedule advances once per epoch

        # ---- model selection on validation AUROC ONLY ----
        improved = np.isfinite(val["auroc"]) and val["auroc"] > best_auroc + 1e-12
        if improved:
            best_auroc = float(val["auroc"])
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        stopped_early = epochs_without_improvement >= patience

        # ---- log one row ----
        epoch_time = time.time() - epoch_start
        logger.log({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val["loss"]),
            "val_auroc": float(val["auroc"]),
            "val_accuracy": float(val["accuracy"]),
            "lr": lr_used,
            "epoch_time_s": float(epoch_time),
        })
        sync_to_drive(cfg, log_path, smoke)

        # ---- save checkpoints: LAST every epoch, BEST when val AUROC improves ----
        payload = make_payload(epoch, val)
        save_checkpoint(cfg, last_path, payload, smoke)
        if improved:
            save_checkpoint(cfg, best_path, payload, smoke)

        # ---- redraw curves every epoch so Drive always has an up-to-date figure ----
        plot_training_curves(cfg, log_path, curves_path, best_epoch=best_epoch, smoke=smoke)

        epochs_run += 1
        flag = "  <-- best" if improved else ""
        print(f"  epoch {epoch:02d}/{max_epochs} ({epoch_time:5.1f}s) | train_loss {train_loss:.4f} | "
              f"val_loss {val['loss']:.4f} | val_AUROC {val['auroc']:.4f} | "
              f"val_acc {val['accuracy']:.4f} | lr {lr_used:.2e}{flag}")
        if stopped_early and epoch < max_epochs:
            print(f"  Early stopping: validation AUROC did not improve for {patience} epochs.")

    logger.close()
    sync_to_drive(cfg, log_path, smoke)
    sync_to_drive(cfg, curves_path, smoke)
    print(f"Done. best epoch = {best_epoch}, best val AUROC = {best_auroc:.4f}")
    print(f"  best checkpoint : {best_path}")
    print(f"  last checkpoint : {last_path}")
    print(f"  log / curves    : {log_path.name} / {curves_path.name}")
    return {"epochs_run": epochs_run, "best_epoch": best_epoch, "best_val_auroc": best_auroc,
            "finished_already": False, "smoke": smoke}


def main():
    parser = argparse.ArgumentParser(description="Train the EfficientNet-B0 real/fake classifier (train/val only).")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: project config).")
    parser.add_argument("--smoke", action="store_true",
                        help="Quick local proof: 64 images, 1 epoch, CPU, outputs/smoke/.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from outputs/models/classifier_last.pt if it exists.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_classifier(cfg, smoke=args.smoke, resume=args.resume)


if __name__ == "__main__":
    main()
