"""
train_unet.py - train the U-Net forged-region localiser (Phase 3).

WHAT IT DOES (per epoch):
  1. Trains on the TRAIN split: every image (real and fake) is paired with its
     mask. Real images have an ALL-ZERO mask, so the model learns to output an
     empty mask on genuine X-rays; fakes have their 0/1 forged-region mask.
  2. Evaluates on the VALIDATION split (no augmentation).
  3. Logs train loss, val loss, validation DICE and IoU (computed on FAKE
     validation images only, probability threshold 0.5) to
     outputs/metrics/unet_log.csv.
  4. Saves the LAST checkpoint every epoch and the BEST checkpoint (highest
     validation Dice on fakes) to outputs/models/, mirroring both to Drive
     when configured, so a Colab disconnect loses nothing.

TRAINING SETTINGS (config.yaml -> training.unet):
  * Loss      : BCEWithLogits + soft Dice (1 - Dice, per image, then averaged).
  * Optimiser : AdamW, lr 3e-4, weight decay 1e-4, cosine schedule.
  * Mixed precision (torch.amp) on GPU; disabled automatically on CPU.
  * Max epochs: 20. Early stopping patience 5 epochs without val Dice gain.
  * Model selection: validation Dice on FAKE images only (never train loss).

THE HELD-OUT TEST SPLIT IS NOT READ ANYWHERE IN PHASE 3 (Phase 4 only).

OUTPUTS (normal run; --smoke uses outputs/smoke/...):
  outputs/models/unet_best.pt, unet_last.pt
  outputs/metrics/unet_log.csv
  outputs/figures/unet_curves.png              (loss + val Dice/IoU curves)
  outputs/figures/unet_val_predictions.png     (8 validation fakes:
                                                image / ground-truth mask / predicted mask)

HOW TO RUN:
  python src/models/train_unet.py --smoke      # local proof: 64 images, 1 epoch, CPU
  python src/models/train_unet.py --resume     # Colab / full training, resume-safe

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

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.models.training_utils import (
    UNET_LOG_COLUMNS,
    EpochCSVLogger,
    binary_dice_iou,
    build_train_val_loaders,
    build_val_loader,
    get_device,
    get_output_dirs,
    load_checkpoint,
    make_grad_scaler,
    move_optimizer_state_to_device,
    restore_from_drive,
    save_checkpoint,
    sync_to_drive,
)
from src.models.unet import build_unet
from src.utils.config import load_config
from src.utils.seed import set_seed


def unet_loss(logits, targets, bce_weight: float = 1.0, dice_weight: float = 1.0,
              smooth: float = 1.0) -> torch.Tensor:
    """BCEWithLogitsLoss + (1 - soft Dice), both averaged over the batch.

    The Dice term is computed per image from sigmoid probabilities:
        Dice_i = (2 * sum(p * t) + smooth) / (sum(p) + sum(t) + smooth)
    For an all-zero (real) mask, p * t = 0 and sum(t) = 0, so Dice_i =
    smooth / (sum(p) + smooth) and the loss pushes every predicted probability
    towards 0. smooth=1 avoids 0/0 when both prediction and target are empty.
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    reduce_dims = tuple(range(1, probs.ndim))            # sum over channel + H + W
    intersection = (probs * targets).sum(dim=reduce_dims)
    total = probs.sum(dim=reduce_dims) + targets.sum(dim=reduce_dims)
    dice = (2.0 * intersection + smooth) / (total + smooth)
    dice_loss = (1.0 - dice).mean()
    return float(bce_weight) * bce + float(dice_weight) * dice_loss


def evaluate_unet(model, loader, device, bce_weight: float, dice_weight: float) -> dict:
    """Return validation loss and Dice/IoU on FAKE images only (threshold 0.5)."""
    model.eval()
    total_loss, n_seen = 0.0, 0
    tp = fp = fn = 0.0          # pixel counts over fake validation images
    n_fakes = 0
    with torch.no_grad():
        for images, labels, masks, _meta in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images)                       # [B, 1, H, W]
                loss = unet_loss(logits, masks, bce_weight, dice_weight)
            total_loss += float(loss.item()) * len(labels)
            n_seen += len(labels)

            # Dice / IoU ONLY for fake images (real masks are trivially empty).
            fake = labels == 1
            if fake.any():
                probs_fake = torch.sigmoid(logits[fake].float())
                target_fake = masks[fake].float()
                pred_bin = probs_fake >= 0.5
                tp += float((pred_bin & (target_fake >= 0.5)).sum().item())
                fp += float((pred_bin & (target_fake < 0.5)).sum().item())
                fn += float(((~pred_bin) & (target_fake >= 0.5)).sum().item())
                n_fakes += int(fake.sum().item())

    if n_fakes == 0:
        dice_fake = iou_fake = float("nan")
    else:
        eps = 1e-9
        dice_fake = float((2.0 * tp + eps) / (2.0 * tp + fp + fn + eps))
        iou_fake = float((tp + eps) / (tp + fp + fn + eps))
    return {
        "loss": total_loss / max(n_seen, 1),
        "dice_fake": dice_fake,
        "iou_fake": iou_fake,
        "n_fakes": n_fakes,
        "n": n_seen,
    }


def plot_unet_curves(cfg: dict, log_path: Path, out_path: Path, best_epoch=None,
                     smoke: bool = False) -> None:
    """Draw loss curves and validation Dice/IoU (fakes only) from the epoch CSV."""
    log_df = pd.read_csv(log_path)
    if len(log_df) == 0:
        return
    epochs = log_df["epoch"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    axes[0].plot(epochs, log_df["train_loss"], marker="o", color="#2b6cb0", label="train loss (BCE + Dice)")
    axes[0].plot(epochs, log_df["val_loss"], marker="s", color="#c53030", label="val loss (all val images)")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss (lower is better)")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, log_df["val_dice_fake"], marker="o", color="#2b6cb0", label="val Dice (fakes)")
    axes[1].plot(epochs, log_df["val_iou_fake"], marker="s", color="#2f855a", label="val IoU (fakes)")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("score (higher is better)")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_title("Validation localisation (fake images, threshold 0.5)")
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
    fig.suptitle(f"U-Net localiser training curves - {tag}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    sync_to_drive(cfg, out_path, smoke)


def plot_unet_predictions(cfg: dict, model, val_loader, device, out_path: Path,
                          smoke: bool = False, n: int = 8) -> int:
    """Figure with n validation FAKE images: image / ground-truth mask / predicted mask."""
    model.eval()
    images_list, masks_list, ids_list = [], [], []
    for images, labels, masks, meta in val_loader:
        for i in range(len(labels)):
            if int(labels[i]) == 1 and len(images_list) < n:
                images_list.append(images[i])
                masks_list.append(masks[i])
                ids_list.append(str(meta["sample_id"][i]))
        if len(images_list) >= n:
            break
    if not images_list:
        print("  [unet] no fake validation images found - prediction figure skipped.")
        return 0

    batch = torch.stack(images_list).to(device)              # [N, 3, H, W] normalised
    with torch.no_grad():
        probs = torch.sigmoid(model(batch).float()).cpu()    # [N, 1, H, W]
    gt_masks = torch.stack(masks_list).float()               # [N, 1, H, W] 0/1

    # Undo ImageNet normalisation ONLY for display.
    mean = torch.tensor(cfg["imagenet"]["mean"], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(cfg["imagenet"]["std"], dtype=torch.float32).view(3, 1, 1)
    shown_images = torch.clamp(torch.stack(images_list) * std + mean, 0.0, 1.0)

    count = len(images_list)
    fig, axes = plt.subplots(count, 3, figsize=(9.4, 2.45 * count + 0.4),
                             layout="constrained", squeeze=False)
    col_titles = ("validation image (fake)", "ground-truth mask", "predicted mask (p >= 0.5)")
    for c in range(3):
        axes[0, c].set_title(col_titles[c], fontsize=10)
    for r in range(count):
        pred_bin = (probs[r:r + 1] >= 0.5).float()
        dice_r, _iou_r = binary_dice_iou(probs[r:r + 1], gt_masks[r:r + 1], threshold=0.5)
        axes[r, 0].imshow(shown_images[r].permute(1, 2, 0).numpy())
        axes[r, 0].set_ylabel(ids_list[r], fontsize=8)
        axes[r, 1].imshow(gt_masks[r, 0].numpy(), cmap="gray", vmin=0, vmax=1)
        axes[r, 2].imshow(pred_bin[0, 0].numpy(), cmap="gray", vmin=0, vmax=1)
        axes[r, 2].set_title(f"Dice = {dice_r:.3f} (row {r + 1})", fontsize=8, color="#2b6cb0")
        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    tag = "SMOKE" if smoke else "trained best checkpoint"
    fig.suptitle(f"U-Net localiser on validation fakes - {tag}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    sync_to_drive(cfg, out_path, smoke)
    return count


def train_unet(cfg: dict, smoke: bool = False, resume: bool = False) -> dict:
    """Run (or resume) U-Net training and return a small summary dict."""
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    device = get_device(smoke=smoke)
    dirs = get_output_dirs(cfg, smoke=smoke)
    unet_cfg = cfg["training"]["unet"]

    max_epochs = int(cfg["training"].get("smoke", {}).get("max_epochs", 1)) if smoke \
        else int(unet_cfg["max_epochs"])
    patience = int(unet_cfg["patience"])
    lr = float(unet_cfg["lr"])
    weight_decay = float(unet_cfg["weight_decay"])
    bce_weight = float(unet_cfg.get("bce_weight", 1.0))
    dice_weight = float(unet_cfg.get("dice_weight", 1.0))

    best_path = dirs["models"] / "unet_best.pt"
    last_path = dirs["models"] / "unet_last.pt"
    log_path = dirs["metrics"] / "unet_log.csv"
    curves_path = dirs["figures"] / "unet_curves.png"
    pred_path = dirs["figures"] / "unet_val_predictions.png"

    train_loader, val_loader = build_train_val_loaders(cfg, smoke=smoke)
    print("=" * 78)
    print(f"U-Net localiser training  |  smoke={smoke}  resume={resume}  device={device}")
    print(f"  train images: {len(train_loader.dataset):,}   val images: {len(val_loader.dataset):,}   "
          f"batch: {train_loader.batch_size}   workers: {train_loader.num_workers}")
    print(f"  AdamW lr={lr:g} weight_decay={weight_decay:g} | max_epochs={max_epochs} patience={patience}")
    print(f"  loss = {bce_weight:g} * BCEWithLogits + {dice_weight:g} * (1 - soft Dice)")
    print(f"  outputs -> {dirs['root']}")

    # ------------------------------------------------------------------
    # 1) Optional resume from the last checkpoint (restored from Drive if needed).
    # ------------------------------------------------------------------
    checkpoint = load_checkpoint(cfg, last_path, device, smoke) if resume else None
    if resume and checkpoint is None:
        print("  [resume] no previous 'unet_last.pt' found -> starting from scratch.")

    start_epoch = 0
    best_dice = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_early = False

    use_pretrained = bool(unet_cfg.get("pretrained", True)) and checkpoint is None
    model = build_unet(cfg, pretrained=use_pretrained).to(device)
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
        best_dice = float(checkpoint["best_dice"])
        best_epoch = int(checkpoint["best_epoch"])
        epochs_without_improvement = int(checkpoint["epochs_without_improvement"])
        stopped_early = bool(checkpoint["stopped_early"])
        print(f"  [resume] restored epoch {start_epoch}/{max_epochs}, best val Dice (fakes) "
              f"{best_dice:.4f} (epoch {best_epoch})")
        restore_from_drive(cfg, log_path, smoke)

    def load_best_weights_into_model() -> bool:
        best_ckpt = load_checkpoint(cfg, best_path, device, smoke)
        if best_ckpt is None:
            return False
        model.load_state_dict(best_ckpt["model_state"])
        model.eval()
        return True

    # Already finished in an earlier session -> fast no-op (Colab cells are re-runnable).
    if resume and checkpoint is not None and (start_epoch >= max_epochs or stopped_early):
        print(f"  [resume] training already finished at epoch {start_epoch} "
              f"(stopped_early={stopped_early}); nothing to do.")
        if not curves_path.is_file() and log_path.is_file():
            plot_unet_curves(cfg, log_path, curves_path, best_epoch=best_epoch, smoke=smoke)
        if not pred_path.is_file() and load_best_weights_into_model():
            plot_unet_predictions(cfg, model, val_loader, device, pred_path, smoke=smoke)
        sync_to_drive(cfg, log_path, smoke)
        return {"epochs_run": 0, "best_epoch": best_epoch, "best_val_dice_fake": best_dice,
                "finished_already": True, "smoke": smoke}

    logger = EpochCSVLogger(log_path, UNET_LOG_COLUMNS,
                            resume=(checkpoint is not None), resume_epoch=start_epoch)

    config_snapshot = json.dumps({
        "seed": seed,
        "image_size": cfg["project"]["image_size"],
        "training": cfg["training"],
        "augmentation": cfg["augmentation"],
        "imagenet": cfg["imagenet"],
    }, sort_keys=True)

    def make_payload(epoch: int, val_metrics: dict) -> dict:
        return {
            "epoch": int(epoch),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "best_dice": float(best_dice),
            "best_epoch": int(best_epoch),
            "epochs_without_improvement": int(epochs_without_improvement),
            "stopped_early": bool(stopped_early),
            "metrics": {k: float(v) for k, v in val_metrics.items()
                        if isinstance(v, (int, float, np.floating))},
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
        for images, labels, masks, _meta in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)                        # [B, 1, H, W]
                loss = unet_loss(logits, masks, bce_weight, dice_weight)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            train_loss_sum += float(loss.item()) * len(labels)
            n_train_seen += len(labels)
        train_loss = train_loss_sum / max(n_train_seen, 1)

        # ---- validate (Dice / IoU on fake images only, threshold 0.5) ----
        val = evaluate_unet(model, val_loader, device, bce_weight, dice_weight)
        lr_used = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        # ---- model selection on validation Dice (fakes) ONLY ----
        improved = np.isfinite(val["dice_fake"]) and val["dice_fake"] > best_dice + 1e-12
        if improved:
            best_dice = float(val["dice_fake"])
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
            "val_dice_fake": float(val["dice_fake"]),
            "val_iou_fake": float(val["iou_fake"]),
            "lr": lr_used,
            "epoch_time_s": float(epoch_time),
        })
        sync_to_drive(cfg, log_path, smoke)

        # ---- save checkpoints: LAST every epoch, BEST when val Dice improves ----
        payload = make_payload(epoch, val)
        save_checkpoint(cfg, last_path, payload, smoke)
        if improved:
            save_checkpoint(cfg, best_path, payload, smoke)

        # ---- redraw curves every epoch so Drive always has the current figure ----
        plot_unet_curves(cfg, log_path, curves_path, best_epoch=best_epoch, smoke=smoke)

        epochs_run += 1
        flag = "  <-- best" if improved else ""
        print(f"  epoch {epoch:02d}/{max_epochs} ({epoch_time:5.1f}s) | train_loss {train_loss:.4f} | "
              f"val_loss {val['loss']:.4f} | val_Dice(fakes) {val['dice_fake']:.4f} | "
              f"val_IoU(fakes) {val['iou_fake']:.4f} | lr {lr_used:.2e}{flag}")
        if stopped_early and epoch < max_epochs:
            print(f"  Early stopping: validation Dice did not improve for {patience} epochs.")

    logger.close()
    sync_to_drive(cfg, log_path, smoke)
    sync_to_drive(cfg, curves_path, smoke)

    # ---- figure of 8 validation fakes using the BEST checkpoint ----
    if load_best_weights_into_model():
        shown = plot_unet_predictions(cfg, model, val_loader, device, pred_path, smoke=smoke)
    else:
        shown = 0
        print("  [unet] WARNING: best checkpoint missing - predictions figure not created.")

    print(f"Done. best epoch = {best_epoch}, best val Dice (fakes) = {best_dice:.4f}")
    print(f"  best checkpoint : {best_path}")
    print(f"  last checkpoint : {last_path}")
    print(f"  log / curves    : {log_path.name} / {curves_path.name}")
    print(f"  predictions fig : {pred_path.name} ({shown} validation fakes)")
    return {"epochs_run": epochs_run, "best_epoch": best_epoch, "best_val_dice_fake": best_dice,
            "finished_already": False, "smoke": smoke}


def main():
    parser = argparse.ArgumentParser(description="Train the U-Net localiser (train/val only).")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: project config).")
    parser.add_argument("--smoke", action="store_true",
                        help="Quick local proof: 64 images, 1 epoch, CPU, outputs/smoke/.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from outputs/models/unet_last.pt if it exists.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_unet(cfg, smoke=args.smoke, resume=args.resume)


if __name__ == "__main__":
    main()
