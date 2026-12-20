"""
classifier.py - EfficientNet-B0 real/fake classifier for MediScan-RAG (Phase 3).

WHAT THIS MODEL DOES:
  Input : one chest X-ray image  [3, 224, 224]  (ImageNet-normalised)
  Output: ONE raw logit          [1]
          real (label 0) -> negative logit, fake (label 1) -> positive logit
          probability of "fake" = sigmoid(logit). Training uses
          BCEWithLogitsLoss (numerically stable: sigmoid + BCE in one step).

WHY EFFICIENTNET-B0:
  It is small, fast on a free Colab T4 and available in torchvision with
  ImageNet-pretrained weights. We keep the convolutional feature extractor and
  replace the 1,000-class ImageNet head with Dropout + Linear(1280 -> 1).

WHAT IS IN THIS FILE:
  build_classifier(cfg, pretrained=None)        -> nn.Module (1 output logit)
  load_trained_classifier(cfg, path, device)    -> (model in eval mode, checkpoint)
  collect_logits(model, loader, device)         -> (labels, logits, sample_ids)

Preliminary screening research only - not a medical diagnostic tool.
"""

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from src.models.training_utils import load_checkpoint


def build_classifier(cfg: dict, pretrained=None) -> nn.Module:
    """Build EfficientNet-B0 with a Dropout + 1-logit head.

    Parameters
    ----------
    cfg        : parsed config.yaml (reads cfg["training"]["classifier"]).
    pretrained : True -> start from ImageNet weights, False -> random weights,
                 None -> use cfg["training"]["classifier"]["pretrained"].
                 Use False when loading our own checkpoint (weights overwritten).
    """
    clf_cfg = cfg["training"]["classifier"]
    if pretrained is None:
        pretrained = bool(clf_cfg.get("pretrained", True))
    if str(clf_cfg.get("backbone", "efficientnet_b0")) != "efficientnet_b0":
        raise ValueError(f"Unsupported classifier backbone: {clf_cfg.get('backbone')}")

    # ImageNet-pretrained weights (about 20 MB, cached by torchvision after the first download).
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)

    # The original head is Sequential(Dropout, Linear(1280, 1000)); read its input size.
    in_features = model.classifier[1].in_features
    dropout = float(clf_cfg.get("dropout", 0.2))
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, 1),          # ONE output logit: real=0, fake=1
    )
    return model


def load_trained_classifier(cfg: dict, checkpoint_path, device, smoke: bool = False):
    """Rebuild the classifier and load weights from a Phase 3 checkpoint.

    Returns (model in eval mode on device, checkpoint dict). Raises a clear
    FileNotFoundError with the command to run when the checkpoint is missing.
    """
    checkpoint = load_checkpoint(cfg, checkpoint_path, device, smoke=smoke)
    if checkpoint is None:
        raise FileNotFoundError(
            f"Classifier checkpoint not found: {checkpoint_path}. "
            "Run 'python src/models/train_classifier.py' first (add --smoke / --resume if needed)."
        )
    # pretrained=False: the ImageNet download is not needed because every weight
    # is replaced by the trained ones from the checkpoint.
    model = build_classifier(cfg, pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, checkpoint


def collect_logits(model, loader, device) -> tuple:
    """Run the classifier (no augmentation) and return per-sample results.

    Returns
    -------
    labels    : int numpy array  [N]   (0 = real, 1 = fake)
    logits    : float numpy array [N]  (raw model outputs, not probabilities)
    sample_ids: list of str       [N]  (opaque IDs, for joining with metadata)

    Inference is done in float32 without mixed precision so the logits used for
    calibration are exact and repeatable.
    """
    model.eval()
    all_labels, all_logits, all_ids = [], [], []
    with torch.no_grad():
        for images, labels, _masks, meta in loader:
            images = images.to(device)
            logits = model(images).reshape(-1)          # [B, 1] -> [B]
            all_logits.append(logits.float().cpu().numpy())
            all_labels.append(labels.cpu().numpy().astype(int))
            all_ids.extend(str(sample_id) for sample_id in meta["sample_id"])
    labels = np.concatenate(all_labels).astype(int)
    logits = np.concatenate(all_logits).astype(np.float64)
    return labels, logits, all_ids
