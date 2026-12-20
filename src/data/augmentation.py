"""
augmentation.py - light, realistic augmentations for TRAIN images only.

WHY THESE RULES:
  * Augmentation runs ONLY for the training split (dataset Train flag). Validation
    and test images are deterministic: resize (if needed) + ImageNet normalisation.
  * NO horizontal flip: mirroring a chest X-ray swaps the left and right lungs
    and moves the heart to the wrong side, which is not anatomically realistic.
  * Geometric transforms (rotation, max +-10 degrees) are applied with the SAME
    angle and centre to the image (bilinear interpolation) and to the mask
    (nearest-neighbour so the mask stays binary and aligned).
  * Photometric transforms (brightness, contrast, mild Gaussian noise, optional
    mild JPEG compression) change the IMAGE only and never the mask.
  * Real and fake training images go through EXACTLY the same random draws:
    augment_pair() never receives the label. In particular the optional JPEG
    compression uses the SAME probability and the SAME quality range
    (config: 60-95) for real and fake, so compression strength can never become
    a label cue. Phase 3 change: the quality range was widened from 70-95 to
    60-95 in config.yaml (jpeg_settings() reads it).
  * Values come from the "augmentation" section of config.yaml.

WHAT IS IN THIS FILE:
  eval_pair(image, mask, cfg)            -> deterministic resize + binarise (val/test)
  augment_pair(image, mask, cfg, rng)    -> random training augmentation (train)
  jpeg_settings(cfg)                     -> (prob, quality_min, quality_max), same for both classes
  to_normalized_tensor(image, cfg)       -> float32 [3,H,W] ImageNet-normalised tensor
  mask_to_tensor(mask)                   -> float32 [1,H,W] tensor with values 0.0 / 1.0

Preliminary screening research only - not a medical diagnostic tool.
"""

import io

import numpy as np
from PIL import Image, ImageEnhance
import torch


def _as_binary_mask(mask: Image.Image) -> Image.Image:
    """Force a mask image to mode L with pixel values strictly 0 or 1."""
    return mask.convert("L").point(lambda value: 1 if value > 0 else 0)


def eval_pair(image: Image.Image, mask: Image.Image, cfg: dict):
    """Deterministic preprocessing for validation/test: resize + binarise only.

    Images/masks are already 224x224 from preprocess.py, so the resize is a
    no-op in practice; it is kept so the evaluation pipeline is self-contained.
    """
    size = int(cfg["project"]["image_size"])
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BILINEAR)
    if mask.size != (size, size):
        # NEAREST keeps the mask binary (no blended gray borderline pixels).
        mask = mask.resize((size, size), Image.Resampling.NEAREST)
    return image.convert("RGB"), _as_binary_mask(mask)


def jpeg_settings(cfg: dict) -> tuple:
    """Return (probability, quality_min, quality_max) for JPEG augmentation.

    There is ONE setting for every image: this function does not know the
    label, so real and fake images get the same probability and the same
    uniform quality range (default 60..95 from config.yaml).
    """
    aug = cfg["augmentation"]
    prob = float(aug.get("jpeg_prob", 0.0))
    q_min = int(aug.get("jpeg_quality_min", 60))
    q_max = int(aug.get("jpeg_quality_max", 95))
    if not (1 <= q_min <= q_max <= 100):
        raise ValueError(f"Invalid JPEG quality range [{q_min}, {q_max}] in config.yaml")
    return prob, q_min, q_max


def augment_pair(image: Image.Image, mask: Image.Image, cfg: dict, rng=None):
    """Apply light random augmentation to one training (image, mask) pair.

    NOTE: this function NEVER receives the label. Every random decision below
    (rotation, brightness, contrast, noise, JPEG) is drawn in the same order
    with the same settings for every training image, real or fake.

    Parameters
    ----------
    image : PIL.Image  RGB 224x224 image.
    mask  : PIL.Image  mode L 224x224 mask with values 0/1.
    cfg   : dict       Parsed config.yaml (uses cfg["augmentation"]).
    rng   : numpy.random.Generator, optional. Pass a seeded generator for
            reproducible results. Defaults to a generator seeded from config.

    Returns
    -------
    (image, mask) with the SAME size as the inputs; the mask is still binary.
    """
    aug = cfg["augmentation"]
    if rng is None:
        rng = np.random.default_rng(int(cfg["project"]["seed"]))
    image = image.convert("RGB")
    mask = _as_binary_mask(mask)

    # ------------------------------------------------------------------
    # 1) Small rotation - IDENTICAL angle for image and mask.
    #    rotate() keeps the image size (expand=False); corners that rotate
    #    outside the frame are filled with black for the image and 0 for mask.
    # ------------------------------------------------------------------
    max_rotation = float(aug.get("rotation_degrees", 0.0))
    if max_rotation > 0:
        angle = float(rng.uniform(-max_rotation, max_rotation))
        if angle != 0.0:
            # Same centre of rotation (the image centre) for both calls.
            image = image.rotate(angle, resample=Image.Resampling.BILINEAR,
                                 expand=False, fillcolor=(0, 0, 0))
            mask = mask.rotate(angle, resample=Image.Resampling.NEAREST,
                               expand=False, fillcolor=0)

    # ------------------------------------------------------------------
    # 2) Brightness and contrast jitter - image only, never the mask.
    #    factor in [1 - max_jitter, 1 + max_jitter].
    # ------------------------------------------------------------------
    brightness = float(aug.get("brightness", 0.0))
    if brightness > 0:
        factor = float(rng.uniform(1.0 - brightness, 1.0 + brightness))
        image = ImageEnhance.Brightness(image).enhance(factor)

    contrast = float(aug.get("contrast", 0.0))
    if contrast > 0:
        factor = float(rng.uniform(1.0 - contrast, 1.0 + contrast))
        image = ImageEnhance.Contrast(image).enhance(factor)

    # ------------------------------------------------------------------
    # 3) Mild Gaussian noise - image only, with probability noise_prob.
    #    Applied on a 0..1 scale with std up to noise_max_sigma, then clipped.
    # ------------------------------------------------------------------
    if rng.random() < float(aug.get("noise_prob", 0.0)):
        sigma = float(rng.uniform(0.0, float(aug.get("noise_max_sigma", 0.0))))
        if sigma > 0:
            pixels = np.asarray(image, dtype=np.float32) / 255.0
            noise = rng.normal(0.0, sigma, size=pixels.shape).astype(np.float32)
            pixels = np.clip(pixels + noise, 0.0, 1.0)
            image = Image.fromarray((pixels * 255.0).astype(np.uint8), mode="RGB")

    # ------------------------------------------------------------------
    # 4) Optional mild JPEG compression simulation - image only.
    #    Save the image into memory as JPEG and read it back. The SAME
    #    probability and the SAME random quality range (config: 60-95) are
    #    used for real and fake images, so the compression strength is an
    #    independent random draw and cannot act as a label cue.
    # ------------------------------------------------------------------
    jpeg_prob, q_min, q_max = jpeg_settings(cfg)
    if rng.random() < jpeg_prob:
        quality = int(rng.integers(q_min, q_max + 1))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            image = decoded.convert("RGB")  # decode while the buffer is open

    # The mask was only rotated (nearest-neighbour); enforce binary values again.
    return image, _as_binary_mask(mask)


def to_normalized_tensor(image: Image.Image, cfg: dict) -> torch.Tensor:
    """Convert a PIL RGB image to a float32 [3, H, W] tensor normalised with ImageNet stats.

    Steps: uint8 [H,W,3] -> float32 / 255 -> NCHW -> (x - mean) / std per channel.
    """
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()  # H,W,C -> C,H,W
    mean = torch.tensor(cfg["imagenet"]["mean"], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(cfg["imagenet"]["std"], dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def mask_to_tensor(mask: Image.Image) -> torch.Tensor:
    """Convert a binary mode-L mask to a float32 [1, H, W] tensor with values 0.0/1.0."""
    array = (np.asarray(mask.convert("L"), dtype=np.uint8) > 0).astype(np.float32)
    return torch.from_numpy(array).unsqueeze(0)  # add channel dimension -> [1, H, W]
