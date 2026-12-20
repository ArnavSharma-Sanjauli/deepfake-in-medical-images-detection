"""
unet.py - hand-written U-Net localiser with a pretrained ResNet18 encoder (Phase 3).

WHAT THIS MODEL DOES:
  Input : chest X-ray                 [B, 3, 224, 224]  (ImageNet-normalised)
  Output: forged-region logits        [B, 1, 224, 224]  (SAME height and width
          as the input). sigmoid(output) = probability that a pixel belongs to
          the manipulated / AI-generated region. For REAL training images the
          ground-truth mask is all zeros, so the network learns to output an
          empty mask on genuine X-rays.

WHY A RESNET18 ENCODER + SIMPLE DECODER:
  ResNet18 pretrained on ImageNet already knows basic edges and textures.
  The encoder downsamples 224 -> 112 -> 56 -> 28 -> 14 -> 7; the decoder walks
  back up with bilinear upsampling (no learned transposed convolutions, fewer
  parameters) and concatenates ("skip connection") the encoder feature map of
  the same resolution so fine boundaries survive. A final 1x1 convolution
  produces ONE logit channel per pixel.

WHAT IS IN THIS FILE:
  _conv_block(in_ch, out_ch)   -> Conv3x3 + BatchNorm + ReLU, twice
  _upsample(x, size)           -> bilinear resize of a feature map
  UNetLocalizer                -> the network (encoder + skip connections + decoder)
  build_unet(cfg, pretrained)  -> UNetLocalizer using config.yaml

Training lives in src/models/train_unet.py (loss = BCE + soft Dice).

Preliminary screening research only - not a medical diagnostic tool.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Two 3x3 convolutions with BatchNorm + ReLU (the standard U-Net block)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


def _upsample(x: torch.Tensor, size) -> torch.Tensor:
    """Bilinear upsampling to an exact (H, W) size (avoids odd-size rounding bugs)."""
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class UNetLocalizer(nn.Module):
    """ResNet18 encoder + U-Net skip-connection decoder -> 1 logit channel."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        # Encoder pretrained on ImageNet (unless pretrained=False, e.g. in tests).
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        encoder = resnet18(weights=weights)

        # --- encoder stages (reused from ResNet18) ---
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)  # 64 ch, H/2
        self.pool = encoder.maxpool                                          # H/4
        self.layer1 = encoder.layer1   # 64 ch,  H/4
        self.layer2 = encoder.layer2   # 128 ch, H/8
        self.layer3 = encoder.layer3   # 256 ch, H/16
        self.layer4 = encoder.layer4   # 512 ch, H/32

        # --- decoder blocks: (upsampled deeper features + encoder skip) -> features ---
        self.dec4 = _conv_block(512 + 256, 128)   # H/16
        self.dec3 = _conv_block(128 + 128, 96)    # H/8
        self.dec2 = _conv_block(96 + 64, 64)      # H/4
        self.dec1 = _conv_block(64 + 64, 32)      # H/2
        self.dec0 = _conv_block(32 + 3, 16)       # H   (skip from the input image)
        self.head = nn.Conv2d(16, 1, kernel_size=1)  # 1-channel mask logit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]                     # (H, W)
        s1 = self.stem(x)                             # [B, 64,  H/2,  W/2]
        s2 = self.layer1(self.pool(s1))               # [B, 64,  H/4,  W/4]
        s3 = self.layer2(s2)                          # [B, 128, H/8,  W/8]
        s4 = self.layer3(s3)                          # [B, 256, H/16, W/16]
        bottom = self.layer4(s4)                      # [B, 512, H/32, W/32]

        # Walk up: upsample, concatenate the matching skip, then convolve.
        d = self.dec4(torch.cat([_upsample(bottom, s4.shape[-2:]), s4], dim=1))
        d = self.dec3(torch.cat([_upsample(d, s3.shape[-2:]), s3], dim=1))
        d = self.dec2(torch.cat([_upsample(d, s2.shape[-2:]), s2], dim=1))
        d = self.dec1(torch.cat([_upsample(d, s1.shape[-2:]), s1], dim=1))
        d = self.dec0(torch.cat([_upsample(d, input_size), x], dim=1))
        return self.head(d)                           # [B, 1, H, W] logits


def build_unet(cfg: dict, pretrained=None) -> nn.Module:
    """Build the U-Net localiser using cfg['training']['unet'].

    pretrained=None -> use cfg['training']['unet']['pretrained'] (True on Colab).
    Pass pretrained=False when loading our own checkpoint or in fast unit tests.
    """
    unet_cfg = cfg["training"]["unet"]
    if pretrained is None:
        pretrained = bool(unet_cfg.get("pretrained", True))
    if str(unet_cfg.get("backbone", "resnet18")) != "resnet18":
        raise ValueError(f"Unsupported U-Net encoder: {unet_cfg.get('backbone')} (only resnet18)")
    return UNetLocalizer(pretrained=bool(pretrained))
