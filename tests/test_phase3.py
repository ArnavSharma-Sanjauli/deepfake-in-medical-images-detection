"""
test_phase3.py - unit tests for the Phase 3 models and training utilities of MediScan-RAG.

Run with:   python -m unittest discover -s tests -v

What is checked (the Phase 3 requirements):
  * config.yaml holds the Phase 3 settings (JPEG augmentation range 60-95 with
    the SAME probability/range for real and fake, classifier / U-Net settings,
    abstention target, smoke-test sizes)
  * augment_pair() records the same JPEG probability and quality range for any
    mask / image (it never receives a label), qualities stay inside 60..95
  * the classifier outputs exactly ONE logit (Dropout + Linear -> 1)
  * the U-Net output has the SAME height and width as its input (also for
    odd sizes), and its BCE + soft-Dice loss behaves sensibly
  * temperature scaling never increases validation NLL (on synthetic logits and
    on the saved smoke-test artifact, if present)
  * the abstain thresholds satisfy lo < hi, meet the selective-accuracy target
    when reachable, and predict_with_abstain() returns ONLY "Real", "Fake" or
    "Inconclusive"
  * training utilities: AUROC / Dice / IoU, epoch CSV resume, checkpoint
    round-trip, Drive mirror + restore, smoke loaders (train + val only)
  * the slice report derives editors and compression groups from real metadata
    and flags a slice only when |AUROC - overall| > 0.10
  * Phase 3 training / evaluation scripts never reference the test split

Tests that need the trained smoke-test artifacts (outputs/smoke/...) are
skipped automatically when those files do not exist yet. Create them with:
    python src/models/train_classifier.py --smoke
    python src/models/calibration.py --smoke
    python src/models/abstain.py --smoke
    python src/evaluation/slice_report.py --smoke
    python src/models/train_unet.py --smoke

Preliminary screening research only - not a medical diagnostic tool.
"""

import copy
import inspect
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn

from src.data.augmentation import augment_pair, jpeg_settings
from src.evaluation.slice_report import (
    FLAG_THRESHOLD,
    _slice_metrics,
    build_slice_tables,
    compression_groups_from_report,
    editor_from_raw_path,
)
from src.models.abstain import (
    ALLOWED_STATUSES,
    coverage_curve,
    pick_abstain_thresholds,
    predict_with_abstain,
)
from src.models.calibration import (
    TEMPERATURE_MAX,
    TEMPERATURE_MIN,
    apply_temperature,
    calibration_metrics,
    expected_calibration_error,
    fit_temperature,
    nll_from_probs,
    reliability_bins,
    sigmoid,
)
from src.models.classifier import build_classifier, collect_logits, load_trained_classifier
from src.models.train_classifier import load_pos_weight
from src.models.train_unet import unet_loss
from src.models.training_utils import (
    CLASSIFIER_LOG_COLUMNS,
    UNET_LOG_COLUMNS,
    EpochCSVLogger,
    _stratified_subset_indices,
    binary_auroc,
    binary_dice_iou,
    build_train_val_loaders,
    get_drive_outputs,
    get_output_dirs,
    load_checkpoint,
    restore_from_drive,
    save_checkpoint,
    save_json,
    sync_to_drive,
)
from src.models.unet import build_unet
from src.utils.config import get_path, load_config

SMOKE_ROOT = PROJECT_ROOT / "outputs" / "smoke"
SMOKE_MODELS = SMOKE_ROOT / "models"
SMOKE_METRICS = SMOKE_ROOT / "metrics"
NO_DRIVE = {"MEDISCAN_DRIVE_OUTPUTS": ""}  # makes get_drive_outputs fall back to config


def _synthetic_rgb(size: int = 128, value: int = 90) -> Image.Image:
    """Simple deterministic RGB image with a bright square (no dataset needed)."""
    array = np.full((size, size, 3), value, dtype=np.uint8)
    array[30:70, 25:65] = 220
    return Image.fromarray(array, mode="RGB")


def _synthetic_mask(size: int = 128, nonzero: bool = True) -> Image.Image:
    """Binary L mask: either an all-zero mask (real) or a filled square (fake)."""
    array = np.zeros((size, size), dtype=np.uint8)
    if nonzero:
        array[30:70, 25:65] = 1
    return Image.fromarray(array, mode="L")


class _RecordingRng:
    """Wrap a real numpy Generator and record every integers() call.

    augment_pair() only uses .random(), .uniform(), .normal() and .integers().
    Recording the integers() calls shows exactly whether (and with which range)
    the JPEG compression step was applied to an image.
    """

    def __init__(self, seed: int):
        self._rng = np.random.default_rng(int(seed))
        self.quality_calls = []      # every integers(low, high) call = (low, high)
        self.sampled_qualities = []  # value returned for each call

    def random(self) -> float:
        return float(self._rng.random())

    def uniform(self, low, high) -> float:
        return float(self._rng.uniform(low, high))

    def normal(self, loc, scale, size=None):
        return self._rng.normal(loc, scale, size=size)

    def integers(self, low, high) -> int:
        value = int(self._rng.integers(int(low), int(high)))
        self.quality_calls.append((int(low), int(high)))
        self.sampled_qualities.append(value)
        return value


class TestConfigAndAugmentation(unittest.TestCase):
    """config.yaml Phase 3 values and the label-independent JPEG augmentation."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()

    def test_config_phase3_values(self):
        cfg = self.cfg
        self.assertEqual(int(cfg["project"]["phase"]), 3)
        self.assertEqual(int(cfg["project"]["seed"]), 42)
        self.assertEqual(int(cfg["project"]["image_size"]), 224)

        # Requirement 1: JPEG quality range 60-95, applied with the same probability.
        aug = cfg["augmentation"]
        self.assertEqual(int(aug["jpeg_quality_min"]), 60)
        self.assertEqual(int(aug["jpeg_quality_max"]), 95)
        self.assertAlmostEqual(float(aug["jpeg_prob"]), 0.3)
        self.assertEqual(jpeg_settings(cfg), (0.3, 60, 95))
        # No horizontal flip setting is configured anywhere in augmentation.
        self.assertFalse(any("flip" in key.lower() for key in aug))

        # Requirement 2-3: classifier settings.
        clf = cfg["training"]["classifier"]
        self.assertEqual(clf["backbone"], "efficientnet_b0")
        self.assertTrue(clf["pretrained"])
        self.assertAlmostEqual(float(clf["dropout"]), 0.2)
        self.assertAlmostEqual(float(clf["lr"]), 1e-4)
        self.assertAlmostEqual(float(clf["weight_decay"]), 1e-4)
        self.assertEqual(int(clf["max_epochs"]), 15)
        self.assertEqual(int(clf["patience"]), 4)
        self.assertEqual(clf["pos_weight_path"], "outputs/metrics/class_weights.json")

        # Requirement 7-8: U-Net settings.
        unet = cfg["training"]["unet"]
        self.assertEqual(unet["backbone"], "resnet18")
        self.assertTrue(unet["pretrained"])
        self.assertAlmostEqual(float(unet["lr"]), 3e-4)
        self.assertAlmostEqual(float(unet["weight_decay"]), 1e-4)
        self.assertEqual(int(unet["max_epochs"]), 20)
        self.assertEqual(int(unet["patience"]), 5)

        # Requirement 4-5: calibration and abstention.
        self.assertEqual(int(cfg["calibration"]["n_bins"]), 15)
        self.assertAlmostEqual(float(cfg["abstention"]["target_selective_accuracy"]), 0.95)

        # Smoke test isolation: 64 images = 48 train + 16 val, batch 8.
        smoke = cfg["training"]["smoke"]
        self.assertEqual(int(smoke["num_images"]), 64)
        self.assertEqual(int(smoke["num_train"]), 48)
        self.assertEqual(int(smoke["num_images"]) - int(smoke["num_train"]), 16)
        self.assertEqual(int(smoke["batch_size"]), 8)
        self.assertEqual(cfg["paths"]["smoke_dir"], "outputs/smoke")
        self.assertIn("drive_outputs", cfg["paths"])

    def test_pos_weight_comes_from_class_weights_json(self):
        pos_weight, path = load_pos_weight(self.cfg)
        self.assertTrue(path.is_file())
        weights = json.loads(path.read_text(encoding="utf-8"))["class_weights"]
        self.assertAlmostEqual(pos_weight, float(weights["1"]) / float(weights["0"]), places=12)
        # 2,797 fakes vs 2,572 reals -> slightly below 1.0 (= 2572 / 2797).
        self.assertAlmostEqual(pos_weight, 2572 / 2797, places=5)

    def test_jpeg_settings_validation(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["augmentation"]["jpeg_quality_min"] = 90
        cfg["augmentation"]["jpeg_quality_max"] = 60
        with self.assertRaises(ValueError):
            jpeg_settings(cfg)

    def test_jpeg_augmentation_same_probability_and_range_for_real_and_fake(self):
        # augment_pair() has no label parameter at all -> it cannot treat classes differently.
        params = list(inspect.signature(augment_pair).parameters)
        self.assertEqual(params, ["image", "mask", "cfg", "rng"])
        cfg = self.cfg
        image = _synthetic_rgb()
        n_trials = 120
        results = {}
        for kind, mask in (("real", _synthetic_mask(nonzero=False)),
                           ("fake", _synthetic_mask(nonzero=True))):
            rng = _RecordingRng(seed=2024)          # SAME seed for both mask kinds
            before = 0
            applied_flags = []
            masks_kept_shape = True
            for _ in range(n_trials):
                out_image, out_mask = augment_pair(image, mask, cfg, rng)
                if out_image.size != image.size or out_mask.size != mask.size:
                    masks_kept_shape = False
                applied_flags.append(len(rng.quality_calls) > before)
                before = len(rng.quality_calls)
            results[kind] = {
                "calls": list(rng.quality_calls),
                "qualities": list(rng.sampled_qualities),
                "flags": applied_flags,
                "shape_ok": masks_kept_shape,
            }

            # Every JPEG attempt draws quality from [60, 95] inclusive (high is exclusive).
            self.assertTrue(all(call == (60, 96) for call in rng.quality_calls))
            self.assertTrue(all(60 <= q <= 95 for q in rng.sampled_qualities))
            self.assertTrue(masks_kept_shape)
            fraction = float(np.mean(applied_flags))
            self.assertGreater(fraction, 0.15, f"JPEG applied too rarely for {kind}: {fraction}")
            self.assertLess(fraction, 0.45, f"JPEG applied too often for {kind}: {fraction}")

        # Real-mask and fake-mask runs with the same seed make exactly the same draws.
        self.assertEqual(results["real"]["calls"], results["fake"]["calls"])
        self.assertEqual(results["real"]["qualities"], results["fake"]["qualities"])
        self.assertEqual(results["real"]["flags"], results["fake"]["flags"])
        # The widened 60-95 range is really used (values below the old 70 floor occur).
        self.assertTrue(any(q < 70 for q in results["fake"]["qualities"]))
        self.assertGreater(len(results["fake"]["qualities"]), 10)


class TestClassifierModel(unittest.TestCase):
    """EfficientNet-B0 classifier with a single output logit."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()

    def test_classifier_has_dropout_and_single_logit_head(self):
        # pretrained=False -> no download / cache needed for this architecture test.
        model = build_classifier(self.cfg, pretrained=False)
        self.assertIsInstance(model.classifier, nn.Sequential)
        self.assertIsInstance(model.classifier[0], nn.Dropout)
        self.assertAlmostEqual(float(model.classifier[0].p),
                               float(self.cfg["training"]["classifier"]["dropout"]))
        self.assertIsInstance(model.classifier[1], nn.Linear)
        self.assertEqual(model.classifier[1].out_features, 1)   # ONE logit
        self.assertEqual(model.classifier[1].in_features, 1280)

    def test_classifier_outputs_one_logit_per_image(self):
        model = build_classifier(self.cfg, pretrained=False).eval()
        with torch.no_grad():
            output = model(torch.zeros(2, 3, 224, 224))
        self.assertEqual(tuple(output.shape), (2, 1))
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(output.dtype, torch.float32)

    def test_saved_smoke_classifier_loads(self):
        path = SMOKE_MODELS / "classifier_best.pt"
        if not path.is_file():
            self.skipTest("smoke classifier checkpoint not found (run train_classifier.py --smoke)")
        model, checkpoint = load_trained_classifier(self.cfg, path, torch.device("cpu"), smoke=True)
        self.assertFalse(model.training)                        # eval mode for inference
        self.assertEqual(int(checkpoint["epoch"]), 1)
        self.assertTrue(checkpoint["smoke"])
        self.assertIn("model_state", checkpoint)
        self.assertIn("optimizer_state", checkpoint)
        self.assertIn("scheduler_state", checkpoint)
        self.assertIn("config_snapshot", checkpoint)
        with torch.no_grad():
            logits = model(torch.zeros(1, 3, 224, 224))
        self.assertEqual(tuple(logits.shape), (1, 1))
        self.assertTrue(torch.isfinite(logits).all())


class TestUnetModel(unittest.TestCase):
    """Hand-written ResNet18-encoder U-Net with skip connections."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.model = build_unet(cls.cfg, pretrained=False).eval()

    def test_unet_output_same_height_and_width_as_input(self):
        with torch.no_grad():
            for height, width in ((224, 224), (160, 96)):
                x = torch.zeros(1, 3, height, width)
                y = self.model(x)
                self.assertEqual(tuple(y.shape), (1, 1, height, width),
                                 f"U-Net changed spatial size for input {height}x{width}")
                self.assertTrue(torch.isfinite(y).all())

    def test_unet_uses_skip_connections_and_resnet18_encoder(self):
        self.assertTrue(hasattr(self.model, "dec4") and hasattr(self.model, "dec0"))
        # dec0 receives the upsampled decoder features (32) PLUS the 3 input channels.
        self.assertEqual(self.model.dec0[0].in_channels, 32 + 3)
        self.assertEqual(self.model.layer4[-1].conv2.out_channels, 512)   # ResNet18 width
        self.assertEqual(self.model.head.out_channels, 1)                  # 1 mask logit

    def test_unet_loss_bce_plus_soft_dice(self):
        # Near-perfect prediction: very confident and correct -> loss ~ 0.
        target = torch.zeros(1, 1, 8, 8)
        target[:, :, 1:5, 2:6] = 1.0
        perfect_logits = torch.where(target > 0.5, 20.0, -20.0).requires_grad_(True)
        loss_perfect = unet_loss(perfect_logits, target)
        self.assertLess(float(loss_perfect.item()), 0.01)
        loss_perfect.backward()
        self.assertIsNotNone(perfect_logits.grad)
        self.assertTrue(torch.isfinite(perfect_logits.grad).all())

        # Real image (all-zero mask) with confident positive logits -> large loss.
        zeros = torch.zeros(1, 1, 8, 8)
        loss_real_positive = unet_loss(torch.full((1, 1, 8, 8), 5.0), zeros)
        self.assertGreater(float(loss_real_positive.item()), 2.0)
        # Confident negative logits on an all-zero mask -> small loss.
        loss_real_negative = unet_loss(torch.full((1, 1, 8, 8), -8.0), zeros)
        self.assertLess(float(loss_real_negative.item()), 0.05)

    def test_saved_smoke_unet_loads(self):
        path = SMOKE_MODELS / "unet_best.pt"
        if not path.is_file():
            self.skipTest("smoke U-Net checkpoint not found (run train_unet.py --smoke)")
        checkpoint = load_checkpoint(self.cfg, path, torch.device("cpu"), smoke=True)
        self.assertIsNotNone(checkpoint)
        model = build_unet(self.cfg, pretrained=False).eval()
        model.load_state_dict(checkpoint["model_state"])
        with torch.no_grad():
            y = model(torch.zeros(1, 3, 224, 224))
        self.assertEqual(tuple(y.shape), (1, 1, 224, 224))
        self.assertTrue(torch.isfinite(y).all())
        self.assertGreater(float(checkpoint["best_dice"]), 0.0)


class TestTemperatureCalibration(unittest.TestCase):
    """Temperature scaling fitted on validation logits."""

    def test_temperature_scaling_does_not_increase_validation_nll(self):
        rng = np.random.default_rng(7)
        labels = rng.integers(0, 2, size=600)
        # Over-confident: about 12% of the predictions are confidently WRONG
        # (sign flipped) with |logit| ~ 3. The model should be softened (T > 1).
        signed = 2 * labels - 1
        flipped = rng.random(len(labels)) < 0.12
        directions = np.where(flipped, -signed, signed)
        cases = {"overconfident": (directions * rng.normal(3.0, 1.0, size=600), labels)}
        # Under-confident and random-ish logits (pure noise -> T > 1 expected).
        labels = rng.integers(0, 2, size=600)
        cases["underconfident"] = ((2 * labels - 1) * 0.3, labels)
        labels = rng.integers(0, 2, size=600)
        cases["noise_logits"] = (rng.normal(0.0, 3.0, size=600), labels)

        for name, (logits, y) in cases.items():
            nll_before = nll_from_probs(sigmoid(logits), y)
            temperature = fit_temperature(logits, y)
            self.assertGreaterEqual(temperature, TEMPERATURE_MIN, name)
            self.assertLessEqual(temperature, TEMPERATURE_MAX, name)
            nll_after = nll_from_probs(sigmoid(logits / temperature), y)
            self.assertLessEqual(nll_after, nll_before + 1e-9,
                                 f"{name}: calibration increased the validation NLL")
            # ECE is also reported after calibration.
            self.assertTrue(np.isfinite(expected_calibration_error(sigmoid(logits / temperature), y)))

        # The clearly over-confident case must actually improve and soften (T > 1).
        logits, y = cases["overconfident"]
        t_over = fit_temperature(logits, y)
        self.assertGreater(t_over, 1.0)
        self.assertLess(nll_from_probs(sigmoid(logits / t_over), y),
                        nll_from_probs(sigmoid(logits), y))

    def test_temperature_is_one_when_nothing_to_improve(self):
        # Perfectly balanced, uninformative logits: gradient is zero -> T stays 1.0.
        logits = np.zeros(200)
        labels = np.array([0, 1] * 100)
        temperature = fit_temperature(logits, labels)
        self.assertAlmostEqual(temperature, 1.0, places=6)

    def test_calibration_metric_helpers(self):
        # Perfect predictions: NLL ~ 0, Brier 0, ECE 0.
        probs = np.array([0.0, 0.0, 1.0, 1.0])
        labels = np.array([0, 0, 1, 1])
        self.assertLess(nll_from_probs(probs, labels), 1e-9)
        metrics = calibration_metrics(np.array([-50.0, -50.0, 50.0, 50.0]), labels, 1.0, n_bins=10)
        self.assertEqual(set(metrics.keys()), {"nll", "brier", "ece", "mce"})
        self.assertLess(metrics["brier"], 1e-9)
        self.assertLess(metrics["ece"], 1e-9)
        # Uninformative predictions: NLL = log(2), Brier = 0.25.
        flat = np.full(10, 0.5)
        self.assertAlmostEqual(nll_from_probs(flat, np.array([0, 1] * 5)), float(np.log(2)), places=9)
        self.assertAlmostEqual(calibration_metrics(np.zeros(10), np.array([0, 1] * 5), 1.0)["brier"], 0.25)
        bins = reliability_bins(np.linspace(0.0, 1.0, 21), np.array([0] * 10 + [1] * 11), n_bins=10)
        self.assertEqual(len(bins), 10)
        self.assertEqual(sum(b["count"] for b in bins), 21)
        self.assertEqual(bins[0]["count"], 2)    # 0.00, 0.05 -> [0.0, 0.1)
        self.assertEqual(bins[-1]["count"], 3)   # 0.90, 0.95, 1.00 -> [0.9, 1.0] (closed)
        # Temperature must be positive.
        with self.assertRaises(ValueError):
            apply_temperature(np.array([0.1]), 0.0)
        self.assertTrue(np.allclose(apply_temperature(np.array([0.0]), 1.0), 0.5))

    def test_saved_smoke_calibration_artifact(self):
        path = SMOKE_MODELS / "temperature.json"
        if not path.is_file():
            self.skipTest("smoke temperature.json not found (run calibration.py --smoke)")
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(payload["smoke"])
        self.assertIn("validation", payload["fitted_on"])
        self.assertGreaterEqual(payload["temperature"], TEMPERATURE_MIN)
        self.assertLessEqual(payload["temperature"], TEMPERATURE_MAX)
        self.assertLessEqual(payload["after"]["nll"], payload["before"]["nll"] + 1e-9)
        for section in ("before", "after"):
            self.assertEqual(set(payload[section].keys()), {"nll", "brier", "ece", "mce"})
            self.assertTrue(all(np.isfinite(v) for v in payload[section].values()))


class TestAbstain(unittest.TestCase):
    """Real / Fake / Inconclusive thresholds and predict_with_abstain()."""

    def test_thresholds_lo_lt_hi_and_widest_coverage_on_hand_example(self):
        # 43 reals (40 at p=0.1, 3 confidently wrong at p=0.6) and
        # 47 fakes (45 at p=0.9, 2 confidently wrong at p=0.4).
        # Forcing p >= 0.5 is right for 85/90 = 94.4% (below the 95% target).
        # Candidates: lo in {0.0, 0.1, 0.4}, hi in {0.6, 0.9, 1.0}.
        #   (lo=0.1, hi=0.6): accepts 40 real + 45 fake + 3 wrong reals = 88, 85 right (96.6%)
        #   (lo=0.1, hi=0.9): accepts 85, 85 right (100%) but lower coverage
        #   (lo=0.4, hi=0.6): accepts all 90, 85 right (94.4% < 95%, rejected)
        # So the widest valid coverage is 88/90 = 97.8%.
        probs = np.array([0.1] * 40 + [0.6] * 3 + [0.4] * 2 + [0.9] * 45)
        labels = np.array([0] * 43 + [1] * 47)
        forced_accuracy = float(np.mean((probs >= 0.5).astype(int) == labels))
        self.assertAlmostEqual(forced_accuracy, 85 / 90, places=12)
        self.assertLess(forced_accuracy, 0.95)
        result = pick_abstain_thresholds(probs, labels, target_accuracy=0.95)

        self.assertTrue(result["target_met"])
        self.assertGreaterEqual(result["lo"], 0.0)
        self.assertLess(result["lo"], result["hi"])
        self.assertLessEqual(result["hi"], 1.0)
        self.assertGreaterEqual(result["selective_accuracy"], 0.95 - 1e-12)
        self.assertGreater(result["coverage"], 0.0)
        self.assertLessEqual(result["coverage"], 1.0)
        self.assertEqual(result["accepted"], 88)
        self.assertEqual(result["correct_accepted"], 85)
        self.assertAlmostEqual(result["coverage"], 88 / 90, places=12)
        self.assertAlmostEqual(result["selective_accuracy"], 85 / 88, places=12)
        self.assertLess(result["coverage"], 1.0)        # cannot accept all 90 (94.4% < 95%)
        self.assertAlmostEqual(result["lo"], 0.1, places=12)
        self.assertAlmostEqual(result["hi"], 0.6, places=12)
        # Recompute the accepted / correct counts directly from the chosen thresholds.
        accepted_mask = (probs <= result["lo"]) | (probs >= result["hi"])
        self.assertEqual(int(accepted_mask.sum()), result["accepted"])
        self.assertEqual(int((accepted_mask & ((probs <= result["lo"]) & (labels == 0)
                                              | (probs >= result["hi"]) & (labels == 1))).sum()),
                         result["correct_accepted"])

    def test_thresholds_fallback_when_target_unreachable(self):
        # Two items with the SAME probability but different labels: no threshold
        # can ever get 100% selective accuracy.
        result = pick_abstain_thresholds(np.array([0.2, 0.2]), np.array([0, 1]), target_accuracy=1.0)
        self.assertFalse(result["target_met"])
        self.assertLess(result["lo"], result["hi"])
        self.assertEqual(result["accepted"], 2)
        self.assertAlmostEqual(result["selective_accuracy"], 0.5)

    def test_predict_with_abstain_returns_only_real_fake_inconclusive(self):
        logits = np.array([-6.0, -1.5, 0.0, 1.5, 6.0])
        labels, probs, statuses = predict_with_abstain(logits, temperature=1.0, lo=0.1, hi=0.9)
        self.assertEqual(set(ALLOWED_STATUSES), {"Real", "Fake", "Inconclusive"})
        self.assertTrue(set(statuses.tolist()).issubset(set(ALLOWED_STATUSES)))
        self.assertEqual(labels.tolist(), [0, 0, 1, 1, 1])
        self.assertTrue(np.allclose(probs, sigmoid(logits)))
        self.assertEqual(statuses.tolist(), ["Real", "Inconclusive", "Inconclusive",
                                             "Inconclusive", "Fake"])
        self.assertEqual(labels.shape, probs.shape)
        self.assertEqual(statuses.shape, logits.shape)

        # Calibration temperature is applied before thresholding: T = 0.25
        # sharpens logits [-6, -1.5, 0, 1.5, 6] to [-24, -6, 0, 6, 24].
        labels_t, probs_t, statuses_t = predict_with_abstain(logits, temperature=0.25, lo=0.1, hi=0.9)
        self.assertTrue(np.allclose(probs_t, sigmoid(logits / 0.25)))
        self.assertEqual(statuses_t.tolist(), ["Real", "Real", "Inconclusive",
                                               "Fake", "Fake"])

        # Scalar input stays a scalar; 2-D input keeps its shape.
        label_s, prob_s, status_s = predict_with_abstain(np.float32(-8.0), temperature=1.0, lo=0.1, hi=0.9)
        self.assertEqual(label_s.shape, ())
        self.assertEqual(int(label_s), 0)
        self.assertEqual(status_s.item(), "Real")
        matrix = predict_with_abstain(logits.reshape(1, 5), temperature=1.0, lo=0.1, hi=0.9)
        self.assertEqual(matrix[2].shape, (1, 5))

        # Torch tensor input is accepted too.
        from_tensor = predict_with_abstain(torch.tensor(logits), temperature=1.0, lo=0.1, hi=0.9)
        self.assertEqual(from_tensor[2].tolist(), statuses.tolist())

        # Invalid thresholds are rejected (lo must be strictly below hi).
        for bad_lo, bad_hi in ((0.6, 0.6), (0.7, 0.3), (-0.1, 0.9), (0.1, 1.2)):
            with self.assertRaises(ValueError):
                predict_with_abstain(logits, temperature=1.0, lo=bad_lo, hi=bad_hi)

    def test_predict_with_abstain_default_args_use_saved_json(self):
        temp_path = SMOKE_MODELS / "temperature.json"
        thr_path = SMOKE_MODELS / "abstain_thresholds.json"
        if not (temp_path.is_file() and thr_path.is_file()):
            self.skipTest("smoke abstain artifacts not found (run calibration.py + abstain.py --smoke)")
        saved_t = json.loads(temp_path.read_text(encoding="utf-8"))["temperature"]
        saved_thr = json.loads(thr_path.read_text(encoding="utf-8"))
        logits = np.array([-4.0, -0.3, 0.0, 0.3, 4.0])
        default = predict_with_abstain(logits, smoke=True)            # reads the JSON files
        explicit = predict_with_abstain(logits, temperature=saved_t,
                                        lo=saved_thr["lo"], hi=saved_thr["hi"])
        explicit_dir = predict_with_abstain(logits, smoke=True, models_dir=SMOKE_MODELS)
        for other in (explicit, explicit_dir):
            self.assertTrue(np.array_equal(default[0], other[0]))
            self.assertTrue(np.allclose(default[1], other[1]))
            self.assertTrue(np.array_equal(default[2], other[2]))

    def test_saved_smoke_abstain_thresholds_are_valid(self):
        path = SMOKE_MODELS / "abstain_thresholds.json"
        if not path.is_file():
            self.skipTest("smoke abstain_thresholds.json not found (run abstain.py --smoke)")
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(payload["lo"], 0.0)
        self.assertLess(payload["lo"], payload["hi"])
        self.assertLessEqual(payload["hi"], 1.0)
        validation = payload["validation"]
        self.assertEqual(sum(validation["status_counts"].values()), payload["n_samples"])
        self.assertEqual(set(validation["status_counts"].keys()), set(ALLOWED_STATUSES))
        self.assertGreater(validation["accepted"], 0)
        self.assertGreaterEqual(validation["selective_accuracy"], 0.0)
        self.assertLessEqual(validation["selective_accuracy"], 1.0)
        if payload["target_met"]:
            self.assertGreaterEqual(validation["selective_accuracy"],
                                    payload["target_selective_accuracy"] - 1e-12)
        self.assertAlmostEqual(validation["coverage"], validation["accepted"] / payload["n_samples"], places=9)

    def test_coverage_curve_endpoints(self):
        probs = np.array([0.05, 0.2, 0.5, 0.8, 0.95])
        labels = np.array([0, 0, 0, 1, 1])
        coverages, accuracies = coverage_curve(probs, labels, n_points=5)
        # tau in {0.0, 0.125, 0.25, 0.375, 0.5}; accept when p <= tau or p >= 1 - tau.
        self.assertEqual(len(coverages), 5)
        self.assertAlmostEqual(coverages[0], 0.0)                 # tau = 0: nothing accepted
        self.assertTrue(np.isnan(accuracies[0]))
        self.assertAlmostEqual(coverages[1], 0.4)                 # 0.05 and 0.95 accepted
        self.assertAlmostEqual(accuracies[1], 1.0)
        self.assertAlmostEqual(coverages[2], 0.8)                 # + 0.2 and 0.8
        self.assertAlmostEqual(accuracies[2], 1.0)
        self.assertAlmostEqual(coverages[-1], 1.0)                # tau = 0.5: everything
        self.assertAlmostEqual(accuracies[-1], 0.8)               # p = 0.5 counts as Fake


class TestTrainingUtils(unittest.TestCase):
    """Metric helpers, CSV logger, checkpoints, Drive mirror, smoke loaders."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()

    def _cfg_with_temp_outputs(self, tmp: Path) -> dict:
        """Copy of config.yaml whose outputs/ folder points inside tmp."""
        cfg = copy.deepcopy(self.cfg)
        cfg["paths"]["outputs"] = str(tmp / "outputs")
        cfg["paths"]["models"] = str(tmp / "outputs" / "models")
        cfg["paths"]["metrics"] = str(tmp / "outputs" / "metrics")
        cfg["paths"]["figures"] = str(tmp / "outputs" / "figures")
        cfg["paths"]["drive_outputs"] = ""
        return cfg

    def test_binary_auroc_values(self):
        labels = [0, 0, 1, 1]
        probs = [0.1, 0.4, 0.35, 0.8]
        self.assertAlmostEqual(binary_auroc(labels, probs), 0.75, places=12)
        self.assertAlmostEqual(binary_auroc([0, 1], [0.9, 0.1]), 0.0, places=12)
        self.assertAlmostEqual(binary_auroc([0, 1], [0.1, 0.9]), 1.0, places=12)
        # Tied probabilities count as one half.
        self.assertAlmostEqual(binary_auroc([0, 1], [0.5, 0.5]), 0.5, places=12)
        # One class only -> undefined (NaN).
        self.assertTrue(np.isnan(binary_auroc([1, 1, 1], [0.2, 0.3, 0.4])))
        self.assertTrue(np.isnan(binary_auroc([0, 0], [0.2, 0.3])))
        # Cross-check against scikit-learn's implementation.
        rng = np.random.default_rng(3)
        for _ in range(5):
            y = rng.integers(0, 2, size=200)
            p = np.round(rng.random(200), 1)        # rounding creates ties
            try:
                from sklearn.metrics import roc_auc_score
            except ImportError:
                break
            self.assertAlmostEqual(binary_auroc(y, p), float(roc_auc_score(y, p)), places=12)

    def test_binary_dice_iou(self):
        probs = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])     # [1, 1, 2, 2]
        targets = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]])
        dice, iou = binary_dice_iou(probs, targets, threshold=0.5)
        # tp = 1, fp = 1, fn = 0 -> Dice = 2/3, IoU = 1/2.
        self.assertAlmostEqual(dice, 2 / 3, places=6)
        self.assertAlmostEqual(iou, 0.5, places=6)
        dice_perfect, iou_perfect = binary_dice_iou(targets, targets)
        self.assertAlmostEqual(dice_perfect, 1.0, places=6)
        self.assertAlmostEqual(iou_perfect, 1.0, places=6)
        # Threshold 0.5 is inclusive: 0.5 counts as predicted positive, so all
        # four pixels are predicted 1 -> tp=1, fp=3, fn=0 -> Dice = 2/5.
        dice_half, iou_half = binary_dice_iou(torch.full((1, 1, 2, 2), 0.5), targets)
        self.assertAlmostEqual(dice_half, 0.4, places=6)
        self.assertAlmostEqual(iou_half, 0.25, places=6)

    def test_required_log_columns(self):
        for col in ("epoch", "train_loss", "val_loss", "val_auroc", "val_accuracy"):
            self.assertIn(col, CLASSIFIER_LOG_COLUMNS)
        for col in ("epoch", "train_loss", "val_loss", "val_dice_fake", "val_iou_fake"):
            self.assertIn(col, UNET_LOG_COLUMNS)

    def test_epoch_csv_logger_appends_and_truncates_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "classifier_log.csv"
            logger = EpochCSVLogger(csv_path, CLASSIFIER_LOG_COLUMNS)
            for epoch in (1, 2, 3):
                logger.log({"epoch": epoch, "train_loss": 0.5 / epoch, "val_loss": 0.6,
                            "val_auroc": 0.7 + 0.05 * epoch, "val_accuracy": 0.8,
                            "lr": 1e-4, "epoch_time_s": 2.0})
            logger.close()
            df = pd.read_csv(csv_path)
            self.assertEqual(df["epoch"].tolist(), [1, 2, 3])
            self.assertAlmostEqual(float(df.loc[2, "train_loss"]), 0.5 / 3, places=6)

            # Resume from epoch 2: the epoch-3 row is dropped, new rows continue from 3.
            logger2 = EpochCSVLogger(csv_path, CLASSIFIER_LOG_COLUMNS, resume=True, resume_epoch=2)
            logger2.log({"epoch": 3, "train_loss": 0.111, "val_loss": 0.222,
                         "val_auroc": 0.999, "val_accuracy": 0.9, "lr": 5e-5, "epoch_time_s": 1.0})
            logger2.close()
            df2 = pd.read_csv(csv_path)
            self.assertEqual(df2["epoch"].tolist(), [1, 2, 3])
            self.assertAlmostEqual(float(df2.loc[2, "val_auroc"]), 0.999, places=6)
            self.assertEqual(list(df2.columns), CLASSIFIER_LOG_COLUMNS)

            # A fresh (non-resume) logger rewrites the CSV with only the header.
            EpochCSVLogger(csv_path, CLASSIFIER_LOG_COLUMNS, resume=False).close()
            df3 = pd.read_csv(csv_path)
            self.assertEqual(len(df3), 0)
            self.assertEqual(list(df3.columns), CLASSIFIER_LOG_COLUMNS)

    def test_checkpoint_roundtrip_and_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, NO_DRIVE):
            tmp_path = Path(tmp)
            cfg = self._cfg_with_temp_outputs(tmp_path)
            path = tmp_path / "outputs" / "models" / "dummy_last.pt"
            payload = {
                "epoch": 3,
                "model_state": {"w": torch.arange(4, dtype=torch.float32)},
                "optimizer_state": {"state": {}, "param_groups": [{"lr": 1e-4}]},
                "scheduler_state": {"last_epoch": 3},
                "scaler_state": None,
                "best_auroc": 0.9125,
                "smoke": False,
                "config_snapshot": json.dumps({"seed": 42}),
            }
            saved = save_checkpoint(cfg, path, payload)
            self.assertEqual(saved, path)
            self.assertTrue(path.is_file())
            self.assertFalse((path.parent / "dummy_last.pt.tmp").exists())

            loaded = load_checkpoint(cfg, path, torch.device("cpu"), smoke=False)
            self.assertEqual(loaded["epoch"], 3)
            self.assertAlmostEqual(loaded["best_auroc"], 0.9125)
            self.assertTrue(torch.equal(loaded["model_state"]["w"], payload["model_state"]["w"]))
            self.assertEqual(loaded["config_snapshot"], payload["config_snapshot"])
            self.assertIsNone(loaded["scaler_state"])

            # Missing checkpoint -> None (callers start from scratch).
            self.assertIsNone(load_checkpoint(cfg, path.parent / "nope.pt", torch.device("cpu")))

    def test_output_dirs_smoke_isolated_from_real_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = self._cfg_with_temp_outputs(tmp_path)
            cfg["paths"]["smoke_dir"] = str(tmp_path / "outputs" / "smoke")
            smoke_dirs = get_output_dirs(cfg, smoke=True)
            real_dirs = get_output_dirs(cfg, smoke=False)
            self.assertEqual(smoke_dirs["models"], tmp_path / "outputs" / "smoke" / "models")
            self.assertEqual(smoke_dirs["metrics"], tmp_path / "outputs" / "smoke" / "metrics")
            self.assertEqual(smoke_dirs["figures"], tmp_path / "outputs" / "smoke" / "figures")
            self.assertEqual(real_dirs["models"], tmp_path / "outputs" / "models")
            for kind in ("models", "metrics", "figures"):
                self.assertTrue(smoke_dirs[kind].is_dir())
                self.assertTrue(real_dirs[kind].is_dir())
            # Real outputs are NOT inside the smoke folder and vice versa.
            self.assertNotIn("smoke", real_dirs["metrics"].parts)

    def test_drive_mirror_and_restore_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            drive = tmp_path / "drive_outputs"
            cfg = self._cfg_with_temp_outputs(tmp_path)
            with mock.patch.dict(os.environ, {"MEDISCAN_DRIVE_OUTPUTS": str(drive)}):
                self.assertEqual(get_drive_outputs(cfg), drive)
                local = tmp_path / "outputs" / "metrics" / "demo.json"
                save_json(local, {"ok": True})
                mirrored = sync_to_drive(cfg, local, smoke=False)
                self.assertEqual(mirrored, drive / "metrics" / "demo.json")
                self.assertTrue((drive / "metrics" / "demo.json").is_file())

                # Simulate a fresh Colab VM: local file gone -> restored from Drive.
                local.unlink()
                self.assertFalse(local.is_file())
                self.assertTrue(restore_from_drive(cfg, local, smoke=False))
                self.assertEqual(json.loads(local.read_text(encoding="utf-8")), {"ok": True})

                # Smoke files and files outside outputs/ are never mirrored.
                smoke_file = tmp_path / "outputs" / "smoke" / "metrics" / "demo.json"
                save_json(smoke_file, {"smoke": True})
                self.assertIsNone(sync_to_drive(cfg, smoke_file, smoke=True))
                self.assertIsNone(sync_to_drive(cfg, smoke_file, smoke=False))
                outside = tmp_path / "outside.txt"
                outside.write_text("x", encoding="utf-8")
                self.assertIsNone(sync_to_drive(cfg, outside, smoke=False))
                self.assertFalse((drive / "smoke").exists())

            # Env override empty + drive_outputs empty -> no Drive folder at all.
            with mock.patch.dict(os.environ, NO_DRIVE):
                self.assertIsNone(get_drive_outputs(cfg))
                self.assertIsNone(sync_to_drive(cfg, local, smoke=False))

            # config.yaml paths.drive_outputs is used when the env variable is empty.
            cfg["paths"]["drive_outputs"] = str(drive)
            with mock.patch.dict(os.environ, NO_DRIVE):
                self.assertEqual(get_drive_outputs(cfg), drive)

    def test_stratified_subset_indices_balanced_and_deterministic(self):
        labels = np.array([0] * 70 + [1] * 30)
        first = _stratified_subset_indices(labels, 16, seed=42)
        second = _stratified_subset_indices(labels, 16, seed=42)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 16)
        self.assertEqual(len(set(first)), 16)
        self.assertEqual(first, sorted(first))
        chosen = labels[first]
        self.assertEqual(int((chosen == 0).sum()), 8)
        self.assertEqual(int((chosen == 1).sum()), 8)
        # If one class is short, the remainder is filled from the other class.
        labels_short = np.array([0] * 70 + [1] * 3)
        filled = _stratified_subset_indices(labels_short, 10, seed=0)
        self.assertEqual(len(filled), 10)
        self.assertEqual(int((labels_short[filled] == 1).sum()), 3)

    def test_build_train_val_loaders_uses_only_train_and_val(self):
        splits_dir = get_path(self.cfg, "paths.splits")
        if not (splits_dir / "train.csv").is_file():
            self.skipTest("split CSVs not found (run Phase 2 split.py first)")
        train_loader, val_loader = build_train_val_loaders(self.cfg, smoke=True)
        self.assertEqual(len(train_loader.dataset), 48)
        self.assertEqual(len(val_loader.dataset), 16)
        self.assertEqual(train_loader.batch_size, 8)
        self.assertEqual(val_loader.batch_size, 8)
        self.assertEqual(train_loader.num_workers, 0)
        self.assertEqual(val_loader.num_workers, 0)
        self.assertFalse(getattr(val_loader, "shuffle", False))

        # The full underlying datasets are exactly train.csv and val.csv ...
        train_full = train_loader.dataset.dataset.df
        val_full = val_loader.dataset.dataset.df
        self.assertEqual(len(train_full), len(pd.read_csv(splits_dir / "train.csv")))
        self.assertEqual(len(val_full), len(pd.read_csv(splits_dir / "val.csv")))
        self.assertEqual(set(train_full["split"].astype(str)), {"train"})
        self.assertEqual(set(val_full["split"].astype(str)), {"val"})
        # ... and the smoke subsets are balanced (24 + 24 train, 8 + 8 val).
        train_labels = train_full["label"].to_numpy()[train_loader.dataset.indices]
        val_labels = val_full["label"].to_numpy()[val_loader.dataset.indices]
        self.assertEqual(int((train_labels == 0).sum()), 24)
        self.assertEqual(int((train_labels == 1).sum()), 24)
        self.assertEqual(int((val_labels == 0).sum()), 8)
        self.assertEqual(int((val_labels == 1).sum()), 8)

        # One real validation batch: shapes, dtypes, binary masks, real = zero mask.
        images, labels, masks, metadata = next(iter(val_loader))
        self.assertEqual(tuple(images.shape), (8, 3, 224, 224))
        self.assertEqual(tuple(masks.shape), (8, 1, 224, 224))
        self.assertEqual(tuple(labels.shape), (8,))
        self.assertTrue(torch.isfinite(images).all())
        self.assertTrue(set(masks.unique().tolist()).issubset({0.0, 1.0}))
        for i in range(8):
            if int(labels[i]) == 0:
                self.assertEqual(int(masks[i].sum()), 0)
            else:
                self.assertGreater(int(masks[i].sum()), 0)
        self.assertTrue(set(metadata["sample_id"]).issubset(set(val_full["sample_id"])))

    def test_phase3_scripts_never_reference_test_split(self):
        files = [
            "src/models/training_utils.py", "src/models/classifier.py",
            "src/models/train_classifier.py", "src/models/calibration.py",
            "src/models/abstain.py", "src/models/unet.py", "src/models/train_unet.py",
            "src/evaluation/slice_report.py",
        ]
        for rel in files:
            text = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("test.csv", text, f"{rel} must not read the test split")
            self.assertNotIn("normal_holdout.csv", text, f"{rel} must not read the holdout")
            self.assertNotIn("build_dataloaders(", text,
                             f"{rel} must use build_train_val_loaders / build_val_loader only")
        notebook = PROJECT_ROOT / "notebooks" / "03_train_colab.ipynb"
        if notebook.is_file():
            self.assertNotIn("test.csv", notebook.read_text(encoding="utf-8"))
            self.assertNotIn("normal_holdout", notebook.read_text(encoding="utf-8"))


class TestSliceReport(unittest.TestCase):
    """Editors, compression groups and AUROC flagging on validation metadata."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()

    def test_editor_parsing_from_raw_paths(self):
        fake = ("medforge/deepfake/stable-diffusion-xl-1.0-inpainting-0.1/"
                "chest-xray-remove/Cardiomegaly/s54414205-Cardiomegaly-remove.jpeg")
        self.assertEqual(editor_from_raw_path(fake), "stable-diffusion-xl-1.0-inpainting-0.1")
        self.assertEqual(editor_from_raw_path(fake.replace("/", "\\")),
                         "stable-diffusion-xl-1.0-inpainting-0.1")
        gemini = "medforge/deepfake/gemini/chest-xray-edit/Atelectasis/s1-edit.jpeg"
        self.assertEqual(editor_from_raw_path(gemini), "gemini")
        real = "medforge/real/chest-xray/Effusion/s123.jpeg"
        self.assertEqual(editor_from_raw_path(real), "real")

    def test_compression_groups_from_shortcut_report(self):
        report_path = get_path(self.cfg, "paths.metrics") / "shortcut_report.json"
        if not report_path.is_file():
            self.skipTest("shortcut_report.json not found (run Phase 2 shortcut_check.py first)")
        real_tables, group_by_editor = compression_groups_from_report(self.cfg)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        raw = report["raw_data"]
        quant_counts = raw["categorical_traits"]["quantization"]["counts"]

        # Real tables are read from the report (369/558), not invented.
        self.assertEqual(real_tables, ["369/558"])
        self.assertEqual(sorted(key for key, c in quant_counts.items() if c.get("real", 0) > 0),
                         real_tables)
        # Exactly the 10 editors of the raw manifest are grouped.
        self.assertEqual(set(group_by_editor), set(raw["fakes_by_editor"]))
        self.assertEqual(len(group_by_editor), 10)
        heavy = {"flux.1-dev", "stable-diffusion-3.5-large", "stable-diffusion-3.5-medium",
                 "stable-diffusion-xl-1.0-inpainting-0.1", "step1x-edit"}
        same = {"gemini", "gpt", "qwen", "seeddream", "stable-diffusion-inpainting"}
        self.assertEqual({e for e, g in group_by_editor.items() if g == "heavy_compression"}, heavy)
        self.assertEqual({e for e, g in group_by_editor.items() if g == "same_quality"}, same)
        self.assertEqual(heavy | same, set(group_by_editor))
        # The heavy group is exactly the editors whose fake tables differ from the real tables.
        for editor, info in raw["fakes_by_editor"].items():
            tables = str(info["jpeg_quantization"])
            expected = "same_quality" if tables in real_tables else "heavy_compression"
            self.assertEqual(group_by_editor[editor], expected, editor)

    def test_slice_metric_flagging_rule(self):
        # 24 items (12 real, 12 fake) with perfect ranking -> AUROC = 1.0.
        labels_hi = [0] * 12 + [1] * 12
        probs_hi = [0.05 + 0.02 * i for i in range(12)] + [0.60 + 0.02 * i for i in range(12)]
        mask_all = np.ones(24, dtype=bool)
        # overall 0.80 -> delta +0.20 -> flagged.
        entry = _slice_metrics(labels_hi, probs_hi, mask_all, overall_auroc=0.80)
        self.assertAlmostEqual(entry["auroc"], 1.0, places=6)
        self.assertAlmostEqual(entry["delta_auroc_vs_overall"], 0.2, places=6)
        self.assertTrue(entry["flagged"])
        self.assertFalse(entry["small_slice"])
        self.assertEqual(entry["n_fake"], 12)
        self.assertEqual(entry["n_real"], 12)

        # Exactly 0.10 above overall is NOT flagged (rule is strictly greater than 0.10).
        entry_edge = _slice_metrics(labels_hi, probs_hi, mask_all, overall_auroc=0.90)
        self.assertAlmostEqual(entry_edge["delta_auroc_vs_overall"], 0.1, places=6)
        self.assertFalse(entry_edge["flagged"])
        # 0.11 below overall IS flagged.
        entry_below = _slice_metrics(labels_hi, probs_hi, mask_all, overall_auroc=1.11)
        self.assertAlmostEqual(entry_below["delta_auroc_vs_overall"], -0.11, places=6)
        self.assertTrue(entry_below["flagged"])
        self.assertIn("below", entry_below["flag_reason"])
        self.assertEqual(FLAG_THRESHOLD, 0.10)

        # A slice with only one class has no AUROC and is never flagged.
        single_class = _slice_metrics(labels_hi, probs_hi, np.array(labels_hi) == 0, overall_auroc=0.80)
        self.assertIsNone(single_class["auroc"])
        self.assertFalse(single_class["flagged"])
        self.assertTrue(single_class["small_slice"])

        # A tiny slice (< 10 images in the smaller class) is marked as noisy.
        labels_small = [0, 0, 0, 0, 0, 1]                # 5 real, 1 fake
        probs_small = [0.05, 0.07, 0.09, 0.11, 0.13, 0.02]
        small = _slice_metrics(labels_small, probs_small, np.ones(6, dtype=bool), overall_auroc=1.20)
        self.assertTrue(small["flagged"])
        self.assertTrue(small["small_slice"])
        self.assertAlmostEqual(small["auroc"], 0.0, places=6)    # the only fake has the lowest prob
        self.assertAlmostEqual(small["accuracy"], 5 / 6, places=6)   # all six predicted "real"
        self.assertAlmostEqual(small["delta_auroc_vs_overall"], -1.2, places=6)

    def test_build_slice_tables_on_real_validation_metadata(self):
        splits_dir = get_path(self.cfg, "paths.splits")
        val_path = splits_dir / "val.csv"
        report_path = get_path(self.cfg, "paths.metrics") / "shortcut_report.json"
        if not (val_path.is_file() and report_path.is_file()):
            self.skipTest("val.csv or shortcut_report.json not found (run Phase 2 first)")
        val_df = pd.read_csv(val_path, dtype={"sample_id": str, "pathology_class": str,
                                              "source_image_id": str, "raw_image_path": str})
        val_df["raw_image_path"] = val_df["raw_image_path"].fillna("")
        labels = val_df["label"].to_numpy().astype(int)
        # Synthetic calibrated probabilities with signal for the reals (AUROC ~ 0.97).
        rng = np.random.default_rng(0)
        probs = np.clip(0.5 + 0.35 * (labels - 0.5) + rng.normal(0.0, 0.12, size=len(labels)), 0.001, 0.999)
        tables, overall, extra = build_slice_tables(self.cfg, labels, probs,
                                                    val_df["sample_id"].tolist())

        self.assertEqual(overall["n"], len(val_df))
        self.assertEqual(overall["n_real"], int((labels == 0).sum()))
        self.assertEqual(overall["n_fake"], int((labels == 1).sum()))
        self.assertEqual(set(tables.keys()), {"by_editor", "by_compression_group", "by_pathology_class"})

        # --- editors: derived from raw_image_path, all reals shared by every slice ---
        real_df = val_df[val_df["label"] == 0]
        fake_df = val_df[val_df["label"] == 1]
        expected_editor_counts = fake_df["raw_image_path"].map(editor_from_raw_path).value_counts().to_dict()
        self.assertNotIn("real", expected_editor_counts)
        self.assertEqual(set(tables["by_editor"]), set(expected_editor_counts))
        for editor, entry in tables["by_editor"].items():
            self.assertEqual(entry["n_real"], len(real_df))
            self.assertEqual(entry["n_fake"], int(expected_editor_counts[editor]))
            self.assertEqual(entry["n"], entry["n_real"] + entry["n_fake"])
            self.assertEqual(entry["flagged"], bool(abs(entry["delta_auroc_vs_overall"]) > FLAG_THRESHOLD))
            self.assertEqual(entry["compression_group"], extra["group_by_editor"][editor])
        self.assertEqual(sum(e["n_fake"] for e in tables["by_editor"].values()), len(fake_df))

        # --- compression groups: heavy vs same-quality, from shortcut_report.json ---
        group_by_editor = extra["group_by_editor"]
        heavy_expected = int(sum(c for ed, c in expected_editor_counts.items()
                                 if group_by_editor[ed] == "heavy_compression"))
        same_expected = int(sum(c for ed, c in expected_editor_counts.items()
                                if group_by_editor[ed] == "same_quality"))
        self.assertGreater(heavy_expected, 0)
        self.assertGreater(same_expected, 0)
        self.assertEqual(tables["by_compression_group"]["heavy_compression"]["n_fake"], heavy_expected)
        self.assertEqual(tables["by_compression_group"]["same_quality"]["n_fake"], same_expected)
        for group, entry in tables["by_compression_group"].items():
            self.assertEqual(entry["n_real"], len(real_df))
            self.assertEqual(entry["n"], entry["n_real"] + entry["n_fake"])
            self.assertEqual(entry["editors"],
                             sorted(ed for ed, g in group_by_editor.items() if g == group))

        # --- pathology classes: all validation rows of that class ---
        expected_classes = sorted(val_df["pathology_class"].dropna().unique())
        self.assertEqual(set(tables["by_pathology_class"]), set(expected_classes))
        self.assertEqual(len(tables["by_pathology_class"]), 11)
        self.assertEqual(sum(e["n"] for e in tables["by_pathology_class"].values()), len(val_df))
        for cls, entry in tables["by_pathology_class"].items():
            subset = val_df[val_df["pathology_class"] == cls]
            self.assertEqual(entry["n"], len(subset))
            self.assertEqual(entry["n_fake"], int((subset["label"] == 1).sum()))
        # With strong synthetic signal no slice should be more than 0.10 below overall.
        low_flags = [name for name, e in tables["by_editor"].items()
                     if e["flagged"] and e["delta_auroc_vs_overall"] < 0]
        self.assertEqual(low_flags, [])

    def test_saved_smoke_slice_report_schema(self):
        path = SMOKE_METRICS / "val_slice_report.json"
        if not path.is_file():
            self.skipTest("smoke val_slice_report.json not found (run slice_report.py --smoke)")
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["split"], "validation")
        self.assertTrue(report["smoke"])
        self.assertEqual(report["flag_threshold"], 0.10)
        self.assertEqual(set(report["slices"].keys()),
                         {"by_editor", "by_compression_group", "by_pathology_class"})
        overall_auroc = report["overall"]["auroc"]
        flagged_entries = []
        for group, slices in report["slices"].items():
            for name, entry in slices.items():
                self.assertIn("n_real", entry)
                self.assertIn("n_fake", entry)
                self.assertEqual(entry["n"], entry["n_real"] + entry["n_fake"])
                if entry["auroc"] is None:
                    self.assertFalse(entry["flagged"])
                else:
                    self.assertAlmostEqual(entry["delta_auroc_vs_overall"], entry["auroc"] - overall_auroc, places=5)
                    self.assertEqual(entry["flagged"], bool(abs(entry["delta_auroc_vs_overall"]) > 0.10))
                    if entry["flagged"]:
                        flagged_entries.append((group, name))
        reported = sorted((item["group"], item["slice"]) for item in report["flagged_slices"])
        self.assertEqual(sorted(flagged_entries), reported)
        # Every slice entry reuses the same real validation images.
        n_real_all = report["overall"]["n_real"]
        for entry in report["slices"]["by_editor"].values():
            self.assertEqual(entry["n_real"], n_real_all)
        self.assertEqual(sum(e["n"] for e in report["slices"]["by_pathology_class"].values()),
                         report["overall"]["n"])


if __name__ == "__main__":
    unittest.main()
