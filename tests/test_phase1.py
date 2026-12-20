"""
test_phase1.py - quick checks that the Phase 1 building blocks work.

Run with:   python -m unittest discover -s tests -v

The tests use temporary folders only, so they never touch your real data or
outputs. They cover: config loading, seeding, the MedSynthDetect folder reader,
and the audit script (counts, masks, duplicates, corrupted files, empty folder).
"""

import csv
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image

from src.data.audit import run_audit
from src.data.medsynthdetect import (
    build_manifest,
    classify_relative_path,
    normalise_folder_name,
)
from src.utils.config import get_data_root, get_path, load_config, resolve_path
from src.utils.seed import set_seed


def save_test_image(path: Path, size=(8, 8), color=(128, 128, 128)):
    """Create a tiny valid PNG image (no mask, normal RGB)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def save_test_mask(path: Path, size=(8, 8)):
    """Create a tiny binary mask PNG with pixel values only 0 and 255."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    arr[2:5, 2:5] = 255
    Image.fromarray(arr, mode="L").save(path)


class TestConfigAndSeed(unittest.TestCase):
    """Config loader and seed helper."""

    def test_config_has_core_values(self):
        cfg = load_config()
        self.assertEqual(cfg["project"]["seed"], 42)
        self.assertEqual(cfg["project"]["image_size"], 224)
        self.assertEqual(cfg["data"]["subset_size"], 8000)
        split = cfg["data"]["split"]
        self.assertAlmostEqual(split["train"] + split["val"] + split["test"], 1.0, places=6)
        self.assertEqual(cfg["data"]["medforge"]["repo_id"], "RichardChenZH/MedForge-90K")

    def test_paths_resolve_inside_project(self):
        cfg = load_config()
        metrics = get_path(cfg, "paths.metrics")
        self.assertTrue(metrics.is_absolute())
        self.assertEqual(metrics, PROJECT_ROOT / "outputs" / "metrics")
        report = resolve_path(cfg, cfg["data"]["audit"]["report_path"])
        self.assertEqual(report, PROJECT_ROOT / "outputs" / "metrics" / "data_report.json")

    def test_data_root_env_override(self):
        cfg = load_config()
        old = os.environ.get("MEDISCAN_DATA_ROOT")
        try:
            os.environ["MEDISCAN_DATA_ROOT"] = str(PROJECT_ROOT / "some_test_folder")
            self.assertEqual(get_data_root(cfg), PROJECT_ROOT / "some_test_folder")
        finally:
            if old is None:
                os.environ.pop("MEDISCAN_DATA_ROOT", None)
            else:
                os.environ["MEDISCAN_DATA_ROOT"] = old

    def test_seed_is_reproducible(self):
        set_seed(123)
        first = (random.random(), float(np.random.rand()))
        set_seed(123)
        second = (random.random(), float(np.random.rand()))
        self.assertEqual(first, second)


class TestMedSynthDetectLoader(unittest.TestCase):
    """Folder matching and manifest building for MedSynthDetect."""

    def test_folder_name_normalisation(self):
        self.assertEqual(normalise_folder_name("AI_X-ray"), "aixray")
        self.assertEqual(normalise_folder_name("CT Scan"), "ctscan")
        self.assertEqual(normalise_folder_name("AI_CT Scan"), "aictscan")

    def test_classify_relative_path(self):
        info = classify_relative_path(["MedSynthDetect", "AI_MRI", "7.png"])
        self.assertIsNotNone(info)
        self.assertEqual(info["label"], 1)
        self.assertEqual(info["modality"], "mri")
        self.assertEqual(info["folder"], "AI_MRI")
        self.assertIsNone(classify_relative_path(["unknown_folder", "7.png"]))

    def test_build_manifest_on_six_folders(self):
        folders = {
            "X-ray": 2, "AI_X-ray": 2, "CT Scan": 2,
            "AI_CT Scan": 2, "MRI": 2, "AI_MRI": 2,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "medsynthdetect"
            # Put the folders inside one extra top-level folder (like a zip extract).
            for folder, count in folders.items():
                for i in range(1, count + 1):
                    save_test_image(root / "MedSynthDetect_export" / folder / f"{i}.png",
                                    color=(i * 30, 0, 0))

            df = build_manifest(root)
            self.assertEqual(len(df), 12)
            self.assertEqual(int((df["label"] == 0).sum()), 6)
            self.assertEqual(int((df["label"] == 1).sum()), 6)
            self.assertEqual(df["modality"].value_counts().to_dict(), {"xray": 4, "ct": 4, "mri": 4})
            self.assertEqual(set(df["folder"]), set(folders.keys()))
            # Paths are relative to root (no leading drive letter or "/").
            self.assertTrue(all(not p.startswith("/") and ":" not in p for p in df["image_path"]))


class TestAudit(unittest.TestCase):
    """End-to-end audit on a tiny synthetic MedForge-like folder."""

    def _make_medforge_like(self, raw_dir: Path):
        ds = raw_dir / "medforge"
        real_rel = "real/chest-xray/Pneumonia/s1.png"
        fake_rel = "deepfake/gemini/chest-xray-edit/Pneumonia/s2-edit.png"
        mask_rel = "deepfake/gemini/gt/bbox_mask/chest-xray-edit/Pneumonia/s2-edit_bbox_mask.png"

        save_test_image(ds / real_rel, color=(10, 20, 30))
        save_test_image(ds / fake_rel, color=(40, 50, 60))
        save_test_mask(ds / mask_rel)
        # An exact duplicate of the real image (different file name).
        save_test_image(ds / "real/chest-xray/Pneumonia/s1_copy.png", color=(10, 20, 30))
        # A corrupted file (not a real image).
        bad = ds / "real/chest-xray/Pneumonia/bad.png"
        bad.write_bytes(b"this is not an image")

        columns = ["dataset", "image_path", "label", "class_name", "source_image_id",
                   "source_real_path", "editor", "forgery_type", "disease",
                   "mask_path", "explanation_path"]
        rows = [
            {"dataset": "medforge", "image_path": real_rel, "label": 0, "class_name": "real",
             "source_image_id": "s1", "source_real_path": real_rel, "editor": "real",
             "forgery_type": "none", "disease": "Pneumonia", "mask_path": "", "explanation_path": ""},
            {"dataset": "medforge", "image_path": fake_rel, "label": 1, "class_name": "fake",
             "source_image_id": "s2", "source_real_path": "real/chest-xray/Pneumonia/s2.png",
             "editor": "gemini", "forgery_type": "edit", "disease": "Pneumonia",
             "mask_path": mask_rel, "explanation_path": ""},
        ]
        with open(ds / "manifest.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    def test_audit_medforge_like_folder(self):
        cfg = load_config()
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            self._make_medforge_like(raw_dir)

            report = run_audit(cfg, raw_dir=raw_dir)
            ds = report["datasets"]["medforge"]

            # 3 valid images (2 real incl. duplicate + 1 fake) and 1 corrupted file.
            self.assertEqual(ds["valid_images"], 3)
            self.assertEqual(ds["corrupted_files_count"], 1)
            self.assertEqual(ds["class_counts"], {"real": 2, "fake": 1, "unknown": 0})
            self.assertEqual(ds["image_sizes"], {"8x8": 3})
            self.assertEqual(ds["formats"], {"PNG": 3})

            # Masks: one found, expected, matched, binary 0/255, same size as image.
            masks = ds["masks"]
            self.assertTrue(masks["available"])
            self.assertEqual(masks["count"], 1)
            self.assertEqual(masks["matched_to_fake_images"], 1)
            self.assertTrue(masks["binary_0_255_sampled"])
            self.assertEqual(masks["dimension_mismatches_count"], 0)

            # Metadata: manifest has source IDs, but no patient ID column.
            self.assertTrue(ds["metadata"]["source_image_ids"])
            self.assertFalse(ds["metadata"]["patient_ids"])
            self.assertEqual(ds["metadata"]["unique_source_image_ids"], 2)

            # Duplicates: the two copies of s1.png form one duplicate group.
            self.assertEqual(report["summary"]["duplicate_groups"], 1)
            self.assertEqual(report["summary"]["duplicate_extra_files"], 1)
            self.assertEqual(report["summary"]["cross_class_duplicate_groups"], 0)

    def test_audit_empty_folder(self):
        cfg = load_config()
        with tempfile.TemporaryDirectory() as tmp:
            report = run_audit(cfg, raw_dir=Path(tmp))
            self.assertEqual(report["summary"]["total_image_files"], 0)
            self.assertEqual(report["datasets"], {})
            self.assertTrue(any("No dataset folder" in note for note in report["notes"]))


if __name__ == "__main__":
    unittest.main()
