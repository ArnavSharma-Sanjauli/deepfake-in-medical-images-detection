"""
test_phase2.py - unit tests for the Phase 2 data pipeline of MediScan-RAG.

Run with:   python -m unittest discover -s tests -v

The tests read the real Phase 2 outputs created by build_metadata.py,
preprocess.py, shortcut_check.py and split.py:
    data/processed/metadata.csv, data/processed/index.csv
    data/splits/train.csv, val.csv, test.csv, normal_holdout.csv
    outputs/metrics/class_weights.json, shortcut_report.json

They check the rules requested for Phase 2:
  * no source_image_id leakage between train / val / test
  * processed masks have the same shape as their images (224x224), masks are 0/1
  * labels contain only 0 (real) and 1 (fake)
  * the normal holdout is not in train / val / test
  * augmentation keeps image + mask aligned (identical rotation, no flips)
  * the Dataset and DataLoader helper return the expected tensors and metadata

Preliminary screening research only - not a medical diagnostic tool.
"""

import copy
import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image
import torch

from src.data.augmentation import augment_pair, eval_pair, to_normalized_tensor
from src.data.dataset import ChestXrayDataset, build_dataloaders
from src.data.split import compute_class_weights, make_splits, split_holdout
from src.utils.config import get_path, load_config, resolve_path

_SPLIT_DTYPES = {
    "sample_id": str, "pathology_class": str, "source_image_id": str,
    "processed_image": str, "processed_mask": str,
    "raw_image_path": str, "raw_mask_path": str,
}


def _read_split(path: Path) -> pd.DataFrame:
    """Read a split CSV with IDs and paths kept as text."""
    df = pd.read_csv(path, dtype=_SPLIT_DTYPES)
    for col in ("raw_mask_path", "raw_image_path", "processed_image", "processed_mask"):
        if col in df.columns:
            df[col] = df[col].fillna("")
    df["label"] = df["label"].astype(int)
    return df


class _FixedRng:
    """Tiny deterministic RNG stand-in for testing the augmentation order."""

    def __init__(self, uniform_value=7.0, random_value=1.0):
        self.uniform_value = float(uniform_value)
        self.random_value = float(random_value)

    def uniform(self, low, high):
        return self.uniform_value

    def random(self):
        return self.random_value


class TestMetadataAndPreprocessing(unittest.TestCase):
    """metadata.csv and index.csv / processed PNG files."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.processed_dir = resolve_path(cls.cfg, cls.cfg["paths"]["processed_data"])
        cls.metrics_dir = get_path(cls.cfg, "paths.metrics")
        cls.size = int(cls.cfg["project"]["image_size"])

    def test_metadata_columns_and_labels(self):
        meta_path = self.processed_dir / "metadata.csv"
        self.assertTrue(meta_path.is_file(), "Run python src/data/build_metadata.py first")
        meta = pd.read_csv(meta_path, dtype={"source_image_id": str, "mask_path": str,
                                             "image_path": str, "pathology_class": str})
        meta["mask_path"] = meta["mask_path"].fillna("")
        expected = ["image_path", "label", "pathology_class", "source_image_id", "mask_path",
                    "original_width", "original_height", "file_format",
                    "has_real_counterpart_on_disk"]
        self.assertEqual(list(meta.columns), expected)
        self.assertEqual(set(meta["label"].astype(int).unique()), {0, 1})
        reals = meta[meta["label"].astype(int) == 0]
        fakes = meta[meta["label"].astype(int) == 1]
        self.assertTrue((reals["mask_path"] == "").all(), "real images must not have a mask_path")
        self.assertTrue((fakes["mask_path"].str.len() > 0).all(), "every fake needs a mask_path")
        self.assertTrue(set(reals["file_format"].unique()) == {"JPEG"})
        self.assertTrue(set(fakes["file_format"].unique()) == {"JPEG"})

    def test_index_sample_ids_are_opaque_and_unique(self):
        index = _read_split(self.processed_dir / "index.csv")
        self.assertEqual(len(index), 8000)
        self.assertTrue(index["sample_id"].str.fullmatch(r"sample_\d{5}").all())
        self.assertTrue(index["sample_id"].is_unique)
        # Raw manifest was ordered real-first; shuffled IDs must NOT follow that order.
        labels = index.sort_values("sample_id")["label"].to_numpy()
        self.assertTrue(set(labels[:50].tolist()) == {0, 1}, "sample order should not encode the label")
        # Stored mask area summary: zero for every real, positive for every fake.
        self.assertTrue((index.loc[index["label"] == 0, "mask_area_pixels"] == 0).all())
        self.assertTrue((index.loc[index["label"] == 1, "mask_area_pixels"] > 0).all())

    def test_processed_mask_shape_equals_image_shape(self):
        index = _read_split(self.processed_dir / "index.csv")
        reals = index[index["label"] == 0].sample(n=100, random_state=0)
        fakes = index[index["label"] == 1].sample(n=100, random_state=0)
        sample = pd.concat([reals, fakes], ignore_index=True)

        for rec in sample.itertuples(index=False):
            image_path = resolve_path(self.cfg, rec.processed_image)
            mask_path = resolve_path(self.cfg, rec.processed_mask)
            self.assertTrue(image_path.is_file(), f"missing {image_path}")
            self.assertTrue(mask_path.is_file(), f"missing {mask_path}")
            with Image.open(image_path) as im:
                self.assertEqual((im.format, im.mode), ("PNG", "RGB"))
                image_size = im.size
            with Image.open(mask_path) as mk:
                self.assertEqual((mk.format, mk.mode), ("PNG", "L"))
                mask_size = mk.size
                mask = np.asarray(mk)
            # THE shape rule: mask height/width must equal the image height/width.
            self.assertEqual(mask_size, image_size, f"mask shape != image shape for {rec.sample_id}")
            self.assertEqual(image_size, (self.size, self.size))
            self.assertEqual(mask.shape, (self.size, self.size))
            self.assertTrue(set(np.unique(mask).tolist()).issubset({0, 1}),
                            f"mask values must be 0/1 for {rec.sample_id}")
            area = int(mask.sum())
            self.assertEqual(area, int(rec.mask_area_pixels))
            if int(rec.label) == 1:
                self.assertGreater(area, 0, f"fake mask is empty for {rec.sample_id}")
            else:
                self.assertEqual(area, 0, f"real image should have an all-zero mask ({rec.sample_id})")

    def test_shortcut_report_exists_and_uniform_processed(self):
        report_path = self.metrics_dir / "shortcut_report.json"
        self.assertTrue(report_path.is_file(), "Run python src/data/shortcut_check.py first")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        after = report["after_preprocessing"]
        self.assertEqual(after["format_counts"], {"PNG": 8000})
        self.assertEqual(after["mode_counts"], {"RGB": 8000})
        self.assertEqual(after["size_counts"], {"224x224": 8000})
        # The raw file-size / JPEG compression shortcuts were flagged.
        raw_num = report["raw_data"]["numeric_traits"]
        self.assertTrue(raw_num["bytes"]["shortcut_risk"])
        self.assertFalse(report["raw_data"]["categorical_traits"]["quantization"]["identical"])


class TestSplits(unittest.TestCase):
    """Split files on disk: leakage, labels, holdout, balance."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.splits_dir = get_path(cls.cfg, "paths.splits")
        cls.train = _read_split(cls.splits_dir / "train.csv")
        cls.val = _read_split(cls.splits_dir / "val.csv")
        cls.test = _read_split(cls.splits_dir / "test.csv")
        cls.holdout = _read_split(cls.splits_dir / "normal_holdout.csv")
        cls.splits = {"train": cls.train, "val": cls.val, "test": cls.test}
        cls.all_splits = pd.concat(cls.splits.values(), ignore_index=True)

    def test_split_files_have_required_columns(self):
        required = {"sample_id", "label", "pathology_class", "source_image_id",
                    "processed_image", "processed_mask", "fold", "split"}
        for name, df in self.splits.items():
            self.assertTrue(required.issubset(df.columns), f"{name}.csv misses {required - set(df.columns)}")
            self.assertTrue((df["split"] == name).all(), f"{name}.csv has rows with another split label")

    def test_no_group_leakage_across_splits(self):
        groups = {name: set(df["source_image_id"]) for name, df in self.splits.items()}
        ids = {name: set(df["sample_id"]) for name, df in self.splits.items()}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            shared_groups = groups[a] & groups[b]
            self.assertFalse(shared_groups, f"{len(shared_groups)} source_image_id shared by {a} and {b}")
            shared_ids = ids[a] & ids[b]
            self.assertFalse(shared_ids, f"{len(shared_ids)} sample_id shared by {a} and {b}")
        # Pairwise disjointness above implies the split group sets together contain
        # exactly as many unique groups as their union (no group repeated anywhere).
        unique_groups = groups["train"] | groups["val"] | groups["test"]
        self.assertEqual(len(unique_groups), sum(len(groups[n]) for n in groups))
        # Every row of the splittable data is present exactly once.
        self.assertTrue(self.all_splits["sample_id"].is_unique)
        self.assertEqual(len(self.all_splits), 7667)

    def test_labels_are_only_zero_or_one(self):
        for name, df in list(self.splits.items()) + [("normal_holdout", self.holdout)]:
            labels = set(df["label"].astype(int).unique())
            self.assertTrue(labels.issubset({0, 1}), f"{name} has labels {sorted(labels)}")
        self.assertEqual(set(self.holdout["label"].astype(int).unique()), {0})
        for name, df in self.splits.items():
            self.assertEqual(set(df["label"].astype(int).unique()), {0, 1},
                             f"{name} should contain both real and fake images")

    def test_normal_holdout_not_in_splits(self):
        holdout_ids = set(self.holdout["sample_id"])
        split_ids = set(self.all_splits["sample_id"])
        self.assertFalse(holdout_ids & split_ids, "normal_holdout sample found in train/val/test")
        self.assertEqual(len(self.holdout), 333)
        self.assertTrue((self.holdout["pathology_class"] == "normal").all())
        self.assertTrue((self.holdout["label"].astype(int) == 0).all())
        # No real normal image may appear in any split.
        normal_real_in_splits = self.all_splits[(self.all_splits["label"] == 0) &
                                                (self.all_splits["pathology_class"] == "normal")]
        self.assertEqual(len(normal_real_in_splits), 0)
        # 7,667 split rows + 333 holdout rows = all 8,000 metadata rows.
        self.assertEqual(len(self.all_splits) + len(self.holdout), 8000)

    def test_split_balance(self):
        total = len(self.all_splits)
        overall_fake_rate = float((self.all_splits["label"] == 1).mean())
        self.assertAlmostEqual(overall_fake_rate, 4000 / 7667, places=6)
        for name, df in self.splits.items():
            expected_size = {"train": 0.70, "val": 0.15, "test": 0.15}[name]
            self.assertAlmostEqual(len(df) / total, expected_size, delta=0.01,
                                   msg=f"{name} size is not close to {expected_size:.0%}")
            fake_rate = float((df["label"] == 1).mean())
            self.assertAlmostEqual(fake_rate, overall_fake_rate, delta=0.02,
                                   msg=f"{name} fake rate {fake_rate:.3f} is far from overall {overall_fake_rate:.3f}")
            self.assertEqual(df["pathology_class"].nunique(), 11,
                             f"{name} should contain all 11 pathology classes")
        # Largest per-class deviation from the 70/15/15 size ratios stays small (< 1.5 pp).
        class_split = pd.crosstab(self.all_splits["pathology_class"], self.all_splits["split"])
        class_split = class_split.reindex(columns=["train", "val", "test"], fill_value=0)
        shares = class_split.div(class_split.sum(axis=1), axis=0)
        targets = pd.Series({"train": len(self.train) / total, "val": len(self.val) / total,
                             "test": len(self.test) / total})
        max_dev = float((shares - targets).abs().max().max())
        self.assertLess(max_dev, 0.015, f"class balance deviates by {max_dev * 100:.2f} pp")

    def test_class_weights_file(self):
        weights_path = resolve_path(self.cfg, self.cfg["splitting"]["class_weights_path"])
        self.assertTrue(weights_path.is_file())
        payload = json.loads(weights_path.read_text(encoding="utf-8"))
        weights, counts = payload["class_weights"], payload["counts"]
        self.assertEqual(set(weights), {"0", "1"})
        self.assertEqual(counts["0_real"] + counts["1_fake"], len(self.train))
        self.assertEqual(counts["0_real"], int((self.train["label"] == 0).sum()))
        self.assertEqual(counts["1_fake"], int((self.train["label"] == 1).sum()))
        n = counts["0_real"] + counts["1_fake"]
        for cls in ("0", "1"):
            # Weights are stored rounded to 6 decimals, so allow a tiny rounding margin.
            self.assertAlmostEqual(weights[cls] * counts[f"{cls}_{'real' if cls == '0' else 'fake'}"],
                                   n / 2.0, delta=0.01)
        # Recompute from the train labels and compare.
        expected, expected_counts = compute_class_weights(self.train["label"])
        self.assertAlmostEqual(weights["0"], expected[0], places=5)
        self.assertAlmostEqual(weights["1"], expected[1], places=5)
        # Synthetic imbalance example: 80 real vs 20 fake -> 0.625 and 2.5.
        w, c = compute_class_weights([0] * 80 + [1] * 20)
        self.assertAlmostEqual(w[0], 0.625)
        self.assertAlmostEqual(w[1], 2.5)
        self.assertEqual(c, {0: 80, 1: 20})

    def test_make_splits_synthetic_groups_stay_together(self):
        # 120 synthetic groups, each with one real and 1-2 fakes sharing source_image_id.
        rows = []
        for g in range(120):
            rows.append({"sample_id": f"s{g}_real", "label": 0,
                         "pathology_class": "A", "source_image_id": f"g{g}"})
            for j in range(2 if g % 3 == 0 else 1):
                rows.append({"sample_id": f"s{g}_fake{j}", "label": 1,
                             "pathology_class": "B" if j == 0 else "C",
                             "source_image_id": f"g{g}"})
        df = pd.DataFrame(rows)
        cfg = copy.deepcopy(self.cfg)
        cfg["splitting"].update({"n_folds": 10, "val_folds": 2, "test_folds": 1})
        cfg["data"]["split"] = {"train": 0.7, "val": 0.2, "test": 0.1}
        out = make_splits(df, cfg)

        self.assertEqual(len(out), len(df))
        self.assertEqual(set(out["split"].unique()), {"train", "val", "test"})
        self.assertEqual(set(out["fold"].unique()), set(range(10)))
        # A group (real + all its fakes) must live in exactly one split.
        self.assertTrue((out.groupby("source_image_id")["split"].nunique() == 1).all())
        self.assertTrue(out["sample_id"].is_unique)
        # The holdout helper keeps only label-0 "A" rows out of the splits.
        holdout, rest = split_holdout(df, "A")
        self.assertTrue((holdout["label"] == 0).all())
        self.assertEqual(len(rest), len(df) - len(holdout))
        self.assertTrue((rest.loc[rest["label"] == 1, "pathology_class"] != "normal").all())


class TestAugmentation(unittest.TestCase):
    """Augmentation rules: train-only, shared geometric transform, binary masks."""

    def _synthetic_pair(self):
        """224x224 black image with a bright square in the top-left; mask covers the square."""
        image_array = np.zeros((224, 224, 3), dtype=np.uint8)
        image_array[40:90, 30:80] = 255
        mask_array = np.zeros((224, 224), dtype=np.uint8)
        mask_array[40:90, 30:80] = 1
        return (Image.fromarray(image_array, mode="RGB"),
                Image.fromarray(mask_array, mode="L"))

    def test_eval_pair_is_deterministic_and_binary(self):
        cfg = load_config()
        image, mask = self._synthetic_pair()
        out_image, out_mask = eval_pair(image, mask, cfg)
        self.assertEqual(out_image.size, (224, 224))
        self.assertEqual(out_mask.size, out_image.size)
        mask_values = set(np.unique(np.asarray(out_mask)).tolist())
        self.assertTrue(mask_values.issubset({0, 1}))
        self.assertEqual(int(np.asarray(out_mask).sum()), 50 * 50)

    def test_normalisation_matches_imagenet_formula(self):
        cfg = load_config()
        white = Image.new("RGB", (224, 224), (255, 255, 255))
        tensor = to_normalized_tensor(white, cfg)
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)
        expected = (1.0 - torch.tensor(cfg["imagenet"]["mean"], dtype=torch.float32)) / \
            torch.tensor(cfg["imagenet"]["std"], dtype=torch.float32)
        self.assertTrue(torch.allclose(tensor[:, 0, 0], expected, atol=1e-5))

    def test_rotation_same_for_image_and_mask_no_flip(self):
        cfg = copy.deepcopy(load_config())
        cfg["augmentation"].update({
            "rotation_degrees": 10.0, "brightness": 0.0, "contrast": 0.0,
            "noise_prob": 0.0, "jpeg_prob": 0.0,
        })
        image, mask = self._synthetic_pair()
        # _FixedRng makes the sampled rotation angle exactly +7.0 degrees.
        out_image, out_mask = augment_pair(image, mask, cfg, rng=_FixedRng(uniform_value=7.0))
        self.assertEqual(out_image.size, (224, 224))
        self.assertEqual(out_mask.size, out_image.size)
        mask_array = np.asarray(out_mask)
        self.assertTrue(set(np.unique(mask_array).tolist()).issubset({0, 1}))

        # Centroid of the rotated mask (nearest) vs centroid of the bright image square (bilinear).
        ys, xs = np.nonzero(mask_array > 0)
        mask_centroid = np.array([xs.mean(), ys.mean()])
        gray = np.asarray(out_image.convert("L"), dtype=np.float32)
        grid_y, grid_x = np.mgrid[0:224, 0:224]
        total_weight = gray.sum()
        image_centroid = np.array([(gray * grid_x).sum() / total_weight,
                                   (gray * grid_y).sum() / total_weight])
        # Identical rotation -> the two centroids must coincide (within interpolation rounding).
        self.assertTrue(np.allclose(mask_centroid, image_centroid, atol=0.5),
                        f"mask centroid {mask_centroid} != image centroid {image_centroid}")
        # NO horizontal flip: the square started top-left, so it must stay in the left half.
        self.assertLess(image_centroid[0], 112.0)
        self.assertLess(image_centroid[1], 112.0)
        # The mask area is roughly preserved by the rotation (nearest-neighbour rounding only).
        self.assertAlmostEqual(int(mask_array.sum()), 50 * 50, delta=150)

    def test_photometric_augmentation_never_changes_mask(self):
        cfg = copy.deepcopy(load_config())
        cfg["augmentation"].update({
            "rotation_degrees": 0.0, "brightness": 0.15, "contrast": 0.15,
            "noise_prob": 1.0, "noise_max_sigma": 0.02, "jpeg_prob": 1.0,
        })
        image, mask = self._synthetic_pair()
        for seed in range(5):
            out_image, out_mask = augment_pair(image, mask, cfg, rng=np.random.default_rng(seed))
            self.assertEqual(out_image.size, out_mask.size)
            # Mask is untouched by photometric transforms (no rotation configured).
            self.assertTrue(np.array_equal(np.asarray(out_mask), np.asarray(mask)),
                            "brightness/contrast/noise/JPEG must not change the mask")
            # Image should have changed with noise + JPEG applied.
            self.assertFalse(np.array_equal(np.asarray(out_image), np.asarray(image)))


class TestDatasetAndLoaders(unittest.TestCase):
    """Dataset __getitem__ and build_dataloaders()."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.splits_dir = get_path(cls.cfg, "paths.splits")
        cls.size = int(cls.cfg["project"]["image_size"])

    def test_dataset_returns_tensors_and_metadata(self):
        dataset = ChestXrayDataset(self.splits_dir / "test.csv", self.cfg, train=False)
        labels = dataset.df["label"].to_numpy()
        fake_pos = int(np.flatnonzero(labels == 1)[0])
        real_pos = int(np.flatnonzero(labels == 0)[0])

        for pos, is_fake in ((fake_pos, True), (real_pos, False)):
            image, label, mask, metadata = dataset[pos]
            self.assertEqual(tuple(image.shape), (3, self.size, self.size))
            self.assertEqual(image.dtype, torch.float32)
            self.assertTrue(torch.isfinite(image).all())
            self.assertEqual(tuple(mask.shape), (1, self.size, self.size))
            self.assertEqual(mask.dtype, torch.float32)
            self.assertTrue(set(mask.unique().tolist()).issubset({0.0, 1.0}))
            self.assertEqual(label.dtype, torch.int64)
            self.assertEqual(label.ndim, 0)
            self.assertEqual(int(label), 1 if is_fake else 0)
            self.assertEqual(image.shape[1:], mask.shape[1:])  # same spatial (H, W) shape
            if is_fake:
                self.assertGreater(int(mask.sum()), 0)
                self.assertEqual(int(mask.sum()), int(dataset.df.iloc[pos]["mask_area_pixels"]))
            else:
                self.assertEqual(int(mask.sum()), 0)
            expected_meta = {"sample_id", "pathology_class", "source_image_id",
                             "has_real_counterpart_on_disk", "processed_image", "processed_mask"}
            self.assertEqual(set(metadata.keys()), expected_meta)
            self.assertEqual(metadata["sample_id"], dataset.df.iloc[pos]["sample_id"])
            self.assertNotIn("label", metadata)  # labels are returned as the second item, not in metadata

    def test_train_dataset_augments_and_stays_aligned(self):
        dataset = ChestXrayDataset(self.splits_dir / "train.csv", self.cfg, train=True, seed=42)
        fake_positions = np.flatnonzero(dataset.df["label"].to_numpy() == 1)[:5]
        for pos in fake_positions:
            image, label, mask, metadata = dataset[int(pos)]
            self.assertEqual(tuple(image.shape), (3, self.size, self.size))
            self.assertEqual(tuple(mask.shape), (1, self.size, self.size))
            self.assertEqual(int(label), 1)
            self.assertTrue(set(mask.unique().tolist()).issubset({0.0, 1.0}))
            self.assertGreater(int(mask.sum()), 0, "augmented fake mask should stay non-empty")
            self.assertEqual(metadata["sample_id"], dataset.df.iloc[int(pos)]["sample_id"])
        # Label / class columns reading is consistent with the split file.
        self.assertEqual(set(dataset.df["label"].unique()), {0, 1})

    def test_build_dataloaders_batches(self):
        loaders = build_dataloaders(self.cfg, split_names=("train", "val", "test"),
                                    batch_size=4, num_workers=0)
        self.assertEqual(set(loaders.keys()), {"train", "val", "test"})
        for name, loader in loaders.items():
            images, labels, masks, metadata = next(iter(loader))
            self.assertEqual(tuple(images.shape), (4, 3, self.size, self.size))
            self.assertEqual(images.dtype, torch.float32)
            self.assertEqual(tuple(labels.shape), (4,))
            self.assertEqual(labels.dtype, torch.int64)
            self.assertTrue(set(labels.tolist()).issubset({0, 1}))
            self.assertEqual(tuple(masks.shape), (4, 1, self.size, self.size))
            self.assertEqual(masks.dtype, torch.float32)
            self.assertTrue(set(masks.unique().tolist()).issubset({0.0, 1.0}))
            self.assertIsInstance(metadata, dict)
            self.assertEqual(len(metadata["sample_id"]), 4)
            self.assertEqual(metadata["sample_id"], list(metadata["sample_id"]))
            # Real samples have empty masks, fake samples have non-empty masks.
            for i in range(4):
                area = int(masks[i].sum())
                if int(labels[i]) == 0:
                    self.assertEqual(area, 0)
                else:
                    self.assertGreater(area, 0)

    def test_build_dataloaders_reads_config_batch_size(self):
        # No batch_size override -> uses training.batch_size from config.yaml (32).
        loaders = build_dataloaders(self.cfg, split_names=("val",), num_workers=0)
        self.assertEqual(loaders["val"].batch_size, int(self.cfg["training"]["batch_size"]))
        images, labels, masks, metadata = next(iter(loaders["val"]))
        self.assertEqual(images.shape[0], int(self.cfg["training"]["batch_size"]))
        self.assertEqual(loaders["val"].num_workers, 0)


if __name__ == "__main__":
    unittest.main()
