# MediScan-RAG: Deepfake Detection in Medical Images Using Deep Learning

**AI-assisted preliminary authenticity screening for chest X-ray images.**
Classification (real vs manipulated/AI-generated) + suspicious-region localisation
(U-Net + Grad-CAM) + calibrated confidence with an "Inconclusive" abstain option +
RAG explanations grounded in research papers (Sentence Transformers + FAISS + LLM).

> **Disclaimer:** MediScan-RAG is a college minor project for **preliminary
> authenticity screening only**. It is **not** a medical diagnostic device and
> must never be used to make clinical decisions.

**Status:** Phase 3 of 6 complete — EfficientNet-B0 real/fake classifier, temperature
calibration, "Inconclusive" abstain thresholds, per-editor / compression / pathology
validation slice report, and a U-Net localiser (ResNet18 encoder + skip connections).
Training runs on Google Colab (free T4) via `notebooks/03_train_colab.ipynb`; locally only
a 64-image CPU smoke test has been run (no real training yet). There is no RAG module and
no web UI yet, and the held-out test split has **not** been used (Phase 4).

---

## Abstract

Deep generative image editors can now modify chest radiographs with high visual
fidelity, which threatens trust in medical imaging. **MediScan-RAG** is a simple,
reproducible framework for preliminary chest X-ray authenticity screening. A deep
image classifier first labels an input as *real* or *manipulated/AI-generated* and
provides a calibrated confidence score, abstaining with an *Inconclusive* verdict
when it is not confident enough. A U-Net segmentation head with Grad-CAM then
highlights the suspicious region so the decision can be visually inspected. To
make the verdict explainable, a Retrieval-Augmented Generation (RAG) module
retrieves the most relevant passages from a small knowledge base of research
papers using Sentence Transformers and FAISS, and an LLM writes a short,
evidence-grounded explanation. The system is trained and evaluated on a balanced
chest X-ray subset of MedForge-90K (real radiographs and lesion-implant /
lesion-removal forgeries with pixel-level masks) and tested for generalisation on
MedSynthDetect, an independent set of real and ChatGPT-generated X-ray, CT and MRI
images. The project is intended strictly as an educational, research-style
authenticity screening prototype, not as a clinical diagnostic tool.

---

## Project structure

```
mediscan-rag/
├── README.md                     # this file
├── requirements.txt              # Python packages grouped by phase
├── config.yaml                   # all settings (seed 42, image size 224, subset 8000, 70/15/15 ...)
├── .gitignore                    # keeps data, weights and caches out of Git
├── data/
│   ├── raw/                       # downloaded datasets (git-ignored, .gitkeep kept)
│   ├── processed/                 # metadata.csv, index.csv, 224x224 PNG images/masks (git-ignored)
│   └── splits/                    # train/val/test/normal_holdout CSVs (git-ignored)
├── notebooks/
│   ├── 01_data_exploration.ipynb  # Phase 1: sample grids, mask overlays, audit tables
│   ├── 02_preprocessing_check.ipynb # Phase 2: splits, shortcut check, processed + augmented grids
│   └── 03_train_colab.ipynb       # Phase 3: Colab (T4) training: classifier, calibration, abstain, slice report, U-Net
├── src/
│   ├── utils/
│   │   ├── config.py              # load config.yaml, resolve local/Colab paths
│   │   └── seed.py                # set_seed() for random, numpy, torch
│   ├── data/
│   │   ├── download_medforge.py   # download chest X-ray subset of MedForge-90K + manifest.csv
│   │   ├── download_cxr_deepfake.py # optional CXR-Deepfake-Images (AI-generated only)
│   │   ├── medsynthdetect.py      # read the six MedSynthDetect folders -> manifest.csv
│   │   ├── audit.py               # data audit -> outputs/metrics/data_report.json
│   │   ├── build_metadata.py      # Phase 2: master metadata.csv (image, label, class, group, mask ...)
│   │   ├── shortcut_check.py      # Phase 2: raw vs fake shortcuts -> reports + figures
│   │   ├── preprocess.py          # Phase 2: 224x224 RGB PNG images + 0/1 masks + index.csv
│   │   ├── split.py               # Phase 2: grouped 70/15/15 splits + class weights
│   │   ├── augmentation.py        # Phase 2/3: train-only augmentation (no horizontal flip; JPEG 60-95 for both classes)
│   │   └── dataset.py             # Phase 2: PyTorch Dataset + build_dataloaders(cfg)
│   ├── models/                    # Phase 3: classifier + calibration + abstain + U-Net
│   │   ├── training_utils.py      # shared: device, output folders, checkpoints, Drive mirror/restore, CSV logger, metrics
│   │   ├── classifier.py          # EfficientNet-B0, Dropout + Linear(1280 -> 1 logit)
│   │   ├── train_classifier.py    # classifier training loop (--resume, --smoke)
│   │   ├── calibration.py         # temperature scaling on validation logits + reliability diagram
│   │   ├── abstain.py             # Real / Fake / Inconclusive thresholds + predict_with_abstain()
│   │   ├── unet.py                # hand-written U-Net (ResNet18 encoder, skip connections, bilinear decoder)
│   │   └── train_unet.py          # U-Net training loop: BCE + soft Dice (--resume, --smoke)
│   ├── explain/                   # Phase 4: Grad-CAM / localisation helpers (not built yet)
│   ├── evaluation/                # Phase 3: validation slice report; Phase 4: test metrics
│   │   └── slice_report.py        # per-editor / compression-group / pathology-class validation report
│   ├── rag/                       # Phase 4: chunking, embeddings, FAISS, LLM
│   ├── api/                       # Phase 5: FastAPI backend
│   └── report/                    # Phase 5: PDF report with ReportLab
├── app/                           # Phase 5: Streamlit interface
├── knowledge_base/
│   ├── papers/                    # research paper PDFs for RAG
│   └── index/                     # FAISS index + chunk store (rebuilt, git-ignored)
├── outputs/
│   ├── models/                    # trained weights, temperature.json, abstain_thresholds.json (git-ignored)
│   ├── figures/                   # plots: shortcut histograms, training curves, reliability, coverage, predictions
│   ├── metrics/                   # data_report, shortcut_report, class_weights, classifier_log, unet_log, val_slice_report
│   ├── reports/                   # generated PDF reports
│   └── smoke/                     # --smoke outputs only (64 images, 1 epoch; git-ignored, never mixed with real outputs)
├── tests/
│   ├── test_phase1.py             # unit tests: config, loaders, audit
│   ├── test_phase2.py             # unit tests: splits, masks, augmentation, dataset
│   └── test_phase3.py             # unit tests: augmentation fix, classifier, U-Net, calibration, abstain, utils, slice report
└── docs/
    └── MANUAL_DATA_STEPS.md       # exact numbered manual data download steps
```

---

## Datasets (what we actually verified)

| Dataset | Role | Source | Verified facts | Licence |
|---|---|---|---|---|
| **MedForge-90K** | Main dataset (chest X-ray part) | Hugging Face `RichardChenZH/MedForge-90K`; GitHub `richardChenzhihui/ACL2026-MedForge` holds code only | 95,276 images total (31,990 real; 63,286 fake from 10 editors). Chest X-ray part: 12,000 real + 22,332 fake (edit/remove). Every fake has a binary 1024x1024 PNG mask (`*_bbox_mask.png`) and a `.txt` explanation. `dataset_mapping.json` links each fake to its source real image. Full repo ~22.5 GB. | **C-UDA** (dataset card) |
| **MedSynthDetect** | Backup + unseen-generator test set | Mendeley Data, DOI `10.17632/3vjbk4rw2x.1` (manual download) | Six folders: `X-ray` 500, `AI_X-ray` 500, `CT Scan` 500, `AI_CT Scan` 500, `MRI` 496, `AI_MRI` 385 (2,881 images). 512x512 PNG, ChatGPT-generated fakes. No masks, no patient/source IDs (sequential numbering only). | CC BY 4.0 |
| **CXR-Deepfake-Images** | Optional extra unseen-generator set | Hugging Face `AI4Med-Lab/CXR-Deepfake-Images` | Exists and is downloadable. `train/` + `test/`, each with `cxrirgen.zip`, `progemu.zip`, `qwen.zip` (1,000 images each) and `Reports.csv`. **100% synthetic - no real images.** ~2.7 GB total. | "other" (see dataset card) |

**Our subset:** 8,000 chest X-ray images from MedForge-90K = **4,000 real +
4,000 fake** (balanced, 200 fakes per editor x edit/remove group), each fake
with its mask and explanation. Random selection is seeded with 42.

**Leakage note:** MedForge chest fakes are derived from only 1,238 source real
images. Our `manifest.csv` records `source_image_id` for every image, so Phase 2
splits **by `source_image_id`** (all derivatives of one source image stay in the
same split). MedSynthDetect has no source IDs and is therefore only a secondary
test set.

**What Phase 2 splits actually contain:** of the 8,000 images, the 333 real
`normal` radiographs are held out in `data/splits/normal_holdout.csv` (never
trained on; used later as a false-positive check). The remaining **7,667 images
(3,667 real + 4,000 fake) in 4,425 source groups** are split 70/15/15. Note that
2,000 of the 4,000 fakes were generated from `normal` radiographs; 37 of the 333
normal-holdout source images therefore also have fake derivatives in the
splits (710 fake rows, label 1). The normal **images** themselves are excluded
from train/val/test; those fakes stay in the supervised splits.

Details and manual steps: **[docs/MANUAL_DATA_STEPS.md](docs/MANUAL_DATA_STEPS.md)**

---

## Setup

### Local (Windows / Linux / macOS)

```bash
cd mediscan-rag
python -m venv .venv
# Windows:  .venv\Scripts\activate      Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
```

### Google Colab (free T4) with Google Drive

1. Mount Drive: `from google.colab import drive; drive.mount('/content/drive')`
2. Put the project in Colab (clone from GitHub or unzip from Drive).
3. `pip install -r requirements.txt`
4. In `config.yaml` set `use_drive_data: true`, or set the environment variable
   `MEDISCAN_DATA_ROOT=/content/drive/MyDrive/MediScan-RAG/data/raw`.
5. Run the commands below. The full step-by-step is in
   [docs/MANUAL_DATA_STEPS.md](docs/MANUAL_DATA_STEPS.md).

---

## Phase 1: how to run

```bash
# 1. Download 4,000 real + 4,000 fake chest X-rays from MedForge-90K (Hugging Face)
python src/data/download_medforge.py

# 2. (Manual) download MedSynthDetect from Mendeley and place the six folders in
#    data/raw/medsynthdetect/ - see docs/MANUAL_DATA_STEPS.md - then:
python src/data/medsynthdetect.py

# 3. (Optional) download CXR-Deepfake-Images (AI-generated test images only)
python src/data/download_cxr_deepfake.py

# 4. Audit everything under data/raw and write outputs/metrics/data_report.json
python src/data/audit.py

# 5. Explore samples in the notebook
jupyter notebook notebooks/01_data_exploration.ipynb

# 6. Run the Phase 1 unit tests
python -m unittest discover -s tests -v
```

Useful options:

* `python src/data/download_medforge.py --limit 16` - tiny subset for a quick test.
* `python src/data/download_medforge.py --local-source D:\medforge_full` - copy from a
  manually downloaded copy of the Hugging Face repo instead of downloading.
* Re-running any download script is safe: existing files are skipped.

---

## Phase 1 outputs

| File | What it contains |
|---|---|
| `data/raw/medforge/manifest.csv` | 8,000 rows: label (0 real / 1 fake), `source_image_id`, editor, forgery type, disease, mask path, explanation path |
| `outputs/metrics/data_report.json` | Full audit: counts per class, sizes, formats, mask coverage, metadata/ID findings, duplicate and corrupted files |
| `data/raw/medsynthdetect/manifest.csv` | Manifest for MedSynthDetect once you place the files manually |
| `notebooks/01_data_exploration.ipynb` | Grids of real vs fake samples, mask overlays, real-vs-fake pairs, audit tables |

---

## Phase 2: preprocessing, leakage-free splits and augmentation

### How to run

From `mediscan-rag/`, after the Phase 1 data are in `data/raw/medforge/`:

```bash
python src/data/build_metadata.py          # 1. master metadata table
python src/data/preprocess.py              # 2. 224x224 RGB PNG images + 0/1 masks + index.csv
python src/data/shortcut_check.py          # 3. shortcut report + figures (raw and processed)
python src/data/split.py                   # 4. grouped 70/15/15 splits + class weights
python -m unittest discover -s tests -v    # 5. unit tests (Phase 1 + Phase 2)
jupyter notebook notebooks/02_preprocessing_check.ipynb   # 6. visual check
```

`preprocess.py` is safe to re-run: existing PNGs are skipped and re-verified. All settings live
in `config.yaml` (`preprocess`, `splitting`, `augmentation`, `imagenet`, `training`).

### Pipeline

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `build_metadata.py` | Reads the raw MedForge manifest and image headers; writes one tidy row per image | `data/processed/metadata.csv` |
| 2 | `preprocess.py` | Resizes every image to 224x224 RGB and saves lossless PNG; resizes masks with NEAREST and binarises to 0/1; all-zero mask for reals; re-opens every pair and checks mask shape == image shape | `data/processed/images/`, `data/processed/masks/`, `data/processed/index.csv` |
| 3 | `shortcut_check.py` | Compares real vs fake on size, format, file size, JPEG tables, metadata and pixel intensity | `outputs/metrics/shortcut_report.json`, `outputs/figures/shortcut_*.png` |
| 4 | `split.py` | StratifiedGroupKFold (20 folds) grouped by `source_image_id`; holds out real normal images; computes balanced class weights | `data/splits/{train,val,test,normal_holdout}.csv`, `outputs/metrics/class_weights.json` |
| 5 | `augmentation.py` + `dataset.py` | PyTorch Dataset returning `(image, label, mask, metadata)` and `build_dataloaders(cfg)` | used by Phase 3 training |

### `metadata.csv` columns

`image_path` (raw path relative to the raw-data root), `label` (0 = real, 1 = fake),
`pathology_class`, `source_image_id`, `mask_path` (raw mask for fakes, empty for reals),
`original_width`, `original_height`, `file_format`, `has_real_counterpart_on_disk`.

`data/processed/index.csv` links the raw rows to the processed PNGs through an **opaque
sample ID** (`sample_00000` ... `sample_07999`, assigned in seeded shuffled order) so file
names never reveal the label (the raw manifest is ordered all-real first, all-fake second).

### Shortcut check: what was found and fixed

| Trait (raw files) | Real vs fake | abs AUC | Status |
|---|---|---|---|
| Dimensions, format, colour mode, subsampling, baseline flag, EXIF/ICC | identical: 1024x1024 JPEG RGB, no metadata | - | no shortcut |
| JPEG quantisation tables | all 4,000 reals use `369/558`; 2,000 fakes from 5 editors (`flux.1-dev`, `stable-diffusion-3.5-large`, `stable-diffusion-3.5-medium`, `stable-diffusion-xl-1.0-inpainting-0.1`, `step1x-edit`) use `1858/2780` | 0.750 | **shortcut -> removed** by decoding to pixels and saving uniform PNG |
| Raw file size | median 222.7 KB (real) vs 112.0 KB (fake) | 0.836 | **shortcut -> removed**: the model only sees the pixel tensor; every file is re-saved uniformly |
| Mean pixel intensity | median 105.4 vs 103.9 | 0.585 | weak; partly compression-driven (same-JPEG control: 0.564) |
| Pixel intensity std | median 82.8 vs 81.1 | 0.637 | weak; same-JPEG control: 0.561 |

* **Fixed:** every image is now the same format/mode/size (PNG, RGB, 224x224), so the
  JPEG-table and raw-file-size shortcuts no longer exist in the files the model reads.
  Label-dependent metadata (`has_real_counterpart_on_disk`, `source_image_id`, editor)
  and raw/processed file paths stay in CSV/metadata dicts and are never model inputs.
* **Remaining limitation:** after resizing, a weak global brightness/contrast difference
  survives (mean abs AUC 0.585, std abs AUC 0.631; fakes are slightly more varied). It is
  partly real content, not just compression, and is reported honestly. Training applies
  brightness/contrast/noise/JPEG augmentation so the classifier cannot rely on one fixed
  global intensity. Processed PNG byte size also differs (fakes carry slightly more fine
  texture), but it is not a model input and the texture itself is genuine image content.

### Splits and class weights

| Split | Rows | % rows | Groups | Real | Fake | Real % | Fake % |
|---|---|---|---|---|---|---|---|
| train | 5,369 | 70.0% | 3,100 | 2,572 | 2,797 | 47.9% | 52.1% |
| val | 1,149 | 15.0% | 661 | 547 | 602 | 47.6% | 52.4% |
| test | 1,149 | 15.0% | 664 | 548 | 601 | 47.7% | 52.3% |
| **total** | **7,667** | **100%** | **4,425** | **3,667** | **4,000** | 47.8% | 52.2% |
| normal_holdout | 333 | - | 333 | 333 | 0 | 100% | 0% |

* **Zero `source_image_id` overlap** between train/val/test (asserted in `split.py` and the tests).
* Largest per-class deviation from the overall split ratios: **0.55 percentage points**.
* `normal_holdout.csv`: 333 real `normal` images (all-zero masks), excluded from all splits;
  37 of their source groups also have fakes (710 rows) in train/val/test, which stay there.
* Class weights (train split, `n / (2 * count)`): real `0` = **1.04374**, fake `1` = **0.959778**
  -> `outputs/metrics/class_weights.json`.

### Augmentation (training split only)

* Random rotation in `[-10, +10]` degrees with the **same angle** for image (bilinear) and
  mask (nearest-neighbour, stays 0/1). **No horizontal flip** (it would mirror chest anatomy).
* Brightness and contrast jitter `+-15%`, mild Gaussian noise (sigma up to 0.02, probability
  0.5) and optional mild JPEG compression (quality **60-95**, probability 0.3) on the **image only**.
  Real and fake images get exactly the same random draws (`augment_pair()` never receives the
  label). *Phase 3 change:* the JPEG quality range was widened from 70-95 to 60-95 in
  `config.yaml` (`jpeg_quality_min: 60`); the probability and the range are identical for both classes.
* Validation and test: resize (no-op at 224) + ImageNet mean/std normalisation only.
* `ChestXrayDataset` returns `(image [3,224,224] float32, label int64 0/1, mask [1,224,224]
  float32 0/1, metadata dict)`; `build_dataloaders(cfg)` builds train/val/test loaders from
  `config.yaml` (`training.batch_size` = 32, `training.num_workers` = 2).

### Phase 2 outputs

| File | What it contains |
|---|---|
| `data/processed/metadata.csv` | Master table: 8,000 rows with the columns listed above |
| `data/processed/index.csv` | Maps `sample_id` to label, class, group, raw + processed paths and mask area |
| `data/processed/images/`, `masks/` | 8,000 RGB PNG images and 8,000 binary PNG masks (224x224, git-ignored) |
| `data/splits/train.csv`, `val.csv`, `test.csv`, `normal_holdout.csv` | Split membership (`fold`, `split` included) |
| `outputs/metrics/shortcut_report.json` | Raw and processed shortcut check numbers + findings |
| `outputs/metrics/class_weights.json` | Balanced real/fake weights computed on the train split |
| `outputs/figures/shortcut_*.png` | File-size, JPEG-table, intensity and processed-check histograms |
| `notebooks/02_preprocessing_check.ipynb` | Split tables, class plots, shortcut summary, processed and augmented grids |
| `tests/test_phase2.py` | 19 Phase 2 tests (+ 9 Phase 1 = 28 total, all passing) |

---

## Phase 3: classifier training, calibration, abstention and U-Net localiser

Phase 3 turns the Phase 2 data pipeline into trained models. A laptop only runs a **64-image, 1-epoch CPU smoke test** (`--smoke`); the real training runs on a **free Google Colab T4** with `notebooks/03_train_colab.ipynb`, which mirrors every checkpoint, log and figure to Google Drive after every epoch and resumes after disconnects.

### What was built

| # | Component | File | What it does |
|---|---|---|---|
| 1 | Augmentation fix | `src/data/augmentation.py` | Optional JPEG compression uses quality **60-95** (was 70-95) with the same probability (`0.3`) for real and fake. `augment_pair()` never receives the label, so the draws cannot differ by class; `jpeg_settings(cfg)` returns the one shared `(prob, q_min, q_max)`. Still no horizontal flip; rotation is identical on image + mask. |
| 2 | Classifier | `src/models/classifier.py` | torchvision **EfficientNet-B0** with ImageNet weights; the 1,000-class head is replaced by `Dropout(0.2) + Linear(1280 -> 1)`. Outputs **one logit** (real = 0, fake = 1); `collect_logits()` runs inference for calibration. |
| 3 | Classifier trainer | `src/models/train_classifier.py` | `BCEWithLogitsLoss` with `pos_weight = w_fake / w_real` from `class_weights.json` (= 0.959778 / 1.04374 = **0.9196**); AdamW lr 1e-4, weight decay 1e-4, cosine schedule, max 15 epochs, mixed precision on GPU, early stopping patience 4 on **validation AUROC**. Per epoch: train loss, val loss, val AUROC, val accuracy -> `classifier_log.csv`. `classifier_last.pt` saved every epoch, `classifier_best.pt` on val-AUROC gain; `--resume` supported. |
| 4 | Calibration | `src/models/calibration.py` | Temperature scaling `p = sigmoid(logit / T)`: one `T` fitted on **validation** logits by LBFGS on NLL (bounded to `[0.05, 100]`; kept at 1.0 if it does not improve NLL). Reports NLL, Brier, ECE and MCE before/after, saves `temperature.json` and a reliability diagram. |
| 5 | Abstain rule | `src/models/abstain.py` | `p >= hi -> "Fake"`, `p <= lo -> "Real"`, otherwise `"Inconclusive"`. Searches `(lo, hi)` built from the calibrated validation probabilities for the **widest coverage** whose selective accuracy is >= `abstention.target_selective_accuracy` (0.95). `predict_with_abstain(logits)` returns `(labels, calibrated_probs, statuses)` and only ever emits `"Real"`, `"Fake"` or `"Inconclusive"`. Saves `abstain_thresholds.json` and a coverage-vs-accuracy plot. |
| 6 | Slice report | `src/evaluation/slice_report.py` | Validation-only accuracy + AUROC (all reals vs that slice's fakes) per **editor** (10 editors parsed from `raw_image_path`), per **compression group** (heavy-compression editors vs same-quality editors, derived from `shortcut_report.json`) and per **pathology class** (11 classes). Slices whose AUROC differs from the overall validation AUROC by **more than 0.10** are flagged; slices with fewer than 10 images in their smaller class are marked `*` (their AUROC is very noisy). |
| 7 | U-Net | `src/models/unet.py` | Hand-written U-Net (~55 lines): pretrained **ResNet18 encoder** (stem, layer1-4), decoder with bilinear upsampling (`F.interpolate`), concatenated skip connections, and a 1x1 head giving **one logit channel at the input HxW**. |
| 8 | U-Net trainer | `src/models/train_unet.py` | Loss = `BCEWithLogitsLoss` + soft Dice (1 - Dice). Real training images carry all-zero masks, so the network learns to predict an empty mask on genuine X-rays. AdamW lr 3e-4, weight decay 1e-4, cosine schedule, max 20 epochs, mixed precision, early stopping patience 5 on **validation Dice of fake images only** (threshold 0.5), IoU also logged. Saves `unet_best.pt`, `unet_last.pt`, `unet_log.csv`, `unet_curves.png` and `unet_val_predictions.png` (8 validation fakes: image / ground-truth mask / predicted mask). |
| 9 | Shared utilities | `src/models/training_utils.py` | Device choice (CPU for `--smoke`), output folders, atomic checkpoint save (`.tmp` + `os.replace`), Google Drive mirror + automatic restore, epoch CSV logger with resume truncation, metric helpers (AUROC, Dice, IoU), and `build_train_val_loaders()` which reads **only** `train.csv` and `val.csv`. |
| 10 | Colab notebook | `notebooks/03_train_colab.ipynb` | Mounts Drive, clones/pulls the GitHub repo (placeholder `GITHUB_REPO_URL` at the top), pip installs `requirements.txt`, unzips `MyDrive/mediscan-rag/data.zip`, checks the GPU, runs classifier -> calibration -> abstain -> slice report -> U-Net as separate `--resume` cells, then summarises everything directly from Drive. |

### How to run

**A. Local smoke test (CPU, ~1 minute, writes only to `outputs/smoke/`):**

```bash
python src/models/train_classifier.py --smoke
python src/models/calibration.py --smoke
python src/models/abstain.py --smoke
python src/evaluation/slice_report.py --smoke
python src/models/train_unet.py --smoke
python -m unittest discover -s tests -v
```

`--smoke` forces CPU, 1 epoch (`training.smoke.max_epochs`), batch size 8, 0 workers and a balanced 64-image subset (48 train = 24 real + 24 fake; 16 val = 8 real + 8 fake) drawn with seeded `torch.utils.data.Subset` positions from `train.csv` / `val.csv`. Everything is written under `outputs/smoke/{models,metrics,figures}` and never overwritten by, or mixed with, the real outputs. None of the Phase 3 scripts reads `test.csv` or `normal_holdout.csv`.

**B. Real training on Google Colab (free T4) with Drive checkpoints:**

1. **Push the repo to GitHub** (`git push`) and copy the repository URL.
2. **Create `data.zip` once on the laptop** (from the local `mediscan-rag/` folder) and upload it to `MyDrive/mediscan-rag/data.zip`:

   ```python
   # run inside the local mediscan-rag/ folder -> creates data.zip
   import zipfile
   from pathlib import Path
   with zipfile.ZipFile("data.zip", "w", zipfile.ZIP_DEFLATED) as z:
       for folder in ("data/processed", "data/splits"):
           for p in sorted(Path(folder).rglob("*")):
               if p.is_file():
                   z.write(p, p.as_posix())
       for name in ("class_weights.json", "shortcut_report.json"):
           z.write(Path("outputs/metrics") / name, f"outputs/metrics/{name}")
   ```

   The zip holds `data/processed/` (8,000 images + 8,000 masks + `index.csv` + `metadata.csv`), `data/splits/` and the two Phase 2 JSONs needed by Phase 3 (`class_weights.json` for `pos_weight`, `shortcut_report.json` for the compression groups). `data/raw/` is not needed on Colab.
3. **Open `notebooks/03_train_colab.ipynb` in Colab** (upload it or `File > Open notebook > GitHub`), then `Runtime > Change runtime type > T4 GPU`.
4. In **section 1** of the notebook replace `GITHUB_REPO_URL` (`YOUR_GITHUB_USERNAME` placeholder) with your repository URL.
5. **`Runtime > Run all`** and allow Drive access. The notebook clones/pulls the repo, installs requirements, unzips `data.zip` into `/content/mediscan-rag` (skipped if already extracted), checks CUDA, sets `MEDISCAN_DRIVE_OUTPUTS=/content/drive/MyDrive/mediscan-rag/outputs`, and runs the five steps. Expected T4 time: roughly 1-3 minutes per classifier epoch (15 epochs max) and a few minutes per U-Net epoch (20 epochs max) - the exact pace is printed each epoch.
6. **If Colab disconnects** (free T4 sessions are time-limited): reconnect, pick the T4 runtime again, `Runtime > Run all`. Settings/mount/clone/pip/unzip/GPU/Drive cells are idempotent; the trainer cells use `--resume`, restore `*_last.pt` + the CSV log from Drive if the local VM is fresh, and continue from the last completed epoch. A step that had already finished prints `training already finished ... nothing to do` and returns immediately.
7. **Bring the results home:** in the Colab file browser open `drive/MyDrive/mediscan-rag/`, right-click `outputs` -> Download (Colab zips it), then unzip it over your local `mediscan-rag/` so the folders merge into `mediscan-rag/outputs/{models,metrics,figures}/`.

The same steps can be run manually in a Colab terminal from the repo root:

```bash
export MEDISCAN_DRIVE_OUTPUTS=/content/drive/MyDrive/mediscan-rag/outputs
python src/models/train_classifier.py --resume
python src/models/calibration.py
python src/models/abstain.py
python src/evaluation/slice_report.py
python src/models/train_unet.py --resume
```

**Drive mirror:** when `paths.drive_outputs` in `config.yaml` (or the environment variable `MEDISCAN_DRIVE_OUTPUTS`, which wins) points to a folder, every file written under `outputs/` is copied to the same relative path inside that folder - after every epoch for checkpoints, logs and curves. Missing local files are restored from Drive automatically before loading (`training_utils.restore_from_drive`).

### Phase 3 outputs

| File (normal run; `--smoke` uses `outputs/smoke/...`) | Written by | Contents |
|---|---|---|
| `outputs/models/classifier_best.pt`, `classifier_last.pt` | `train_classifier.py` | Best-val-AUROC checkpoint and latest epoch; state dicts, optimizer/scheduler/scaler state, epoch, best AUROC/epoch, early-stopping state, config snapshot |
| `outputs/metrics/classifier_log.csv` | `train_classifier.py` | One row per epoch: `epoch, train_loss, val_loss, val_auroc, val_accuracy, lr, epoch_time_s` |
| `outputs/figures/classifier_curves.png` | `train_classifier.py` | Loss curves + validation AUROC / accuracy, redrawn every epoch |
| `outputs/models/temperature.json` | `calibration.py` | Fitted `T` (bounds, fit method), NLL / Brier / ECE / MCE before and after, checkpoint info |
| `outputs/figures/reliability_diagram.png` | `calibration.py` | Confidence vs observed fraction of fakes, before vs after temperature scaling |
| `outputs/models/abstain_thresholds.json` | `abstain.py` | `lo`, `hi`, target selective accuracy, coverage, selective accuracy, status counts |
| `outputs/figures/coverage_accuracy.png` | `abstain.py` | Coverage vs selective accuracy sweep, target line and chosen `(lo, hi)` point |
| `outputs/metrics/val_slice_report.json` | `slice_report.py` | Overall validation metrics + per-editor, per-compression-group and per-pathology-class accuracy/AUROC/delta/flag, list of flagged slices |
| `outputs/models/unet_best.pt`, `unet_last.pt` | `train_unet.py` | Best-val-Dice (fakes) checkpoint and latest epoch, with resume state |
| `outputs/metrics/unet_log.csv` | `train_unet.py` | One row per epoch: `epoch, train_loss, val_loss, val_dice_fake, val_iou_fake, lr, epoch_time_s` |
| `outputs/figures/unet_curves.png` | `train_unet.py` | Loss curves + validation Dice / IoU on fake images |
| `outputs/figures/unet_val_predictions.png` | `train_unet.py` | 8 validation fakes: image / ground-truth mask / predicted mask (threshold 0.5) with per-image Dice |

### Local smoke-test results (CPU, 1 epoch, 64 images - code check only)

| Step | Result |
|---|---|
| `train_classifier.py --smoke` | epoch 1 (4.8 s): train loss **0.6733**, val loss **0.6824**, val AUROC **0.4375**, val accuracy **0.3750**; checkpoints, log and curves written |
| `calibration.py --smoke` | fitted `T = 100.0` (upper bound); NLL **0.71042 -> 0.69328**, Brier **0.25862 -> 0.25007**, ECE **0.24471 -> 0.00008** |
| `abstain.py --smoke` | `lo = 0.0`, `hi = 0.500624`; coverage **12.5%** (2 of 16 accepted), selective accuracy **100%**; status counts Real 0 / Fake 2 / Inconclusive 14 |
| `slice_report.py --smoke` | 16 validation images (8 real, 8 fake), overall accuracy 0.3750, overall AUROC 0.4375; 10 flagged slices, **all** with `*` (1-2 fakes per slice, so AUROC is 0.0 or 1.0 by chance) |
| `train_unet.py --smoke` | epoch 1 (7.3 s): train loss **1.5371**, val loss **1.6231**, val Dice (fakes) **0.0130**, val IoU (fakes) **0.0065**; 8-fake prediction figure written |
| `python -m unittest discover -s tests -v` | **64 tests OK** (9 Phase 1 + 19 Phase 2 + 36 Phase 3), no skips |
| `--resume` re-run of a finished smoke trainer | fast no-op: `training already finished ... nothing to do`, CSV log unchanged |

These numbers only prove that every code path runs end to end on a CPU in about a minute. A 1-epoch model on 48 images is essentially untrained, so its AUROC, the extreme temperature (clamped at 100), the tiny coverage and the flagged one-fake slices say nothing about the model - the real metrics come from the Colab run.

### Design notes and limitations

* **Validation only in Phase 3.** Model selection (classifier: val AUROC; U-Net: val Dice on fakes), temperature `T`, abstain thresholds `(lo, hi)` and the slice report all use `data/splits/val.csv`. The reported calibration/abstention/slice numbers are therefore measured on the same split that chose them and are somewhat optimistic; the held-out **test split is untouched** until Phase 4 (evaluated once).
* **Temperature scaling** is a single scalar fitted by LBFGS on validation NLL; it cannot change AUROC (monotone transform). It is bounded to `[0.05, 100]` and rejected if it does not lower validation NLL versus `T = 1`, so it can never make validation NLL worse.
* **Abstain thresholds.** Candidates are `lo` in `{0.0} U {validation probabilities < 0.5}` and `hi` in `{1.0} U {validation probabilities > 0.5}`, which guarantees `lo < hi` and no overlap. Ties in coverage / selective accuracy are broken towards symmetric margins (`lo + hi ~ 1`). If the target accuracy is unreachable, the best-accuracy pair is saved with `target_met: false`.
* **Editors and compression groups are derived, not invented.** Split CSVs do not carry an `editor` column, so editors are parsed from `raw_image_path` (`.../deepfake/<editor>/<forgery_type>/<disease>/<file>.jpeg`; reals -> `real`). Compression groups come from `outputs/metrics/shortcut_report.json`: the 5 editors whose raw JPEG quantisation tables were `1858/2780` (2,000 fakes) are `heavy_compression`; the 5 editors using the real tables `369/558` are `same_quality`.
* **Slice comparisons.** Editor slices reuse all validation reals versus that editor's validation fakes; pathology slices use every validation image of that class; compression slices use all validation reals versus the fakes of that group. `flagged` is strictly `|AUROC(slice) - AUROC(overall)| > 0.10`. Slices with fewer than 10 images in their smaller class are marked `small_slice` (`*` in the table) because their AUROC is very noisy.
* **`pos_weight`.** `class_weights.json` stores balanced per-class weights `w_real = 1.04374`, `w_fake = 0.959778`; for the binary `BCEWithLogitsLoss` this becomes `pos_weight = w_fake / w_real = 0.91956` (= 2,572 / 2,797).
* **U-Net loss on real images.** Real training images are included with all-zero masks and loss `BCE + (1 - soft Dice)`; soft Dice keeps a useful gradient even when both target and prediction are nearly empty. Validation Dice / IoU are computed on **fake validation images only** at threshold 0.5, since the real masks are trivially empty.
* **Grad-CAM / explanation helpers are not part of the Phase 3 build** (the earlier roadmap grouped them with Phase 3); `src/explain/` stays empty and they are planned for Phase 4 together with the evaluation and RAG modules.
* **Runtime environment used for the smoke test:** Windows laptop, 12 logical cores, CPU-only, Python 3.13 / torch 2.16.0+cpu / torchvision 0.29.2, scikit-learn 1.9.1. Pretrained ImageNet weights for EfficientNet-B0 and ResNet18 (~20 MB and ~45 MB) are downloaded and cached by torchvision on first use.
* **Colab deliverables not executable locally:** `notebooks/03_train_colab.ipynb` needs a GPU runtime and Google Drive (`google.colab.drive`); only its Python syntax was verified locally. The data zip upload and the GitHub push are manual steps for the user.

---

## Roadmap (6 days / 6 phases)

1. **Phase 1 (done):** project setup, dataset acquisition, data audit, exploration notebook.
2. **Phase 2 (done):** metadata, shortcut check, 224x224 PNG preprocessing, leakage-free 70/15/15 splits, augmentation, PyTorch Dataset/DataLoaders.
3. **Phase 3 (done):** EfficientNet-B0 classifier training, temperature calibration, "Inconclusive" abstain thresholds, validation slice report, U-Net localiser + Colab/Drive training notebook (real training on Colab T4; local 64-image smoke test passed).
4. **Phase 4:** held-out test evaluation, Grad-CAM explanations, RAG pipeline (chunking, embeddings, FAISS, LLM), unseen-generator tests (MedSynthDetect).
5. **Phase 5:** FastAPI backend, Streamlit UI, PDF report.
6. **Phase 6:** documentation, report, slides, demo video, final submission.

---

## Citation

If you use MedForge-90K, cite the authors as requested on the dataset page:

```bibtex
@misc{chen2026medforgeinterpretablemedicaldeepfake,
  title={MedForge: Interpretable Medical Deepfake Detection via Forgery-aware Reasoning},
  author={Zhihui Chen and Kai He and Qingyuan Lei and Bin Pu and Jian Zhang and Yuling Xu and Mengling Feng},
  year={2026}, eprint={2603.18577}, archivePrefix={arXiv}, primaryClass={cs.AI},
  url={https://arxiv.org/abs/2603.18577}
}
```

MedSynthDetect: Sadman Sadik Khan, Md Muhetul Islam, Daffodil International
University, Mendeley Data, V1, DOI `10.17632/3vjbk4rw2x.1`, CC BY 4.0.
