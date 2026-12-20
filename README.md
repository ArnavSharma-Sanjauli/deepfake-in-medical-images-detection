# MediScan-RAG: Deepfake Detection in Medical Images Using Deep Learning

**AI-assisted preliminary authenticity screening for chest X-ray images.**
Classification (real vs manipulated/AI-generated) + suspicious-region localisation
(U-Net + Grad-CAM) + calibrated confidence with an "Inconclusive" abstain option +
RAG explanations grounded in research papers (Sentence Transformers + FAISS + LLM).

> **Disclaimer:** MediScan-RAG is a college minor project for **preliminary
> authenticity screening only**. It is **not** a medical diagnostic device and
> must never be used to make clinical decisions.

**Status:** Phase 2 of 6 complete (preprocessing, shortcut check, leakage-free
splits, augmentation, PyTorch Dataset/DataLoader). No models have been trained
yet and there is no web UI yet.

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
│   └── 02_preprocessing_check.ipynb # Phase 2: splits, shortcut check, processed + augmented grids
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
│   │   ├── augmentation.py        # Phase 2: train-only augmentation (no horizontal flip)
│   │   └── dataset.py             # Phase 2: PyTorch Dataset + build_dataloaders(cfg)
│   ├── models/                    # Phase 3: classifier + U-Net
│   ├── explain/                   # Phase 3: Grad-CAM / localisation helpers
│   ├── evaluation/                # Phase 4: metrics, calibration, abstention
│   ├── rag/                       # Phase 4: chunking, embeddings, FAISS, LLM
│   ├── api/                       # Phase 5: FastAPI backend
│   └── report/                    # Phase 5: PDF report with ReportLab
├── app/                           # Phase 5: Streamlit interface
├── knowledge_base/
│   ├── papers/                    # research paper PDFs for RAG
│   └── index/                     # FAISS index + chunk store (rebuilt, git-ignored)
├── outputs/
│   ├── models/                    # trained weights (git-ignored)
│   ├── figures/                   # plots, shortcut histograms, sample grids
│   ├── metrics/                   # data_report, shortcut_report, class_weights, later metrics
│   └── reports/                   # generated PDF reports
├── tests/
│   ├── test_phase1.py             # unit tests: config, loaders, audit
│   └── test_phase2.py             # unit tests: splits, masks, augmentation, dataset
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
  0.5) and optional mild JPEG compression (quality 70-95, probability 0.3) on the **image only**.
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

## Roadmap (6 days / 6 phases)

1. **Phase 1 (done):** project setup, dataset acquisition, data audit, exploration notebook.
2. **Phase 2 (done):** metadata, shortcut check, 224x224 PNG preprocessing, leakage-free 70/15/15 splits, augmentation, PyTorch Dataset/DataLoaders.
3. **Phase 3:** classifier training + U-Net localisation + Grad-CAM.
4. **Phase 4:** evaluation, confidence calibration, "Inconclusive" abstention, unseen-generator tests, RAG pipeline.
5. **Phase 5:** FastAPI backend, Streamlit UI, PDF report, MedSynthDetect testing.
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
