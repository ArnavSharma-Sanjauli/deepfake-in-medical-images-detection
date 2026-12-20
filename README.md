# MediScan-RAG: Deepfake Detection in Medical Images Using Deep Learning

**AI-assisted preliminary authenticity screening for chest X-ray images.**
Classification (real vs manipulated/AI-generated) + suspicious-region localisation
(U-Net + Grad-CAM) + calibrated confidence with an "Inconclusive" abstain option +
RAG explanations grounded in research papers (Sentence Transformers + FAISS + LLM).

> **Disclaimer:** MediScan-RAG is a college minor project for **preliminary
> authenticity screening only**. It is **not** a medical diagnostic device and
> must never be used to make clinical decisions.

**Status:** Phase 1 of 6 complete (project setup, dataset acquisition, data audit).
No models have been trained yet and there is no web UI yet.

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
│   ├── raw/                      # downloaded datasets (git-ignored, .gitkeep kept)
│   ├── processed/                # resized/cached images later (git-ignored)
│   └── splits/                   # train/val/test split CSVs later (git-ignored)
├── notebooks/
│   └── 01_data_exploration.ipynb # sample grids: real vs fake + mask overlays + audit tables
├── src/
│   ├── utils/
│   │   ├── config.py             # load config.yaml, resolve local/Colab paths
│   │   └── seed.py               # set_seed() for random, numpy, torch
│   ├── data/
│   │   ├── download_medforge.py  # download chest X-ray subset of MedForge-90K + manifest.csv
│   │   ├── download_cxr_deepfake.py # optional CXR-Deepfake-Images (AI-generated only)
│   │   ├── medsynthdetect.py     # read the six MedSynthDetect folders -> manifest.csv
│   │   └── audit.py              # data audit -> outputs/metrics/data_report.json
│   ├── models/                   # Phase 3: classifier + U-Net
│   ├── explain/                  # Phase 3: Grad-CAM / localisation helpers
│   ├── evaluation/               # Phase 4: metrics, calibration, abstention
│   ├── rag/                      # Phase 4: chunking, embeddings, FAISS, LLM
│   ├── api/                      # Phase 5: FastAPI backend
│   └── report/                   # Phase 5: PDF report with ReportLab
├── app/                          # Phase 5: Streamlit interface
├── knowledge_base/
│   ├── papers/                   # research paper PDFs for RAG
│   └── index/                    # FAISS index + chunk store (rebuilt, git-ignored)
├── outputs/
│   ├── models/                   # trained weights (git-ignored)
│   ├── figures/                  # plots and sample grids
│   ├── metrics/                  # data_report.json + later metrics
│   └── reports/                  # generated PDF reports
├── tests/
│   └── test_phase1.py            # quick unit tests for config, loaders, audit
└── docs/
    └── MANUAL_DATA_STEPS.md      # exact numbered manual data download steps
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
must split **by `source_image_id`** (all derivatives of one source image stay
in the same split). MedSynthDetect has no source IDs and is therefore only a
secondary test set.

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

## Roadmap (6 days / 6 phases)

1. **Phase 1 (done):** setup, dataset acquisition, data audit, exploration notebook.
2. **Phase 2:** preprocessing, leakage-free 70/15/15 splits by source image, dataset loaders.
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
