# Manual Data Steps (Phase 1)

This document lists **exactly what you have to do by hand**, in order, and
what the scripts do for you. Everything here was checked against the official
sources on 20 December 2026.

| Dataset | Role | Where it really lives | Licence (as shown on the source) | How we get it |
|---|---|---|---|---|
| **MedForge-90K** | Main dataset (chest X-ray slice only) | Hugging Face: `RichardChenZH/MedForge-90K` (the GitHub repo only holds code and links to Hugging Face) | **C-UDA** on the dataset card (not CC BY 4.0) | **Automatic** script `src/data/download_medforge.py` (verified working) |
| **MedSynthDetect** | Backup + unseen-generator test set | Mendeley Data, DOI `10.17632/3vjbk4rw2x.1` | CC BY 4.0 | **Manual browser download** (Mendeley's file endpoint blocked scripts with HTTP 403) |
| **CXR-Deepfake-Images** | Optional extra: AI-generated CXR only (no real images) | Hugging Face: `AI4Med-Lab/CXR-Deepfake-Images` | "other" on the dataset card | **Automatic** script `src/data/download_cxr_deepfake.py` (optional) |

---

## 1. MedForge-90K (main dataset) - automatic download

**What the official sources say (verified):**

* The GitHub repo `https://github.com/richardChenzhihui/ACL2026-MedForge`
  contains code only. Its README says the full dataset is on Hugging Face.
* Hugging Face size: 412,557 files, about 22.5 GB in total (all modalities).
* Layout that matters for us:
  * `real/chest-xray/<disease>/<source_id>.jpeg` - 12,000 real chest X-rays.
  * `deepfake/<editor>/chest-xray-<edit|remove>/<disease>/*.jpeg` - 22,332 fake
    chest X-rays from 10 editors.
  * `deepfake/<editor>/gt/bbox_mask/chest-xray-*/<disease>/*_bbox_mask.png` -
    one binary PNG mask per fake image (values 0 and 255, same size as image).
  * `deepfake/<editor>/gt/explanation/chest-xray-*/<disease>/*.txt` - short
    explanation per fake image.
  * `dataset_mapping.json` (113 MB) - index linking each fake image to its
    source real image (`real_image_path`), mask and explanation.
  * Verified sample: chest images are 1024x1024 RGB JPEG.

**Steps (local computer):**

1. Open a terminal in the `mediscan-rag/` folder.
2. Install the dependencies: `pip install -r requirements.txt`
3. Run the downloader: `python src/data/download_medforge.py`
4. Wait (a few minutes). It downloads `dataset_mapping.json` once (113 MB),
   then **4,000 real + 4,000 fake** chest X-ray images with their masks and
   explanations: 16,000 files, about **1.4 GB** in total. Progress is shown as
   one bar. If Colab or your Wi-Fi drops, just run the same command again -
   finished files are skipped. (If Hugging Face temporarily answers "429 Too
   Many Requests", the script waits and retries by itself; you can also set
   `num_workers: 8` or lower in `config.yaml`.)
5. Check the summary printed at the end: it should say
   `Complete images: 8000 (real=4000, fake=4000)` and `Failed files: 0`.
6. Run the audit: `python src/data/audit.py`

**If the automatic download is blocked (manual fallback):**

1. Install the Hugging Face CLI: `pip install -U "huggingface_hub[cli]"`
2. Download the whole repository to a separate folder (needs ~23 GB free):
   `hf download RichardChenZH/MedForge-90K --repo-type dataset --local-dir D:\medforge_full`
   (on Linux/Colab use `/content/medforge_full`).
3. Run our script in local-copy mode:
   `python src/data/download_medforge.py --local-source D:\medforge_full`
   It copies only the selected chest X-ray files into `data/raw/medforge/` and
   writes `manifest.csv` exactly like the automatic mode.
4. Alternative middle ground: download only `dataset_mapping.json` from the
   Hugging Face "Files" tab into `data/raw/medforge/_meta/dataset_mapping.json`,
   then run `python src/data/download_medforge.py` again (the script fetches the
   selected images itself).

**Folder layout you should see afterwards:**

```
data/raw/medforge/
  manifest.csv                       <- one row per downloaded image (8000 rows)
  _meta/dataset_mapping.json         <- official index (113 MB, metadata only)
  real/chest-xray/<disease>/<source_id>.jpeg
  deepfake/<editor>/chest-xray-edit/<disease>/*.jpeg
  deepfake/<editor>/chest-xray-remove/<disease>/*.jpeg
  deepfake/<editor>/gt/bbox_mask/chest-xray-*/<disease>/*_bbox_mask.png
  deepfake/<editor>/gt/explanation/chest-xray-*/<disease>/*.txt
```

`manifest.csv` columns: `dataset, image_path, label (0=real, 1=fake),
class_name, source_image_id, source_real_path, editor, forgery_type, disease,
mask_path, explanation_path`. **`source_image_id`** is the important one for
Phase 2: all images (real and fake) that come from the same source image share
this ID and must stay in the same train/val/test split.

---

## 2. MedSynthDetect (backup + unseen-generator test set) - MANUAL download

**What the official Mendeley page says (verified):**

* Page: `https://data.mendeley.com/datasets/3vjbk4rw2x/1`
* DOI: `10.17632/3vjbk4rw2x.1`, version 1, published 25 October 2026,
  licence **CC BY 4.0**.
* Six folders, all images 512x512 PNG, numbered 1.png, 2.png, ...:

  | Folder | Content | Count |
  |---|---|---|
  | `X-ray` | real X-ray | 500 |
  | `AI_X-ray` | ChatGPT-generated X-ray | 500 |
  | `CT Scan` | real CT | 500 |
  | `AI_CT Scan` | ChatGPT-generated CT | 500 |
  | `MRI` | real MRI | 496 |
  | `AI_MRI` | ChatGPT-generated MRI | 385 |

* There are **no masks**, **no patient IDs** and **no source-image IDs**
  (only sequential numbers). The page also lists a small metadata file
  `medical-real-vs-fake-image-metadata.json`.

**Exact steps to do by hand:**

1. Open `https://data.mendeley.com/datasets/3vjbk4rw2x/1` in your browser.
2. Read the licence (CC BY 4.0) and click **Download All**. Mendeley may ask
   you to sign in or confirm the download; the page shows the archive size
   (it contains all 2,881 images).
3. Extract the downloaded archive with 7-Zip / Windows Explorer.
4. Look inside the extracted folder. You should see the six folders listed
   above (they may be inside one extra parent folder - that is fine).
5. Move/copy those six folders into `mediscan-rag/data/raw/medsynthdetect/`.
   Final result (either layout works):

   ```
   data/raw/medsynthdetect/X-ray/1.png ...
   data/raw/medsynthdetect/AI_X-ray/1.png ...
   data/raw/medsynthdetect/CT Scan/1.png ...
   data/raw/medsynthdetect/AI_CT Scan/1.png ...
   data/raw/medsynthdetect/MRI/1.png ...
   data/raw/medsynthdetect/AI_MRI/1.png ...
   ```
   or
   ```
   data/raw/medsynthdetect/MedSynthDetect/<the six folders>/
   ```
6. Run the loader: `python src/data/medsynthdetect.py`
   It finds the six folders automatically (it ignores spaces, underscores and
   hyphens in folder names), prints counts per folder and writes
   `data/raw/medsynthdetect/manifest.csv`.
7. Run the audit again: `python src/data/audit.py`

**Notes / limitations to mention in your report:**

* Mendeley's public API returned HTTP 403 when scripts tried to download the
  file, and its folder listing was not exposed through the public API, so the
  download is manual by design.
* Because there are only sequential file numbers, MedSynthDetect cannot be
  split in a patient-leakage-free way. Use it as an **extra unseen-generator
  test set** (for example, train on MedForge chest X-rays and test on
  `X-ray` vs `AI_X-ray`), not as your main training set.

**On Google Colab:** mount Drive (section 4), upload the MedSynthDetect zip to
`MyDrive/MediScan-RAG/data/raw/medsynthdetect/`, extract it there with
`!unzip`, then run the loader.

---

## 3. CXR-Deepfake-Images (optional) - automatic download

**Does it exist? Yes.** `https://huggingface.co/datasets/AI4Med-Lab/CXR-Deepfake-Images`
(public, not gated, paper arXiv:2503.23149). Verified facts:

* Layout: `train/` and `test/`, each with `Reports.csv` (`image_name, report`)
  and three zips: `cxrirgen.zip`, `progemu.zip`, `qwen.zip` (~2.7 GB in total;
  each zip holds 1,000 images).
* Images are named `*.jpg` but the bytes are actually PNG, 256x256 RGB.
* **Every image is generated - there are no real images in this dataset.**
  It is an extra unseen-generator fake test set, not a balanced dataset.

**Steps (optional):**

1. `python src/data/download_cxr_deepfake.py`
   By default it downloads only the `test` split for `cxrirgen` and `progemu`
   (2,000 images, about 200 MB) and respects `data.cxr_deepfake.max_images`.
   To include the Qwen pipeline too:
   `python src/data/download_cxr_deepfake.py --methods cxrirgen progemu qwen`
2. It extracts into `data/raw/cxr_deepfake/<split>/<method>/`, deletes the zip
   after extraction, and writes `data/raw/cxr_deepfake/manifest.csv`.
3. Run `python src/data/audit.py` to include it in the report.

Manual fallback: download the zips and `Reports.csv` from the Hugging Face
"Files" tab, extract each zip into
`data/raw/cxr_deepfake/<split>/<method>/` and copy `Reports.csv` to
`data/raw/cxr_deepfake/<split>/Reports.csv`, then run the script again - it
skips already extracted folders and only builds the manifest.

---

## 4. Google Colab steps (free T4, data on Google Drive)

1. Open https://colab.research.google.com, create a new notebook, choose
   **Runtime -> Change runtime type -> T4 GPU** (GPU is not needed in Phase 1
   but you will need it in Phase 3).
2. Mount Google Drive (first cell):

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```

3. Create the Drive data folder once:

   ```python
   !mkdir -p "/content/drive/MyDrive/MediScan-RAG/data/raw"
   ```

4. Get the project onto Colab (choose one):
   * push `mediscan-rag/` to GitHub first and then
     `!git clone https://github.com/<your-username>/mediscan-rag.git /content/mediscan-rag`
   * or upload the project zip to Drive and `!unzip` it into `/content/`.
5. `%cd /content/mediscan-rag` and `!pip install -r requirements.txt`
6. Tell the code to use Drive. Open `config.yaml` and set
   `use_drive_data: true` (the Drive path is already
   `/content/drive/MyDrive/MediScan-RAG/data/raw`), or run this before the
   scripts:

   ```python
   import os
   os.environ["MEDISCAN_DATA_ROOT"] = "/content/drive/MyDrive/MediScan-RAG/data/raw"
   ```
   Note: the environment variable only lasts for the current Colab session.
7. Run the Phase 1 pipeline:

   ```python
   !python src/data/download_medforge.py
   !python src/data/audit.py
   ```
   Tip: if writing thousands of small files straight to Drive feels slow,
   download to local `/content/data/raw` first (leave `use_drive_data: false`),
   then copy `data/raw/medforge` to your Drive folder once at the end.
8. Copy `outputs/metrics/data_report.json` to Drive as well if you want to keep
   it after the Colab runtime resets.

---

## 5. Quick checklist

- [ ] `pip install -r requirements.txt`
- [ ] `python src/data/download_medforge.py` -> 8,000 images in `data/raw/medforge/`
- [ ] Download MedSynthDetect by hand from Mendeley -> `data/raw/medsynthdetect/`
- [ ] `python src/data/medsynthdetect.py` -> `manifest.csv` for MedSynthDetect
- [ ] (optional) `python src/data/download_cxr_deepfake.py`
- [ ] `python src/data/audit.py` -> `outputs/metrics/data_report.json`
- [ ] Open `notebooks/01_data_exploration.ipynb` and Run All
