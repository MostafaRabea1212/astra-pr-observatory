# ✦ ASTRA-PR — Deep-Space Celestial Pattern Recognition Observatory

**Course:** Pattern Recognition (`PR-2026`)  
**Modalities:**
1. **Photometric Spectroscopy (Tabular):** ALL **99,927** cleaned astronomical spectra from the **Sloan Digital Sky Survey (SDSS DR17)** (`GALAXY`, `QSO`, `STAR`).
2. **Real-Telescope Computer Vision (Images):** **557** verified real `96×96` RGB telescope cutouts downloaded from the **DESI Legacy Imaging Surveys (DR10)** matched directly to exact SDSS DR17 `(alpha/RA, delta/DEC)` sky coordinates.

---

## Key Highlights (100% Trained From Scratch — Zero Pretrained Models)

- **Zero Data Leakage Architecture:** Drops all 9 non-physical/telescope ID columns (`obj_ID`, `run_ID`, `rerun_ID`, `cam_col`, `field_ID`, `spec_obj_ID`, `plate`, `MJD`, `fiber_ID`), removes corrupted `-9999` sensor rows (`1`) and extreme physical outliers (`72`), splits 80/20 (`79,941` train / `19,986` held-out test) **before** fitting any scaler, feature selector, PCA, K-Means, or classifier.
- **Leak-Free Feature Engineering (`SpectralFeatureEngineer`):** Computes 4 astrophysical color indices (`u-g`, `g-r`, `r-i`, `i-z`) strictly inside scikit-learn `Pipeline`s. All 4 engineered indices rank **#2–#5** in Mutual Information (above every raw magnitude band!).
- **4 Pattern Recognition Classifiers + 5-Fold Stratified CV (Full 99,927 Clean Rows):**
  - **SVM (RBF, `C=15.0, gamma=0.1`)**: **96.83%** Accuracy | **96.34%** Macro F1 | **96.48%** 5-Fold CV F1
  - **Logistic Regression (`C=2.0`)**: **95.70%** Accuracy | **94.99%** Macro F1 | **95.10%** 5-Fold CV F1 *(Auto-Recommended Champion — Composite Score = 0.9603)*
  - **KNN (`k=5, manhattan, distance`)**: **94.26%** Accuracy | **93.49%** Macro F1 | **93.96%** 5-Fold CV F1
  - **Gaussian Naive Bayes**: **92.90%** Accuracy | **92.13%** Macro F1 | **92.10%** 5-Fold CV F1
- **Unsupervised Learning & Dimensionality Reduction:**
  - **K-Means Clustering (`k=3`)** validated via Elbow & Silhouette sweep (`k=2..8`): Silhouette = **0.422**
  - **3D PCA Cosmic Manifold:** Captures **69.4%** variance in 3 principal components.
- **Feature Selection:** Mutual Information ranking across all 12 raw + engineered features + Top-K SVM Macro-F1 curve (`k=4, 6, 8, 10, 12`).
- **Real-Telescope Computer Vision Lab (`557` real DESI DR10 cutouts, 80/20 split):**
  - **Custom Scratch PyTorch CNN (`SkyPatchCNN`, `63,043` params, ZERO pretrained weights):** **79.5%** Accuracy | **78.1%** Macro F1 (**97.6%** recall on real galaxies!)
  - **Handcrafted OpenCV (16 morphological/radial/Hu/color descriptors) + SVM:** **75.9%** Accuracy | **74.1%** Macro F1
  - **Handcrafted OpenCV (16 descriptors) + KNN:** **67.9%** Accuracy | **65.2%** Macro F1
  - **Handcrafted OpenCV + K-Means Clustering:** Silhouette = **0.184**
- **Bespoke Observatory Streamlit UI (6 Views):** Top horizontal command-deck navigation (no generic sidebar), Live Real-Time Spectral Predictor + Spectral Radar + All-4-Model Consensus + Batch CSV upload/download, Interactive 3D PCA Universe, Feature Selection & Color-Color Diagram, and Real-Telescope Vision Lab.

---

## Project Structure

```text
astra-pr-observatory/
├── app.py                        # 6-view bespoke Observatory Streamlit dashboard
├── train_pipeline.py             # Reproducible end-to-end training script (99,927 SDSS + Real DR10 CNN)
├── generate_report.py            # Generates 3-page PDF project report (docs/ASTRA_PR_Report.pdf)
├── requirements.txt              # Python dependencies
├── README.md                     # Documentation & run instructions
├── src/
│   ├── data_pipeline.py          # SDSS DR17 cleaning, anti-leakage pruning & SpectralFeatureEngineer
│   ├── models.py                 # 4 leak-free classifiers, 5-Fold CV & Auto Model Recommender
│   ├── unsupervised.py           # K-Means Clustering (Elbow/Silhouette) + 3D PCA Cosmic Manifold
│   ├── feature_selection.py      # Mutual Information ranking & Top-K SVM benchmark
│   ├── fetch_real_sky_images.py  # Real DESI Legacy Survey DR10 telescope cutout downloader & validator
│   ├── image_pattern.py          # Custom Scratch PyTorch SkyPatchCNN + 16 OpenCV features (SVM/KNN/K-Means)
│   └── ui_components.py          # Custom Observatory theme CSS, KPI cards & Spectral Radar chart
├── data/
│   ├── sdss_clean.csv            # All 99,927 cleaned SDSS DR17 rows
│   ├── real_sky_images/          # 557 verified real DESI DR10 telescope cutouts + metadata.csv
│   └── sky_patches/              # 9 held-out real DESI DR10 test cutouts for quick dashboard testing
├── models/
│   ├── bundle.joblib             # Trained tabular & classic CV pipelines + metrics
│   ├── sky_cnn.pt                # Trained Scratch PyTorch SkyPatchCNN weights (~260 KB)
│   └── evaluation_report.json    # Complete reproducible evaluation report
└── docs/
    └── ASTRA_PR_Report.pdf       # 3-page technical project report (< 100 KB)
```

---

## How to Run Locally

```bash
# 1. Install dependencies (CPU-only PyTorch recommended for lightweight setup)
pip install -r requirements.txt

# 2. (Optional) Re-run the full training pipeline from scratch
python train_pipeline.py

# 3. Launch the interactive Observatory dashboard
streamlit run app.py
```

---

## Data Sources & Citations

1. **Sloan Digital Sky Survey (SDSS DR17 — Stellar Classification Dataset):** 100,000 raw optical spectra (`99,927` clean records retained). Source: `https://raw.githubusercontent.com/dannycab/MSU_REU_ML_course/refs/heads/main/activities/data/star_classification.csv`
2. **DESI Legacy Imaging Surveys (DR10 Cutout Service):** Real `96×96` optical RGB telescope cutouts queried by exact SDSS `(alpha/RA, delta/DEC)` sky coordinates via `https://www.legacysurvey.org/viewer/jpeg-cutout`.
