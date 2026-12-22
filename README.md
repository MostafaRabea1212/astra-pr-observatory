# ✦ ASTRA-PR — Deep-Space Celestial Pattern Recognition Observatory

**Course:** Pattern Recognition (`PR-2026`)  
**Datasets:**
1. **Photometric Spectroscopy (Tabular):** ALL **99,927** cleaned astronomical spectra from the **Sloan Digital Sky Survey (SDSS DR17)** (`GALAXY`, `QSO`, `STAR`).
2. **Real-Telescope Imagery:** **557** verified real `96×96` RGB telescope cutouts from **DESI Legacy Imaging Surveys (DR10)** matched to SDSS DR17 `(alpha/RA, delta/DEC)` sky coordinates.

---

## Key Highlights (Clean, Simple & 100% Trained From Scratch)

- **Zero Data Leakage:** Drops 9 non-physical telescope ID columns (`obj_ID`, `run_ID`, `rerun_ID`, `cam_col`, `field_ID`, `spec_obj_ID`, `plate`, `MJD`, `fiber_ID`), removes `1` broken `-9999` sensor row and `72` extreme outliers, then applies a strict **80/20 Stratified Split** (`79,941` train / `19,986` test) **before** any Feature Selection, Scaling, PCA, Clustering, or Classification.
- **Feature Selection Before Training (`02_Feature_Selection.ipynb`):** Mutual Information ranks all 8 raw features strictly on `X_train` and selects the **Top-6 physical features** (`redshift, z, g, i, u, r`), dropping sky-coordinate noise (`alpha, delta`).
- **3D PCA (`03_PCA.ipynb`):** Compresses the 6 standardized physical features into 3 Principal Components capturing **97.8%** of total variance.
- **4 Supervised Classifiers + 5-Fold Stratified CV (Top-6 Features):**
  - **SVM (RBF, `C=15.0, gamma=0.1`)**: **96.85%** Accuracy | **96.34%** Macro F1 | **96.54% ± 0.17%** 5-Fold CV
  - **KNN (`k=5, manhattan, distance`)**: **96.30%** Accuracy | **95.84%** Macro F1 | **95.76% ± 0.15%** 5-Fold CV
  - **Logistic Regression (`C=2.0`)**: **95.60%** Accuracy | **94.87%** Macro F1 | **95.02% ± 0.23%** 5-Fold CV
  - **Gaussian Naive Bayes**: **92.30%** Accuracy | **91.39%** Macro F1 | **91.40% ± 0.30%** 5-Fold CV
- **K-Means Clustering (`08_KMeans_Clustering.ipynb`):** Sweeps `k = 2..8` (Elbow & Silhouette) on 3D PCA space — achieves **Silhouette = 0.458** at `k = 3`.
- **Real-Telescope Vision (`09_Vision_Scratch_CNN.ipynb` — Zero Pretrained Models):**
  - **Textbook 3-Layer Scratch PyTorch CNN (`SkyPatchCNN`, `285,987` params):** **68.8%** Test Accuracy | **65.6%** Macro F1 (**92.7%** recall on real galaxies!)
  - **Raw-Pixel Image K-Means (`k=3` on `32×32` normalized pixels):** **Silhouette = 0.416**

---

## Project Structure & Team Task Distribution (10 Members)

| # | File | Stage / Algorithm |
|:-:|---|---|
| 1 | `notebooks/01_Data_Cleaning_and_Split.ipynb` | Data Loading & 80/20 Stratified Split |
| 2 | `src/data_pipeline.py` | Data Cleaning & Anti-Leakage Pruning |
| 3 | `notebooks/02_Feature_Selection.ipynb` | Mutual Information Feature Selection (Top-6) |
| 4 | `notebooks/03_PCA.ipynb` | 3D PCA Dimensionality Reduction (97.8% var) |
| 5 | `notebooks/04_SVM_Classifier.ipynb` | SVM (RBF) + 5-Fold CV |
| 6 | `notebooks/05_KNN_Classifier.ipynb` | KNN (Manhattan) + 5-Fold CV |
| 7 | `notebooks/06_Logistic_Regression.ipynb` | Logistic Regression + 5-Fold CV |
| 8 | `notebooks/07_Gaussian_Naive_Bayes.ipynb` | Gaussian Naive Bayes + 5-Fold CV |
| 9 | `notebooks/08_KMeans_Clustering.ipynb` | K-Means Clustering (Elbow & Silhouette) |
| 10 | `notebooks/09_Vision_Scratch_CNN.ipynb` | 3-Layer Scratch PyTorch CNN + Image K-Means |

Supporting files:
- `app.py` & `src/ui_components.py` — 6-view Observatory Streamlit dashboard (loads all saved models from `models/` with zero retraining)
- `src/cnn_model.py` — Simple `SkyPatchCNN` class & inference helpers for Streamlit
- `train_pipeline.py` — Runs notebooks `01..09` sequentially
- `docs/ASTRA_PR_Report.pdf` — 3-page technical project report

---

## How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the interactive Observatory dashboard (uses pre-saved models in models/)
streamlit run app.py

# 3. (Optional) Re-run all 9 notebooks from scratch
python train_pipeline.py
```
