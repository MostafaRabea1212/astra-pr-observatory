# ✦ ASTRA-PR — Deep-Space Celestial Pattern Recognition Observatory

**Course:** Pattern Recognition (`PR-2026`)  
**Datasets:**
1. **Photometric Spectroscopy (Tabular):** ALL **99,927** cleaned astronomical spectra from the **Sloan Digital Sky Survey (SDSS DR17)** (`GALAXY`, `QSO`, `STAR`).
2. **Real-Telescope Imagery:** **557** verified real `96×96` RGB telescope cutouts from **DESI Legacy Imaging Surveys (DR10)** matched to SDSS DR17 `(alpha/RA, delta/DEC)` sky coordinates.

---

## Clean & Simple Architecture (Zero Pretrained Models)

- **Zero Data Leakage:** Drops 9 non-physical telescope ID columns (`obj_ID`, `run_ID`, `rerun_ID`, `cam_col`, `field_ID`, `spec_obj_ID`, `plate`, `MJD`, `fiber_ID`), removes `1` broken `-9999` sensor record and `72` extreme outliers, and applies a strict **80/20 Stratified Split** (`79,941` train / `19,986` test) saved once in `data/split.joblib`.
- **Feature Selection (`02_Feature_Selection.ipynb`):** Mutual Information ranks all 8 raw features strictly on `X_train` and selects the **Top-6 physical features** (`redshift, z, g, i, u, r`), removing sky-position noise (`alpha, delta`).
- **3D PCA (`03_PCA.ipynb`):** Standardizes the 6 selected features and projects them to 3 Principal Components capturing **97.8%** of total variance (`models/pca.joblib`).
- **4 Supervised Classifiers + 5-Fold Stratified CV:**
  - **SVM (RBF, `C=15, gamma=0.1`)**: **96.85%** Accuracy | **96.34%** Macro F1 | **96.55%** 5-Fold CV (`models/svm.joblib`)
  - **KNN (`k=5, manhattan, distance`)**: **96.30%** Accuracy | **95.84%** Macro F1 | **95.74%** 5-Fold CV (`models/knn.joblib`)
  - **Logistic Regression (`C=2.0`)**: **95.60%** Accuracy | **94.87%** Macro F1 | **95.02%** 5-Fold CV (`models/logreg.joblib`)
  - **Gaussian Naive Bayes**: **92.30%** Accuracy | **91.39%** Macro F1 | **91.38%** 5-Fold CV (`models/nb.joblib`)
- **K-Means Clustering (`08_KMeans_Clustering.ipynb`):** Evaluates `k = 2..8` (Elbow & Silhouette) on 3D PCA space — achieves **Silhouette = 0.459** at `k = 3` (`models/kmeans.joblib`).
- **Real-Telescope 3-Layer Scratch CNN (`09_Vision_Scratch_CNN.ipynb`):** Pure PyTorch `nn.Sequential` 3-layer CNN trained from scratch on 557 real DESI DR10 cutouts — **67.0%** Accuracy | **66.0%** Macro F1 (`models/cnn.pt`).

---

## Project Structure & 10-Member Task Distribution

| # | File | Role | Saved Artifact |
|:-:|---|---|---|
| 1 | `notebooks/01_Data_Cleaning_and_Split.ipynb` | Data Loading & 80/20 Split | `data/split.joblib` |
| 2 | `src/data_pipeline.py` | Data Cleaning & Anti-Leakage | — |
| 3 | `notebooks/02_Feature_Selection.ipynb` | Mutual Information (Top-6) | — |
| 4 | `notebooks/03_PCA.ipynb` | 3D PCA (97.8% Variance) | `models/pca.joblib` |
| 5 | `notebooks/04_SVM_Classifier.ipynb` | SVM (RBF) + 5-Fold CV | `models/svm.joblib` |
| 6 | `notebooks/05_KNN_Classifier.ipynb` | KNN + 5-Fold CV | `models/knn.joblib` |
| 7 | `notebooks/06_Logistic_Regression.ipynb` | Logistic Regression + 5-Fold CV | `models/logreg.joblib` |
| 8 | `notebooks/07_Gaussian_Naive_Bayes.ipynb` | Naive Bayes + 5-Fold CV | `models/nb.joblib` |
| 9 | `notebooks/08_KMeans_Clustering.ipynb` | K-Means (Elbow & Silhouette) | `models/kmeans.joblib` |
| 10 | `notebooks/09_Vision_Scratch_CNN.ipynb` | 3-Layer Scratch PyTorch CNN | `models/cnn.pt` |

- `models/` contains **only the 7 pure saved model files** (no extra JSONs).
- `app.py` & `src/ui_components.py` load the 7 saved models directly with zero retraining.

---

## How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
