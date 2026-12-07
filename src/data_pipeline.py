"""
Simple Data Cleaning & Feature Preprocessing helpers for SDSS DR17.

What this file provides:
  1. RAW_FEATURES / ENGINEERED_FEATURES / CLASS_NAMES constants
  2. SpectralFeatureEngineer: adds 4 astrophysical color differences (u-g, g-r, r-i, i-z)
  3. ColumnIndexSelector: keeps only the Top-K feature indices chosen on X_train
  4. clean_and_curate_sdss: removes ID leakage columns, -9999 sensor errors & outliers
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# The 8 clean physical input columns from SDSS DR17
RAW_FEATURES = ["u", "g", "r", "i", "z", "redshift", "alpha", "delta"]

# The 12 total features = 8 raw columns + 4 astrophysical color indices
ENGINEERED_FEATURES = RAW_FEATURES + ["u_g", "g_r", "r_i", "i_z"]

# The 3 target celestial classes (0=GALAXY, 1=QSO, 2=STAR)
CLASS_NAMES = ["GALAXY", "QSO", "STAR"]

# Non-physical telescope ID columns dropped to prevent Data Leakage
LEAKAGE_ID_COLS = [
    "obj_ID",
    "run_ID",
    "rerun_ID",
    "cam_col",
    "field_ID",
    "spec_obj_ID",
    "plate",
    "MJD",
    "fiber_ID",
]

# Human-readable labels shown in the Streamlit Live Predictor
FEATURE_METADATA = {
    "u": {"label": "u-band (Ultraviolet)", "unit": "mag", "desc": "Ultraviolet filter magnitude (355 nm)"},
    "g": {"label": "g-band (Green)", "unit": "mag", "desc": "Green optical filter magnitude (477 nm)"},
    "r": {"label": "r-band (Red)", "unit": "mag", "desc": "Red optical filter magnitude (623 nm)"},
    "i": {"label": "i-band (Near-IR)", "unit": "mag", "desc": "Near-infrared filter magnitude (762 nm)"},
    "z": {"label": "z-band (Infrared)", "unit": "mag", "desc": "Infrared filter magnitude (913 nm)"},
    "redshift": {"label": "Cosmological Redshift (z)", "unit": "z", "desc": "Spectral shift indicating cosmic distance"},
    "alpha": {"label": "Right Ascension (α)", "unit": "deg", "desc": "Celestial longitude in J2000 coordinates (0–360°)"},
    "delta": {"label": "Declination (δ)", "unit": "deg", "desc": "Celestial latitude in J2000 coordinates (-90° to +90°)"},
}


class SpectralFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Step 1 inside every sklearn Pipeline:
    Computes 4 astrophysical color indices (u-g, g-r, r-i, i-z) from the 5 optical bands.
    Because it uses simple subtraction on each row independently, it has zero Data Leakage.
    """

    def fit(self, X, y=None):
        # Nothing to learn from the data — just return self
        return self

    def transform(self, X):
        # Convert DataFrame or numpy array to float64 matrix
        if isinstance(X, pd.DataFrame):
            arr = X[RAW_FEATURES].to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)

        # Extract the 5 optical brightness bands
        u = arr[:, 0]
        g = arr[:, 1]
        r = arr[:, 2]
        i = arr[:, 3]
        z = arr[:, 4]

        # Compute the 4 color differences (removes distance effect, reveals physical color)
        u_g = (u - g).reshape(-1, 1)
        g_r = (g - r).reshape(-1, 1)
        r_i = (r - i).reshape(-1, 1)
        i_z = (i - z).reshape(-1, 1)

        # Stack the 8 raw columns + 4 new color columns -> 12 columns total
        return np.hstack([arr, u_g, g_r, r_i, i_z])

    def get_feature_names_out(self, input_features=None):
        return np.array(ENGINEERED_FEATURES)


class ColumnIndexSelector(BaseEstimator, TransformerMixin):
    """
    Step 2 inside every supervised Pipeline:
    Keeps only the Top-K feature columns selected by Mutual Information in Notebook 02.
    """

    def __init__(self, indices: list[int] | None = None):
        self.indices = indices

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        arr = np.asarray(X)
        if self.indices is None:
            return arr
        return arr[:, self.indices]


def clean_and_curate_sdss(
    raw_csv: Path,
    clean_csv: Path,
    sample_size: int | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """
    Clean raw SDSS DR17 CSV step by step:
      1) Drop 9 telescope ID / metadata columns (prevent Data Leakage)
      2) Drop duplicate rows and missing values
      3) Remove corrupted -9999 sensor rows
      4) Remove extreme non-physical outliers
      5) Save full cleaned dataset to clean_csv
    """
    raw = pd.read_csv(raw_csv)
    rows_raw = int(len(raw))
    nulls_raw = int(raw.isna().sum().sum())
    dups_raw = int(raw.duplicated().sum())

    # 1. Drop ID/metadata columns + duplicates + NaNs
    dropped_cols = [c for c in LEAKAGE_ID_COLS if c in raw.columns]
    df = raw.drop(columns=dropped_cols).drop_duplicates().dropna().copy()

    # 2. Remove SDSS -9999 broken-sensor rows
    bands = ["u", "g", "r", "i", "z"]
    broken_sensor = (df[bands] < 0).any(axis=1)
    sentinel_removed = int(broken_sensor.sum())
    df = df.loc[~broken_sensor].copy()

    # 3. Remove extreme physical outliers
    outliers = (df[bands] > 35.0).any(axis=1) | (df["redshift"] < -0.02) | (df["redshift"] > 6.5)
    outliers_removed = int(outliers.sum())
    df = df.loc[~outliers].copy()

    # 4. Keep only the 3 valid celestial classes
    df = df[df["class"].isin(CLASS_NAMES)].reset_index(drop=True)
    rows_after_clean = int(len(df))

    # Optional stratified sampling (None = keep ALL 99,927 clean rows!)
    if sample_size and len(df) > sample_size:
        from sklearn.model_selection import train_test_split

        df, _ = train_test_split(
            df,
            train_size=sample_size,
            stratify=df["class"],
            random_state=random_state,
        )
        df = df.reset_index(drop=True)

    df = df[RAW_FEATURES + ["class"]]
    clean_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(clean_csv, index=False)

    report = {
        "dataset_source": "Sloan Digital Sky Survey (SDSS DR17 — Stellar Classification)",
        "rows_raw": rows_raw,
        "rows_after_clean": rows_after_clean,
        "rows_curated": int(len(df)),
        "nulls_raw": nulls_raw,
        "duplicates_removed": dups_raw,
        "sentinel_anomalies_removed": sentinel_removed,
        "extreme_outliers_removed": outliers_removed,
        "leakage_columns_dropped": dropped_cols,
        "raw_features": RAW_FEATURES,
        "engineered_features": ENGINEERED_FEATURES,
        "class_distribution": {k: int(v) for k, v in df["class"].value_counts().items()},
    }
    return df, report
