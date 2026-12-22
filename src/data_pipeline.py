"""
Data Cleaning & Anti-Leakage Module for SDSS DR17.
Owner Task: Data Cleaning & Leakage Prevention (src/data_pipeline.py).

What this file does (simply):
  1. Defines the 8 raw physical features and the 3 target classes (GALAXY, QSO, STAR).
  2. Lists the 9 telescope ID / metadata columns that MUST be dropped to prevent Data Leakage.
  3. Provides clean_and_curate_sdss() to clean raw SDSS DR17 rows step by step.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# The 8 clean physical columns from SDSS DR17
RAW_FEATURES = ["u", "g", "r", "i", "z", "redshift", "alpha", "delta"]

# The 3 celestial classes (0=GALAXY, 1=QSO, 2=STAR)
CLASS_NAMES = ["GALAXY", "QSO", "STAR"]

# 9 non-physical telescope ID / metadata columns dropped to prevent Data Leakage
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

# Readable labels & units shown in the Streamlit Live Predictor
FEATURE_METADATA = {
    "u": {"label": "u-band (Ultraviolet)", "unit": "mag", "desc": "Ultraviolet filter magnitude (355 nm)"},
    "g": {"label": "g-band (Green)", "unit": "mag", "desc": "Green optical filter magnitude (477 nm)"},
    "r": {"label": "r-band (Red)", "unit": "mag", "desc": "Red optical filter magnitude (623 nm)"},
    "i": {"label": "i-band (Near-IR)", "unit": "mag", "desc": "Near-infrared filter magnitude (762 nm)"},
    "z": {"label": "z-band (Infrared)", "unit": "mag", "desc": "Infrared filter magnitude (913 nm)"},
    "redshift": {"label": "Cosmological Redshift (z)", "unit": "z", "desc": "Spectral shift indicating cosmic distance"},
    "alpha": {"label": "Right Ascension (α)", "unit": "deg", "desc": "Celestial longitude (0–360°)"},
    "delta": {"label": "Declination (δ)", "unit": "deg", "desc": "Celestial latitude (-90° to +90°)"},
}


def clean_and_curate_sdss(raw_csv: Path, clean_csv: Path) -> tuple[pd.DataFrame, dict]:
    """
    Clean raw SDSS DR17 data in 4 simple steps:
      1) Drop 9 telescope ID columns (prevent Data Leakage)
      2) Drop duplicate rows and missing values (NaN)
      3) Remove broken sensor values (-9999 in optical bands u, g, r, i, z)
      4) Remove extreme non-physical outliers
    """
    raw = pd.read_csv(raw_csv)
    rows_raw = int(len(raw))
    nulls_raw = int(raw.isna().sum().sum())
    dups_raw = int(raw.duplicated().sum())

    # Step 1 & 2: Drop ID columns, duplicates, and missing values
    dropped_cols = [c for c in LEAKAGE_ID_COLS if c in raw.columns]
    df = raw.drop(columns=dropped_cols).drop_duplicates().dropna().copy()

    # Step 3: Remove broken -9999 sensor records
    bands = ["u", "g", "r", "i", "z"]
    broken_sensor = (df[bands] < 0).any(axis=1)
    sentinel_removed = int(broken_sensor.sum())
    df = df.loc[~broken_sensor].copy()

    # Step 4: Remove extreme non-physical outliers
    outliers = (df[bands] > 35.0).any(axis=1) | (df["redshift"] < -0.02) | (df["redshift"] > 6.5)
    outliers_removed = int(outliers.sum())
    df = df.loc[~outliers].copy()

    # Keep only valid classes and the 8 raw features + class column
    df = df[df["class"].isin(CLASS_NAMES)].reset_index(drop=True)
    df = df[RAW_FEATURES + ["class"]]

    clean_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(clean_csv, index=False)

    report = {
        "dataset_source": "Sloan Digital Sky Survey (SDSS DR17 — Stellar Classification)",
        "rows_raw": rows_raw,
        "rows_after_clean": int(len(df)),
        "rows_curated": int(len(df)),
        "nulls_raw": nulls_raw,
        "duplicates_removed": dups_raw,
        "sentinel_anomalies_removed": sentinel_removed,
        "extreme_outliers_removed": outliers_removed,
        "leakage_columns_dropped": dropped_cols,
        "raw_features": RAW_FEATURES,
        "class_distribution": {k: int(v) for k, v in df["class"].value_counts().items()},
    }
    return df, report
