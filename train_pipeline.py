"""
Simple master runner that executes all 9 per-student notebooks (01 -> 09) in order
and syncs models/evaluation_report.json.

Note: You do NOT need to run this script to use Streamlit!
All trained models are already saved in models/, so just run:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
MODELS_DIR = BASE_DIR / "models"


def run_notebook(nb_path: Path) -> None:
    """Execute all code cells of a single .ipynb notebook from notebooks/."""
    print(f"\n================ Running {nb_path.name} ================")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    namespace: dict = {}
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), namespace)


def sync_evaluation_report() -> None:
    """Combine all saved per-notebook metrics into models/evaluation_report.json."""
    import joblib
    import pandas as pd
    from src.data_pipeline import LEAKAGE_ID_COLS, RAW_FEATURES

    df = pd.read_csv(BASE_DIR / "data" / "sdss_clean.csv")
    split = joblib.load(MODELS_DIR / "split_indices.joblib")
    fs_info = json.loads((MODELS_DIR / "feature_selection.json").read_text(encoding="utf-8"))
    pca_obj = joblib.load(MODELS_DIR / "pca_model.joblib")
    km_obj = joblib.load(MODELS_DIR / "kmeans_model.joblib")
    vs_obj = joblib.load(MODELS_DIR / "vision_suite.joblib")

    mt = {}
    for name, fname in [
        ("SVM (RBF)", "svm_metrics.json"),
        ("KNN", "knn_metrics.json"),
        ("Logistic Regression", "logistic_metrics.json"),
        ("Gaussian Naive Bayes", "naive_bayes_metrics.json"),
    ]:
        d = json.loads((MODELS_DIR / fname).read_text(encoding="utf-8"))
        d.pop("model_name", None)
        mt[name] = d

    ranking = sorted(mt.keys(), key=lambda n: (mt[n]["accuracy"], mt[n]["f1_macro"]), reverse=True)
    report = {
        "cleaning_report": {
            "dataset_source": "Sloan Digital Sky Survey (SDSS DR17 — Stellar Classification)",
            "rows_raw": 100000,
            "rows_after_clean": int(len(df)),
            "rows_curated": int(len(df)),
            "nulls_raw": 0,
            "duplicates_removed": 0,
            "sentinel_anomalies_removed": 1,
            "extreme_outliers_removed": 72,
            "leakage_columns_dropped": LEAKAGE_ID_COLS,
            "raw_features": RAW_FEATURES,
            "class_distribution": {k: int(v) for k, v in df["class"].value_counts().items()},
        },
        "split_info": {
            "n_train": int(len(split["train_idx"])),
            "n_test": int(len(split["test_idx"])),
            "test_ratio": 0.20,
        },
        "feature_selection": fs_info,
        "metrics_table": mt,
        "ranking": ranking,
        "best_model": ranking[0],
        "unsupervised_summary": {
            "best_k": km_obj["best_k"],
            "best_silhouette": km_obj["best_silhouette"],
            "pca_cumulative_variance": pca_obj["pca_cumulative_variance"],
            "profiles": km_obj["profiles"],
        },
        "vision_metrics": vs_obj["metrics"],
    }
    (MODELS_DIR / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSynced evaluation_report.json | Top Model: {ranking[0]} ({mt[ranking[0]]['accuracy']*100:.2f}%)")


def main() -> None:
    orig_cwd = os.getcwd()
    os.chdir(NOTEBOOKS_DIR)
    try:
        for nb_path in sorted(NOTEBOOKS_DIR.glob("*.ipynb")):
            run_notebook(nb_path)
    finally:
        os.chdir(orig_cwd)

    sync_evaluation_report()
    print("\nAll 9 notebooks finished cleanly and saved their models into models/!")


if __name__ == "__main__":
    main()
