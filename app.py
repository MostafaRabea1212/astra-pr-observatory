"""
ASTRA-PR — Deep-Space Celestial Pattern Recognition Observatory (Streamlit)
Course: Pattern Recognition (PR-2026)

Bespoke top-navigation observatory dashboard combining:
  - 4 Leak-Free Classifiers (SVM, KNN, Logistic Regression, Gaussian Naive Bayes)
  - Automatic Model Recommendation Engine
  - Live Real-Time Spectral Prediction + Spectral Radar + Batch CSV Prediction
  - K-Means Clustering + 3D PCA Universe Map
  - Mutual Information Feature Selection & Astrophysical Color-Color Diagram
  - Handcrafted Computer Vision Sky-Patch Pattern Lab (Zero Pretrained Models)
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.data_pipeline import CLASS_NAMES, FEATURE_METADATA, RAW_FEATURES
from src.image_pattern import (
    IMAGE_CLASSES,
    IMAGE_FEATURE_NAMES,
    extract_sky_patch_features,
    load_cnn_checkpoint,
    predict_cnn,
)
from src.ui_components import (
    CLASS_COLORS,
    inject_observatory_theme,
    plot_spectral_radar,
    render_kpi_card,
    render_top_banner,
    style_plotly,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
SKY_PATCHES_DIR = DATA_DIR / "sky_patches"

st.set_page_config(
    page_title="ASTRA-PR | Celestial Pattern Recognition Observatory",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Loading Saved Models (NO retraining happens when you open Streamlit!)
# Every algorithm was trained & saved once in notebooks/01..08 -> models/
# ---------------------------------------------------------------------------
@st.cache_resource
def load_bundle():
    """Load all individually saved models & metrics from models/ (instant startup, zero retraining)."""
    rep = json.loads((MODELS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))

    # Step 1: Load each saved tabular classifier (.joblib) and its metrics (.json)
    model_files = [
        ("SVM (RBF)", "svm_model.joblib", "svm_metrics.json"),
        ("KNN", "knn_model.joblib", "knn_metrics.json"),
        ("Logistic Regression", "logistic_model.joblib", "logistic_metrics.json"),
        ("Gaussian Naive Bayes", "naive_bayes_model.joblib", "naive_bayes_metrics.json"),
    ]
    classifiers = {}
    metrics_table = {}
    for name, model_filename, metrics_filename in model_files:
        classifiers[name] = joblib.load(MODELS_DIR / model_filename)
        metrics_path = MODELS_DIR / metrics_filename
        if metrics_path.exists():
            metrics_table[name] = json.loads(metrics_path.read_text(encoding="utf-8"))
        else:
            metrics_table[name] = rep["metrics_table"][name]

    # Step 2: Automatic Model Recommender (50% CV F1 + 35% Accuracy + 15% Speed)
    max_latency = max(m["latency_ms_per_sample"] for m in metrics_table.values()) or 1.0
    ranked_models = []
    for name, m in metrics_table.items():
        speed_score = max(0.0, 1.0 - (m["latency_ms_per_sample"] / (max_latency * 1.15)))
        composite = 0.50 * m["cv_f1_mean"] + 0.35 * m["accuracy"] + 0.15 * speed_score
        m["composite_score"] = round(float(composite), 4)
        ranked_models.append((name, composite, m))
    ranked_models.sort(key=lambda item: item[1], reverse=True)

    best_name, best_score, best_m = ranked_models[0]
    recommendation = {
        "recommended_model": best_name,
        "composite_score": round(float(best_score), 4),
        "reason": (
            f"{best_name} achieved the highest composite score ({best_score:.3f}), combining "
            f"5-Fold CV Macro-F1 ({best_m['cv_f1_mean']*100:.2f}% ± {best_m['cv_f1_std']*100:.2f}%), "
            f"Test Accuracy ({best_m['accuracy']*100:.2f}%), and fast inference "
            f"({best_m['latency_ms_per_sample']:.4f} ms/object)."
        ),
        "ranking": [item[0] for item in ranked_models],
    }

    # Step 3: Load saved PCA (Notebook 02) & K-Means (Notebook 07)
    unsupervised = {
        **joblib.load(MODELS_DIR / "kmeans_model.joblib"),
        **joblib.load(MODELS_DIR / "pca_model.joblib"),
    }

    # Step 4: Load saved Top-8 Mutual Information Feature Selection (Notebook 02)
    fs_path = MODELS_DIR / "feature_selection.json"
    feature_selection = (
        json.loads(fs_path.read_text(encoding="utf-8"))
        if fs_path.exists()
        else rep["feature_selection"]
    )

    # Step 5: Load saved Real-Telescope Vision models (Notebook 08)
    image_suite = joblib.load(MODELS_DIR / "vision_classic_models.joblib")

    return {
        "class_names": CLASS_NAMES,
        "raw_features": RAW_FEATURES,
        "cleaning_report": rep["cleaning_report"],
        "split_info": rep["split_info"],
        "classifiers": classifiers,
        "metrics_table": metrics_table,
        "recommendation": recommendation,
        "unsupervised": unsupervised,
        "feature_selection": feature_selection,
        "image_suite": image_suite,
    }


@st.cache_resource
def load_vision_cnn(weights_filename: str):
    return load_cnn_checkpoint(MODELS_DIR / weights_filename)


@st.cache_data
def load_clean_df():
    return pd.read_csv(DATA_DIR / "sdss_clean.csv")


NAV_TABS = [
    ("overview", "🛰️ Overview"),
    ("arena", "⚖️ Model Arena"),
    ("predict", "🔭 Live Predictor"),
    ("cluster", "🌌 K-Means & PCA"),
    ("features", "🧬 Feature Selection"),
    ("vision", "📷 Sky-Patch Vision Lab"),
]


def render_top_nav() -> str:
    if "active_tab" not in st.session_state:
        st.session_state["active_tab"] = "overview"
    cols = st.columns(len(NAV_TABS))
    for col, (tab_id, label) in zip(cols, NAV_TABS):
        btn_type = "primary" if st.session_state["active_tab"] == tab_id else "secondary"
        if col.button(label, key=f"nav_{tab_id}", type=btn_type, width="stretch"):
            st.session_state["active_tab"] = tab_id
            st.rerun()
    st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)
    return st.session_state["active_tab"]


# ---------------------------------------------------------------------------
# View 1: Observatory Overview & Anti-Leakage Cleaning Audit
# ---------------------------------------------------------------------------
def view_overview(bundle: dict, df: pd.DataFrame) -> None:
    cl = bundle["cleaning_report"]
    rec = bundle["recommendation"]
    champ_m = bundle["metrics_table"][rec["recommended_model"]]
    unsup = bundle["unsupervised"]
    img_m = bundle["image_suite"]["metrics"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Cleaned SDSS Objects", f"{cl['rows_curated']:,}", f"Full clean data from {cl['rows_raw']:,} raw")
    with k2:
        render_kpi_card("Champion Accuracy", f"{champ_m['accuracy']*100:.2f}%", f"5-Fold CV F1: {champ_m['cv_f1_mean']*100:.2f}%")
    with k3:
        render_kpi_card("K-Means Silhouette", f"{unsup['best_silhouette']:.3f}", f"k = {unsup['best_k']} Cosmic Regimes")
    with k4:
        render_kpi_card("Vision Lab CNN", f"{img_m['cnn_accuracy']*100:.1f}%", f"Scratch PyTorch CNN ({img_m['n_samples']} real cutouts)")

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="verdict-card">
            <div class="section-tag">AUTOMATIC MODEL RECOMMENDATION ENGINE</div>
            <h3 style="margin:0.15rem 0 0.35rem 0; color:#F8FAFC;">🏆 Recommended Champion: {rec['recommended_model']}</h3>
            <p style="margin:0; color:#CBD5E1;">{rec['reason']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown('<div class="section-tag">DATA CLEANING &amp; ZERO-LEAKAGE AUDIT</div>', unsafe_allow_html=True)
        audit_df = pd.DataFrame(
            [
                {"Stage": "Raw SDSS DR17 Records", "Details": f"{cl['rows_raw']:,} rows × 18 columns"},
                {"Stage": "Leakage & ID Columns Dropped", "Details": f"{len(cl['leakage_columns_dropped'])} cols ({', '.join(cl['leakage_columns_dropped'][:5])}...)"},
                {"Stage": "Corrupted Sensor (-9999) Removed", "Details": f"{cl['sentinel_anomalies_removed']} corrupted rows removed"},
                {"Stage": "Extreme Non-Physical Outliers Removed", "Details": f"{cl['extreme_outliers_removed']} outliers removed"},
                {"Stage": "Engineered + Selected Features", "Details": "Color Indices (u−g, g−r, r−i, i−z) -> Top-8 Mutual Info selected BEFORE training"},
                {"Stage": "Stratified Split (Zero Leakage)", "Details": f"Train: {bundle['split_info']['n_train']:,} (80%) | Held-out Test: {bundle['split_info']['n_test']:,} (20%)"},
            ]
        )
        st.dataframe(audit_df, width="stretch", hide_index=True)

    with c2:
        st.markdown('<div class="section-tag">CELESTIAL CLASS DISTRIBUTION</div>', unsafe_allow_html=True)
        cls_df = pd.DataFrame(
            {"Class": list(cl["class_distribution"].keys()), "Objects": list(cl["class_distribution"].values())}
        )
        fig = px.pie(
            cls_df,
            names="Class",
            values="Objects",
            hole=0.52,
            color="Class",
            color_discrete_map=CLASS_COLORS,
            title="Curated SDSS DR17 Classes",
        )
        st.plotly_chart(style_plotly(fig, height=320), width="stretch")

    st.markdown('<div class="section-tag">CLEANED DATASET PREVIEW</div>', unsafe_allow_html=True)
    st.dataframe(df.head(12), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# View 2: Model Arena & 5-Fold Cross-Validation Comparison
# ---------------------------------------------------------------------------
def view_model_arena(bundle: dict) -> None:
    st.markdown('<div class="section-tag">MULTI-ALGORITHM BENCHMARK (4 CLASSIFIERS)</div>', unsafe_allow_html=True)
    st.subheader("⚖️ Pattern Recognition Model Arena & Cross-Validation")

    metrics_table = bundle["metrics_table"]
    rows = []
    for name in bundle["recommendation"]["ranking"]:
        m = metrics_table[name]
        rows.append(
            {
                "Model": f"🏆 {name}" if name == bundle["recommendation"]["recommended_model"] else name,
                "Accuracy (%)": round(m["accuracy"] * 100, 2),
                "Precision (%)": round(m["precision_macro"] * 100, 2),
                "Recall (%)": round(m["recall_macro"] * 100, 2),
                "Macro F1 (%)": round(m["f1_macro"] * 100, 2),
                "5-Fold CV F1 (%)": f"{m['cv_f1_mean']*100:.2f} ± {m['cv_f1_std']*100:.2f}",
                "Latency (ms/obj)": m["latency_ms_per_sample"],
                "Composite Score": m["composite_score"],
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    c1, c2 = st.columns([1.25, 1])
    with c1:
        chart_df = pd.DataFrame(
            [
                {
                    "Model": k,
                    "Test Accuracy": v["accuracy"] * 100,
                    "Macro F1": v["f1_macro"] * 100,
                    "5-Fold CV F1": v["cv_f1_mean"] * 100,
                }
                for k, v in metrics_table.items()
            ]
        ).melt(id_vars="Model", var_name="Metric", value_name="Score (%)")
        fig = px.bar(
            chart_df,
            x="Model",
            y="Score (%)",
            color="Metric",
            barmode="group",
            range_y=[75, 102],
            color_discrete_sequence=["#F59E0B", "#14B8A6", "#38BDF8"],
            title="Accuracy, Macro-F1 & 5-Fold Stratified CV Comparison",
        )
        st.plotly_chart(style_plotly(fig, height=380), width="stretch")

    with c2:
        selected = st.selectbox("Inspect Confusion Matrix & Tuned Params:", list(metrics_table.keys()))
        sm = metrics_table[selected]
        fig_cm = px.imshow(
            np.array(sm["confusion_matrix"]),
            x=CLASS_NAMES,
            y=CLASS_NAMES,
            text_auto=True,
            color_continuous_scale="YlGnBu",
            labels=dict(x="Predicted", y="Actual", color="Count"),
            title=f"Confusion Matrix — {selected}",
        )
        st.plotly_chart(style_plotly(fig_cm, height=320), width="stretch")
        st.caption(f"**Hyperparameters:** `{sm['best_params']}`")


# ---------------------------------------------------------------------------
# View 3: Live Real-Time Spectral Predictor + Batch CSV Prediction
# ---------------------------------------------------------------------------
def view_live_predictor(bundle: dict, df: pd.DataFrame) -> None:
    st.markdown('<div class="section-tag">REAL-TIME CLASSIFICATION • CLUSTERING • BATCH CSV</div>', unsafe_allow_html=True)
    st.subheader("🔭 Live Celestial Spectral Classifier & Clustering Console")

    champ_name = bundle["recommendation"]["recommended_model"]
    model_names = bundle["recommendation"]["ranking"]

    top_c1, top_c2, top_c3, top_c4 = st.columns([2, 1, 1, 1])
    chosen_model_name = top_c1.selectbox("Active Classifier", model_names, index=model_names.index(champ_name))
    if top_c2.button("🎲 Sample GALAXY", width="stretch"):
        row = df[df["class"] == "GALAXY"].sample(1).iloc[0]
        for col in RAW_FEATURES:
            st.session_state[f"pred_{col}"] = float(row[col])
        st.session_state["pred_true"] = "GALAXY"
    if top_c3.button("🎲 Sample QSO", width="stretch"):
        row = df[df["class"] == "QSO"].sample(1).iloc[0]
        for col in RAW_FEATURES:
            st.session_state[f"pred_{col}"] = float(row[col])
        st.session_state["pred_true"] = "QSO"
    if top_c4.button("🎲 Sample STAR", width="stretch"):
        row = df[df["class"] == "STAR"].sample(1).iloc[0]
        for col in RAW_FEATURES:
            st.session_state[f"pred_{col}"] = float(row[col])
        st.session_state["pred_true"] = "STAR"

    inp_cols = st.columns(4)
    user_vals: dict[str, float] = {}
    for idx, col in enumerate(RAW_FEATURES):
        meta = FEATURE_METADATA[col]
        key = f"pred_{col}"
        if key not in st.session_state:
            st.session_state[key] = round(float(df[col].median()), 4)
        with inp_cols[idx % 4]:
            user_vals[col] = st.number_input(
                f"{meta['label']} ({meta['unit']})",
                step=0.05 if col == "redshift" else 0.5,
                format="%.4f",
                help=meta["desc"],
                key=key,
            )

    input_df = pd.DataFrame([user_vals])[RAW_FEATURES]
    model = bundle["classifiers"][chosen_model_name]
    probs = model.predict_proba(input_df)[0]
    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])

    unsup = bundle["unsupervised"]
    pred_cluster = int(unsup["kmeans_pipe"].predict(input_df)[0])
    cluster_info = unsup["profiles"][pred_cluster]

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    res_l, res_r = st.columns([1.2, 1])
    with res_l:
        true_tag = f" | Loaded Ground Truth: <b>{st.session_state['pred_true']}</b>" if "pred_true" in st.session_state else ""
        st.markdown(
            f"""
            <div class="verdict-card">
                <div class="section-tag">LIVE RECOGNITION VERDICT ({chosen_model_name})</div>
                <h2 style="margin:0.15rem 0; color:{CLASS_COLORS[pred_class]};">✦ {pred_class} &nbsp;—&nbsp; {confidence*100:.2f}% Confidence</h2>
                <p style="margin:0.2rem 0 0 0; color:#CBD5E1;">
                    <b>K-Means Spectral Regime:</b> Cluster {pred_cluster} — {cluster_info['name']}{true_tag}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        prob_df = pd.DataFrame({"Class": CLASS_NAMES, "Probability (%)": probs * 100.0})
        fig_p = px.bar(
            prob_df,
            x="Class",
            y="Probability (%)",
            color="Class",
            color_discrete_map=CLASS_COLORS,
            text_auto=".1f",
            range_y=[0, 108],
            title="Class Posterior Probabilities",
        )
        fig_p.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(fig_p, height=270), width="stretch")

        # Cross-model consensus across all 4 classifiers
        consensus = []
        for m_name in model_names:
            m_probs = bundle["classifiers"][m_name].predict_proba(input_df)[0]
            m_idx = int(np.argmax(m_probs))
            consensus.append(
                {
                    "Classifier": m_name,
                    "Prediction": CLASS_NAMES[m_idx],
                    "Confidence (%)": round(float(m_probs[m_idx]) * 100, 2),
                }
            )
        st.markdown('<div class="section-tag">ALL 4 CLASSIFIERS CONSENSUS</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(consensus), width="stretch", hide_index=True)

    with res_r:
        class_means = df.groupby("class")[["u", "g", "r", "i", "z"]].mean()
        st.plotly_chart(plot_spectral_radar(user_vals, class_means), width="stretch")

        # Show derived astrophysical color indices computed inside the Pipeline
        derived_df = pd.DataFrame(
            [
                {"Color Index": "u − g", "Value": round(user_vals["u"] - user_vals["g"], 4)},
                {"Color Index": "g − r", "Value": round(user_vals["g"] - user_vals["r"], 4)},
                {"Color Index": "r − i", "Value": round(user_vals["r"] - user_vals["i"], 4)},
                {"Color Index": "i − z", "Value": round(user_vals["i"] - user_vals["z"], 4)},
            ]
        )
        st.markdown('<div class="section-tag">ENGINEERED COLOR INDICES (PIPELINE)</div>', unsafe_allow_html=True)
        st.dataframe(derived_df, width="stretch", hide_index=True)

    with st.expander("📂 Batch Celestial Classification & Clustering (Upload CSV)"):
        st.caption(f"Upload a CSV containing the 8 physical columns: `{', '.join(RAW_FEATURES)}`")
        up_csv = st.file_uploader("Upload SDSS-format CSV", type=["csv"], key="batch_sdss_csv")
        if up_csv is not None:
            bdf = pd.read_csv(up_csv)
            missing = [c for c in RAW_FEATURES if c not in bdf.columns]
            if missing:
                st.error(f"Missing required columns: {missing}")
            else:
                b_in = bdf[RAW_FEATURES]
                b_preds = model.predict(b_in)
                b_probs = model.predict_proba(b_in).max(axis=1)
                b_clust = unsup["kmeans_pipe"].predict(b_in)
                out = bdf.copy()
                out["Predicted_Class"] = [CLASS_NAMES[i] for i in b_preds]
                out["Confidence"] = np.round(b_probs, 4)
                out["KMeans_Cluster"] = b_clust
                st.dataframe(out.head(25), width="stretch")
                st.download_button(
                    "⬇️ Download Batch Predictions CSV",
                    data=out.to_csv(index=False).encode("utf-8"),
                    file_name="astra_pr_batch_predictions.csv",
                    mime="text/csv",
                )


# ---------------------------------------------------------------------------
# View 4: K-Means Clustering & 3D PCA Universe Map
# ---------------------------------------------------------------------------
def view_clustering_pca(bundle: dict, df: pd.DataFrame) -> None:
    st.markdown('<div class="section-tag">UNSUPERVISED LEARNING • K-MEANS • DIMENSIONALITY REDUCTION</div>', unsafe_allow_html=True)
    st.subheader("🌌 K-Means Clustering & 3D PCA Cosmic Manifold")

    unsup = bundle["unsupervised"]
    idx = unsup["sample_viz_indices"]
    coords = unsup["coords_3d_full"][idx]
    clusters = unsup["cluster_labels_full"][idx]
    true_cls = df["class"].iloc[idx].values

    viz_df = pd.DataFrame(
        {
            "PC1": coords[:, 0],
            "PC2": coords[:, 1],
            "PC3": coords[:, 2],
            "K-Means Cluster": [f"C{c}: {unsup['profiles'][int(c)]['name']}" for c in clusters],
            "True Class": true_cls,
            "redshift": df["redshift"].iloc[idx].values,
        }
    )

    color_mode = st.radio(
        "Color 3D PCA Universe By:",
        ["K-Means Cluster", "True Class"],
        horizontal=True,
    )
    color_map = CLASS_COLORS if color_mode == "True Class" else None
    fig3d = px.scatter_3d(
        viz_df,
        x="PC1",
        y="PC2",
        z="PC3",
        color=color_mode,
        color_discrete_map=color_map,
        hover_data=["redshift", "True Class"],
        opacity=0.72,
        title=f"Interactive 3D PCA Cosmic Manifold ({unsup['pca_cumulative_variance'][2]*100:.1f}% variance in 3 PCs)",
    )
    fig3d.update_traces(marker=dict(size=3))
    st.plotly_chart(style_plotly(fig3d, height=500), width="stretch")

    st.markdown('<div class="section-tag">DISCOVERED K-MEANS COSMIC REGIMES (K = 3)</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame.from_dict(unsup["profiles"], orient="index"), width="stretch")

    c1, c2, c3 = st.columns(3)
    with c1:
        fig_e = px.line(
            x=unsup["k_range"],
            y=unsup["inertias"],
            markers=True,
            labels={"x": "K (Clusters)", "y": "Inertia (WCSS)"},
            title="Elbow Curve (K-Means)",
        )
        fig_e.update_traces(line_color="#F59E0B")
        st.plotly_chart(style_plotly(fig_e, height=300), width="stretch")
    with c2:
        fig_s = px.line(
            x=unsup["k_range"],
            y=unsup["silhouettes"],
            markers=True,
            labels={"x": "K (Clusters)", "y": "Silhouette Score"},
            title="Silhouette Score vs K",
        )
        fig_s.update_traces(line_color="#14B8A6")
        st.plotly_chart(style_plotly(fig_s, height=300), width="stretch")
    with c3:
        pcs = [f"PC{i+1}" for i in range(len(unsup["pca_explained_variance"]))]
        fig_scree = go.Figure()
        fig_scree.add_trace(
            go.Bar(x=pcs, y=[v * 100 for v in unsup["pca_explained_variance"]], name="Individual %", marker_color="#38BDF8")
        )
        fig_scree.add_trace(
            go.Scatter(x=pcs, y=[v * 100 for v in unsup["pca_cumulative_variance"]], name="Cumulative %", mode="lines+markers", line=dict(color="#F59E0B", width=2.5))
        )
        fig_scree.update_layout(title="PCA Explained Variance (Scree)", yaxis_title="Variance (%)")
        st.plotly_chart(style_plotly(fig_scree, height=300), width="stretch")


# ---------------------------------------------------------------------------
# View 5: Feature Selection (Mutual Information & SelectKBest)
# ---------------------------------------------------------------------------
def view_feature_selection(bundle: dict, df: pd.DataFrame) -> None:
    st.markdown('<div class="section-tag">FEATURE SELECTION • MUTUAL INFORMATION • ASTROPHYSICS</div>', unsafe_allow_html=True)
    st.subheader("🧬 Feature Selection (Mutual Information & SelectKBest)")

    fs = bundle["feature_selection"]
    c1, c2 = st.columns(2)
    with c1:
        mi_df = pd.DataFrame(fs["mutual_info_ranking"])
        fig_mi = px.bar(
            mi_df,
            x="mutual_info",
            y="feature",
            orientation="h",
            color="mutual_info",
            color_continuous_scale="Tealgrn",
            text_auto=".3f",
            title="Mutual Information Ranking (All 12 Raw + Engineered Features)",
        )
        fig_mi.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
        st.plotly_chart(style_plotly(fig_mi, height=400), width="stretch")

    with c2:
        fs_df = pd.DataFrame(fs["feature_selection_curve"])
        fig_fs = px.line(
            fs_df,
            x="k_features",
            y="test_f1_macro",
            markers=True,
            title="SelectKBest Impact: SVM Macro-F1 vs Number of Selected Features",
            labels={"k_features": "Top-K Selected Features", "test_f1_macro": "Held-Out Macro F1"},
        )
        fig_fs.update_traces(line_color="#F59E0B", line_width=3)
        st.plotly_chart(style_plotly(fig_fs, height=400), width="stretch")

    samp = df.sample(min(2400, len(df)), random_state=42).copy()
    samp["u_g"] = samp["u"] - samp["g"]
    samp["g_r"] = samp["g"] - samp["r"]
    fig_cc = px.scatter(
        samp,
        x="u_g",
        y="g_r",
        color="class",
        color_discrete_map=CLASS_COLORS,
        opacity=0.65,
        title="Astrophysical Color-Color Diagram (Engineered u−g vs g−r Separation)",
        labels={"u_g": "u − g Color Index", "g_r": "g − r Color Index"},
    )
    st.plotly_chart(style_plotly(fig_cc, height=360), width="stretch")


# ---------------------------------------------------------------------------
# View 6: Real-Telescope Computer Vision Lab (Scratch PyTorch CNN + Classic CV)
# ---------------------------------------------------------------------------
def view_vision_lab(bundle: dict) -> None:
    st.markdown('<div class="section-tag">REAL DESI DR10 TELESCOPE CUTOUTS • SCRATCH PYTORCH CNN + CLASSIC CV</div>', unsafe_allow_html=True)
    st.subheader("📷 Real-Telescope Vision Lab (Scratch CNN vs SVM / KNN / K-Means)")
    img_suite = bundle["image_suite"]
    im = img_suite["metrics"]
    st.caption(
        f"Trained 100% from scratch (ZERO pretrained weights) on {im['n_samples']} REAL DESI Legacy Survey DR10 "
        f"telescope cutouts matched to SDSS DR17 (RA, DEC) coordinates — comparing a custom PyTorch SkyPatchCNN "
        f"({im['cnn_params']:,} params) against 16 handcrafted OpenCV descriptors with SVM, KNN & K-Means."
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Scratch PyTorch CNN", f"{im['cnn_accuracy']*100:.1f}%", f"Macro F1: {im['cnn_f1']*100:.1f}% | {im['cnn_params']:,} params")
    with k2:
        render_kpi_card("Handcrafted SVM", f"{im['svm_accuracy']*100:.1f}%", f"Macro F1: {im['svm_f1']*100:.1f}% (16 OpenCV feats)")
    with k3:
        render_kpi_card("Handcrafted KNN", f"{im['knn_accuracy']*100:.1f}%", f"Macro F1: {im['knn_f1']*100:.1f}% (16 OpenCV feats)")
    with k4:
        render_kpi_card("Visual K-Means Sil.", f"{im['kmeans_silhouette']:.3f}", "3 Unsupervised Morphology Clusters")

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    t_up, t_gal = st.tabs(["📤 Upload Telescope / Sky Image", "🗂️ Real DESI DR10 Test Cutouts"])

    pil_img, true_lbl, coord_note = None, None, ""
    with t_up:
        up = st.file_uploader("Upload a telescope / celestial cutout image (.png, .jpg)", type=["png", "jpg", "jpeg"], key="sky_up")
        if up is not None:
            pil_img = Image.open(up)

    with t_gal:
        gallery = img_suite["gallery"]
        pick = st.selectbox(
            "Select an unseen held-out real DESI DR10 telescope cutout:",
            range(len(gallery)),
            format_func=lambda i: (
                f"{gallery[i]['file']} (True: {gallery[i]['true_label']} | "
                f"RA={gallery[i].get('alpha', 0):.2f}°, DEC={gallery[i].get('delta', 0):.2f}°)"
            ),
        )
        sample_file = SKY_PATCHES_DIR / gallery[pick]["file"]
        if sample_file.exists():
            st.download_button("⬇️ Download real cutout", sample_file.read_bytes(), file_name=gallery[pick]["file"])
            if pil_img is None:
                pil_img = Image.open(sample_file)
                true_lbl = gallery[pick]["true_label"]
                coord_note = (
                    f"RA={gallery[pick].get('alpha', 0):.4f}°, "
                    f"DEC={gallery[pick].get('delta', 0):.4f}°, "
                    f"z={gallery[pick].get('redshift', 0):.4f}"
                )

    if pil_img is not None:
        cnn_model, cnn_mean, cnn_std = load_vision_cnn(img_suite["cnn_weights_file"])
        cnn_pred, cnn_probs = predict_cnn(pil_img, cnn_model, cnn_mean, cnn_std)

        vec, feats = extract_sky_patch_features(pil_img)
        svm_probs = img_suite["svm_model"].predict_proba(vec)[0]
        svm_pred = img_suite["classes"][int(np.argmax(svm_probs))]
        knn_pred = img_suite["classes"][int(img_suite["knn_model"].predict(vec)[0])]
        km_cid = int(img_suite["kmeans_model"].predict(vec)[0])
        km_name = img_suite["cluster_names"][km_cid]

        c1, c2, c3 = st.columns([0.9, 1.15, 1.25])
        with c1:
            cap = f"Real DESI DR10 Cutout ({coord_note})" if coord_note else "Uploaded Sky Image (96×96 → 240×240)"
            st.image(pil_img.resize((240, 240)), caption=cap, width="stretch")
        with c2:
            st.markdown(
                f"""
                <div class="verdict-card">
                    <div class="section-tag">SCRATCH CNN &amp; PATTERN RECOGNITION OUTPUT</div>
                    <h3 style="margin:0.15rem 0; color:{CLASS_COLORS[cnn_pred]};">PyTorch CNN: {cnn_pred} ({max(cnn_probs)*100:.1f}%)</h3>
                    <p style="margin:0.2rem 0; color:#CBD5E1;"><b>Handcrafted SVM:</b> {svm_pred} ({max(svm_probs)*100:.1f}%)</p>
                    <p style="margin:0.2rem 0; color:#CBD5E1;"><b>Handcrafted KNN:</b> {knn_pred}</p>
                    <p style="margin:0.2rem 0; color:#CBD5E1;"><b>K-Means Cluster:</b> {km_name}</p>
                    {"<p style='margin:0.2rem 0; color:#14B8A6;'><b>Ground Truth (SDSS):</b> " + true_lbl + "</p>" if true_lbl else ""}
                </div>
                """,
                unsafe_allow_html=True,
            )
            prob_df = pd.DataFrame(
                {
                    "Class": img_suite["classes"],
                    "Scratch CNN (%)": cnn_probs * 100.0,
                    "Handcrafted SVM (%)": svm_probs * 100.0,
                }
            ).melt(id_vars="Class", var_name="Model", value_name="Probability (%)")
            fig = px.bar(
                prob_df,
                x="Class",
                y="Probability (%)",
                color="Model",
                barmode="group",
                text_auto=".1f",
                range_y=[0, 108],
                color_discrete_sequence=["#F59E0B", "#14B8A6"],
                title="Posterior Probabilities (Scratch CNN vs SVM)",
            )
            st.plotly_chart(style_plotly(fig, height=235), width="stretch")

        with c3:
            feat_df = pd.DataFrame(
                {"Extracted OpenCV Descriptor": IMAGE_FEATURE_NAMES, "Measured Value": [feats[k] for k in IMAGE_FEATURE_NAMES]}
            )
            st.markdown('<div class="section-tag">16 HANDCRAFTED VISUAL FEATURES EXTRACTED</div>', unsafe_allow_html=True)
            st.dataframe(feat_df, width="stretch", hide_index=True, height=340)

    with st.expander("📊 Real-Telescope Vision Benchmark: Scratch CNN vs Classic CV (SVM / KNN)", expanded=True):
        bc1, bc2, bc3 = st.columns([1.1, 1.1, 0.95])
        with bc1:
            cmp_df = pd.DataFrame(
                [
                    {"Model": "Scratch PyTorch CNN", "Accuracy (%)": im["cnn_accuracy"] * 100, "Macro F1 (%)": im["cnn_f1"] * 100},
                    {"Model": "Handcrafted SVM", "Accuracy (%)": im["svm_accuracy"] * 100, "Macro F1 (%)": im["svm_f1"] * 100},
                    {"Model": "Handcrafted KNN", "Accuracy (%)": im["knn_accuracy"] * 100, "Macro F1 (%)": im["knn_f1"] * 100},
                ]
            ).melt(id_vars="Model", var_name="Metric", value_name="Score (%)")
            fig_cmp = px.bar(
                cmp_df,
                x="Model",
                y="Score (%)",
                color="Metric",
                barmode="group",
                text_auto=".1f",
                range_y=[0, 108],
                color_discrete_sequence=["#F59E0B", "#14B8A6"],
                title=f"Held-Out Real Cutouts Test ({im['n_test']} images)",
            )
            st.plotly_chart(style_plotly(fig_cmp, height=300), width="stretch")

        with bc2:
            hist = img_suite["cnn_history"]
            fig_h = go.Figure()
            fig_h.add_trace(go.Scatter(x=hist["epoch"], y=hist["train_loss"], name="Train Loss", line=dict(color="#38BDF8", width=2)))
            fig_h.add_trace(go.Scatter(x=hist["epoch"], y=hist["val_loss"], name="Val Loss", line=dict(color="#F59E0B", width=2)))
            fig_h.add_trace(go.Scatter(x=hist["epoch"], y=hist["val_acc"], name="Val Acc", line=dict(color="#14B8A6", width=2.5, dash="dot")))
            fig_h.update_layout(title="Scratch PyTorch CNN Learning Curve", xaxis_title="Epoch", yaxis_title="Loss / Acc")
            st.plotly_chart(style_plotly(fig_h, height=300), width="stretch")

        with bc3:
            fig_cm = px.imshow(
                np.array(im["cnn_cm"]),
                x=IMAGE_CLASSES,
                y=IMAGE_CLASSES,
                text_auto=True,
                color_continuous_scale="YlGnBu",
                labels=dict(x="Predicted", y="Actual", color="Count"),
                title="Scratch CNN Confusion Matrix",
            )
            st.plotly_chart(style_plotly(fig_cm, height=300), width="stretch")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_observatory_theme()
    bundle = load_bundle()
    df = load_clean_df()

    champ = bundle["recommendation"]["recommended_model"]
    champ_acc = bundle["metrics_table"][champ]["accuracy"]
    render_top_banner(champ, champ_acc)

    active = render_top_nav()
    if active == "overview":
        view_overview(bundle, df)
    elif active == "arena":
        view_model_arena(bundle)
    elif active == "predict":
        view_live_predictor(bundle, df)
    elif active == "cluster":
        view_clustering_pca(bundle, df)
    elif active == "features":
        view_feature_selection(bundle, df)
    elif active == "vision":
        view_vision_lab(bundle)


if __name__ == "__main__":
    main()
