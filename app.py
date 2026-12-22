"""
ASTRA-PR — Deep-Space Celestial Pattern Recognition Observatory (Streamlit)
Course: Pattern Recognition (PR-2026)

Loads all individually saved models from models/ with ZERO retraining on startup:
  - 4 Supervised Classifiers on Top-6 Features (SVM, KNN, Logistic Regression, Naive Bayes)
  - K-Means Clustering & 3D PCA
  - Mutual Information Feature Selection (Top-6 of 8 Raw Features)
  - Real-Telescope Vision Lab: Simple 3-Layer Scratch PyTorch CNN + Image K-Means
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

from src.cnn_model import IMAGE_CLASSES, image_to_flat_pixels, load_cnn_model, predict_cnn
from src.data_pipeline import CLASS_NAMES, FEATURE_METADATA
from src.ui_components import (
    CLASS_COLORS,
    inject_observatory_theme,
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
# Load All Saved Models (Zero Retraining!)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_bundle() -> dict:
    """Load all saved algorithm models & evaluation JSONs produced by notebooks 01..09."""
    rep = json.loads((MODELS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    fs_info = json.loads((MODELS_DIR / "feature_selection.json").read_text(encoding="utf-8"))

    model_files = [
        ("SVM (RBF)", "svm_model.joblib", "svm_metrics.json"),
        ("KNN", "knn_model.joblib", "knn_metrics.json"),
        ("Logistic Regression", "logistic_model.joblib", "logistic_metrics.json"),
        ("Gaussian Naive Bayes", "naive_bayes_model.joblib", "naive_bayes_metrics.json"),
    ]
    classifiers = {}
    metrics_table = {}
    for name, m_file, j_file in model_files:
        classifiers[name] = joblib.load(MODELS_DIR / m_file)
        metrics_table[name] = json.loads((MODELS_DIR / j_file).read_text(encoding="utf-8"))

    # Direct ranking by Held-Out Test Accuracy & Macro F1 (simple & transparent)
    ranking = sorted(
        metrics_table.keys(),
        key=lambda n: (metrics_table[n]["accuracy"], metrics_table[n]["f1_macro"]),
        reverse=True,
    )

    unsupervised = {
        **joblib.load(MODELS_DIR / "kmeans_model.joblib"),
        **joblib.load(MODELS_DIR / "pca_model.joblib"),
    }
    vision_suite = joblib.load(MODELS_DIR / "vision_suite.joblib")

    return {
        "cleaning_report": rep["cleaning_report"],
        "split_info": rep["split_info"],
        "selected_features": fs_info["selected_features"],
        "feature_selection": fs_info,
        "classifiers": classifiers,
        "metrics_table": metrics_table,
        "ranking": ranking,
        "best_model": ranking[0],
        "unsupervised": unsupervised,
        "vision_suite": vision_suite,
    }


@st.cache_resource
def load_vision_cnn(weights_filename: str):
    return load_cnn_model(MODELS_DIR / weights_filename)


@st.cache_data
def load_clean_df() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "sdss_clean.csv")


NAV_TABS = [
    ("overview", "🛰️ Overview"),
    ("arena", "⚖️ Model Arena"),
    ("predict", "🔭 Live Predictor"),
    ("cluster", "🌌 K-Means & PCA"),
    ("features", "🧬 Feature Selection"),
    ("vision", "📷 Vision Lab (CNN)"),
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
# View 1: Overview & Data Cleaning Audit
# ---------------------------------------------------------------------------
def view_overview(bundle: dict, df: pd.DataFrame) -> None:
    cl = bundle["cleaning_report"]
    best_name = bundle["best_model"]
    best_m = bundle["metrics_table"][best_name]
    unsup = bundle["unsupervised"]
    vis_m = bundle["vision_suite"]["metrics"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Cleaned SDSS Objects", f"{cl['rows_curated']:,}", f"From {cl['rows_raw']:,} raw records")
    with k2:
        render_kpi_card(f"Top Model ({best_name})", f"{best_m['accuracy']*100:.2f}%", f"5-Fold CV F1: {best_m['cv_f1_mean']*100:.2f}%")
    with k3:
        render_kpi_card("K-Means Silhouette", f"{unsup['best_silhouette']:.3f}", f"k = {unsup['best_k']} Spectral Clusters")
    with k4:
        render_kpi_card("Scratch 3-Layer CNN", f"{vis_m['cnn_accuracy']*100:.1f}%", f"{vis_m['n_samples']} real DESI DR10 images")

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown('<div class="section-tag">DATA CLEANING &amp; ZERO-LEAKAGE AUDIT</div>', unsafe_allow_html=True)
        audit_df = pd.DataFrame(
            [
                {"Stage": "Raw SDSS DR17 Dataset", "Details": f"{cl['rows_raw']:,} rows × 18 columns"},
                {"Stage": "Leakage ID Columns Dropped", "Details": f"{len(cl['leakage_columns_dropped'])} non-physical ID cols removed"},
                {"Stage": "Sensor Errors & Outliers Removed", "Details": f"{cl['sentinel_anomalies_removed']} (-9999) + {cl['extreme_outliers_removed']} extreme outliers"},
                {"Stage": "Feature Selection (Notebook 02)", "Details": f"Top-6 raw features kept: {', '.join(bundle['selected_features'])}"},
                {"Stage": "Stratified Split (Zero Leakage)", "Details": f"Train: {bundle['split_info']['n_train']:,} (80%) | Test: {bundle['split_info']['n_test']:,} (20%)"},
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
            title="Full Cleaned SDSS DR17 Classes",
        )
        st.plotly_chart(style_plotly(fig, height=310), width="stretch")

    st.markdown('<div class="section-tag">CLEANED DATASET PREVIEW</div>', unsafe_allow_html=True)
    st.dataframe(df.head(10), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# View 2: Model Arena (Direct Accuracy, F1 & 5-Fold CV Comparison)
# ---------------------------------------------------------------------------
def view_model_arena(bundle: dict) -> None:
    st.markdown('<div class="section-tag">SUPERVISED CLASSIFICATION BENCHMARK (4 MODELS)</div>', unsafe_allow_html=True)
    st.subheader("⚖️ Model Comparison & 5-Fold Cross-Validation")

    metrics_table = bundle["metrics_table"]
    rows = []
    for name in bundle["ranking"]:
        m = metrics_table[name]
        rows.append(
            {
                "Model": f"🏆 {name}" if name == bundle["best_model"] else name,
                "Accuracy (%)": round(m["accuracy"] * 100, 2),
                "Precision (%)": round(m["precision_macro"] * 100, 2),
                "Recall (%)": round(m["recall_macro"] * 100, 2),
                "Macro F1 (%)": round(m["f1_macro"] * 100, 2),
                "5-Fold CV F1 (%)": f"{m['cv_f1_mean']*100:.2f} ± {m['cv_f1_std']*100:.2f}",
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
            range_y=[80, 101],
            color_discrete_sequence=["#F59E0B", "#14B8A6", "#38BDF8"],
            title="Accuracy, Macro F1 & 5-Fold CV Comparison",
        )
        st.plotly_chart(style_plotly(fig, height=370), width="stretch")

    with c2:
        selected = st.selectbox("Inspect Confusion Matrix:", bundle["ranking"])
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
        st.plotly_chart(style_plotly(fig_cm, height=315), width="stretch")
        st.caption(f"**Parameters:** `{sm['best_params']}`")


# ---------------------------------------------------------------------------
# View 3: Live Real-Time Predictor (Clean & Simple)
# ---------------------------------------------------------------------------
def view_live_predictor(bundle: dict, df: pd.DataFrame) -> None:
    st.markdown('<div class="section-tag">REAL-TIME CLASSIFICATION &amp; K-MEANS CLUSTERING</div>', unsafe_allow_html=True)
    st.subheader("🔭 Live Celestial Predictor")

    selected_features = bundle["selected_features"]
    model_names = bundle["ranking"]

    top_c1, top_c2, top_c3, top_c4 = st.columns([2, 1, 1, 1])
    chosen_model = top_c1.selectbox("Active Classifier", model_names, index=0)
    if top_c2.button("🎲 Sample GALAXY", width="stretch"):
        row = df[df["class"] == "GALAXY"].sample(1).iloc[0]
        for col in selected_features:
            st.session_state[f"pred_{col}"] = float(row[col])
        st.session_state["pred_true"] = "GALAXY"
    if top_c3.button("🎲 Sample QSO", width="stretch"):
        row = df[df["class"] == "QSO"].sample(1).iloc[0]
        for col in selected_features:
            st.session_state[f"pred_{col}"] = float(row[col])
        st.session_state["pred_true"] = "QSO"
    if top_c4.button("🎲 Sample STAR", width="stretch"):
        row = df[df["class"] == "STAR"].sample(1).iloc[0]
        for col in selected_features:
            st.session_state[f"pred_{col}"] = float(row[col])
        st.session_state["pred_true"] = "STAR"

    inp_cols = st.columns(3)
    user_vals: dict[str, float] = {}
    for idx, col in enumerate(selected_features):
        meta = FEATURE_METADATA[col]
        key = f"pred_{col}"
        if key not in st.session_state:
            st.session_state[key] = round(float(df[col].median()), 4)
        with inp_cols[idx % 3]:
            user_vals[col] = st.number_input(
                f"{meta['label']} ({meta['unit']})",
                step=0.05 if col == "redshift" else 0.5,
                format="%.4f",
                help=meta["desc"],
                key=key,
            )

    input_df = pd.DataFrame([user_vals])[selected_features]
    model = bundle["classifiers"][chosen_model]
    probs = model.predict_proba(input_df)[0]
    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])

    unsup = bundle["unsupervised"]
    pred_cluster = int(unsup["kmeans_pipe"].predict(input_df)[0])
    cluster_name = unsup["profiles"][pred_cluster]["name"]

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    true_tag = f" | Ground Truth: <b>{st.session_state['pred_true']}</b>" if "pred_true" in st.session_state else ""
    st.markdown(
        f"""
        <div class="verdict-card">
            <div class="section-tag">LIVE PREDICTION RESULT ({chosen_model})</div>
            <h2 style="margin:0.15rem 0; color:{CLASS_COLORS[pred_class]};">✦ {pred_class} &nbsp;—&nbsp; {confidence*100:.2f}% Confidence</h2>
            <p style="margin:0.2rem 0 0 0; color:#CBD5E1;">
                <b>K-Means Cluster:</b> Cluster {pred_cluster} — {cluster_name}{true_tag}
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
        title="Class Probabilities",
    )
    fig_p.update_layout(showlegend=False)
    st.plotly_chart(style_plotly(fig_p, height=300), width="stretch")


# ---------------------------------------------------------------------------
# View 4: K-Means Clustering & 3D PCA
# ---------------------------------------------------------------------------
def view_clustering_pca(bundle: dict, df: pd.DataFrame) -> None:
    st.markdown('<div class="section-tag">UNSUPERVISED LEARNING • 3D PCA (NOTEBOOK 03) • K-MEANS (NOTEBOOK 08)</div>', unsafe_allow_html=True)
    st.subheader("🌌 K-Means Clustering & 3D PCA Universe Map")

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

    color_mode = st.radio("Color 3D PCA By:", ["K-Means Cluster", "True Class"], horizontal=True)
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
        title=f"Interactive 3D PCA ({unsup['pca_cumulative_variance'][2]*100:.1f}% variance in 3 PCs)",
    )
    fig3d.update_traces(marker=dict(size=3))
    st.plotly_chart(style_plotly(fig3d, height=480), width="stretch")

    st.markdown('<div class="section-tag">DISCOVERED K-MEANS CLUSTERS (K = 3)</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame.from_dict(unsup["profiles"], orient="index"), width="stretch")

    c1, c2, c3 = st.columns(3)
    with c1:
        fig_e = px.line(x=unsup["k_range"], y=unsup["inertias"], markers=True, labels={"x": "K", "y": "Inertia"}, title="Elbow Curve")
        fig_e.update_traces(line_color="#F59E0B")
        st.plotly_chart(style_plotly(fig_e, height=290), width="stretch")
    with c2:
        fig_s = px.line(x=unsup["k_range"], y=unsup["silhouettes"], markers=True, labels={"x": "K", "y": "Silhouette"}, title="Silhouette vs K")
        fig_s.update_traces(line_color="#14B8A6")
        st.plotly_chart(style_plotly(fig_s, height=290), width="stretch")
    with c3:
        pcs = [f"PC{i+1}" for i in range(len(unsup["pca_explained_variance"]))]
        fig_sc = go.Figure()
        fig_sc.add_trace(go.Bar(x=pcs, y=[v * 100 for v in unsup["pca_explained_variance"]], name="Individual %", marker_color="#38BDF8"))
        fig_sc.add_trace(go.Scatter(x=pcs, y=[v * 100 for v in unsup["pca_cumulative_variance"]], name="Cumulative %", mode="lines+markers", line=dict(color="#F59E0B", width=2.5)))
        fig_sc.update_layout(title="PCA Explained Variance", yaxis_title="Variance (%)")
        st.plotly_chart(style_plotly(fig_sc, height=290), width="stretch")


# ---------------------------------------------------------------------------
# View 5: Feature Selection (Notebook 02 — Top-6 of 8 Raw Features)
# ---------------------------------------------------------------------------
def view_feature_selection(bundle: dict) -> None:
    st.markdown('<div class="section-tag">FEATURE SELECTION • MUTUAL INFORMATION (NOTEBOOK 02)</div>', unsafe_allow_html=True)
    st.subheader("🧬 Feature Selection (Top-6 of 8 Raw Features)")
    st.caption(f"Selected features passed to all models: `{', '.join(bundle['selected_features'])}` (dropped sky-position noise `alpha`, `delta`).")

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
            title="Mutual Information Ranking (8 Raw Features)",
        )
        fig_mi.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
        st.plotly_chart(style_plotly(fig_mi, height=380), width="stretch")

    with c2:
        fs_df = pd.DataFrame(fs["feature_selection_curve"])
        fig_fs = px.line(
            fs_df,
            x="k_features",
            y="test_f1_macro",
            markers=True,
            title="SVM Macro F1 vs Number of Selected Features (K)",
            labels={"k_features": "Top-K Selected Features", "test_f1_macro": "Held-Out Macro F1"},
        )
        fig_fs.update_traces(line_color="#F59E0B", line_width=3)
        st.plotly_chart(style_plotly(fig_fs, height=380), width="stretch")


# ---------------------------------------------------------------------------
# View 6: Real-Telescope Vision Lab (Simple 3-Layer Scratch CNN + K-Means)
# ---------------------------------------------------------------------------
def view_vision_lab(bundle: dict) -> None:
    st.markdown('<div class="section-tag">REAL DESI DR10 TELESCOPE CUTOUTS • 3-LAYER SCRATCH CNN + IMAGE K-MEANS</div>', unsafe_allow_html=True)
    st.subheader("📷 Real-Telescope Vision Lab (Scratch PyTorch CNN + K-Means)")

    vs = bundle["vision_suite"]
    vm = vs["metrics"]
    st.caption(
        f"Simple 3-layer PyTorch SkyPatchCNN ({vm['cnn_params']:,} params, ZERO pretrained weights) + "
        f"raw-pixel K-Means trained on {vm['n_samples']} real DESI Legacy Survey DR10 telescope images."
    )

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Scratch 3-Layer CNN Acc", f"{vm['cnn_accuracy']*100:.1f}%", f"Macro F1: {vm['cnn_f1']*100:.1f}%")
    with k2:
        render_kpi_card("CNN Parameters", f"{vm['cnn_params']:,}", "3 Conv2d Layers (From Scratch)")
    with k3:
        render_kpi_card("Image K-Means Silhouette", f"{vm['kmeans_silhouette']:.3f}", "3 Raw-Pixel Clusters")

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    t_up, t_gal = st.tabs(["📤 Upload Telescope Image", "🗂️ Real DESI DR10 Test Cutouts"])

    pil_img, true_lbl, coord_note = None, None, ""
    with t_up:
        up = st.file_uploader("Upload a telescope / sky image (.png, .jpg)", type=["png", "jpg", "jpeg"], key="sky_up")
        if up is not None:
            pil_img = Image.open(up)

    with t_gal:
        gallery = vs["gallery"]
        pick = st.selectbox(
            "Select an unseen real DESI DR10 test cutout:",
            range(len(gallery)),
            format_func=lambda i: (
                f"{gallery[i]['file']} (True: {gallery[i]['true_label']} | "
                f"RA={gallery[i].get('alpha', 0):.2f}°, DEC={gallery[i].get('delta', 0):.2f}°)"
            ),
        )
        sample_file = SKY_PATCHES_DIR / gallery[pick]["file"]
        if sample_file.exists() and pil_img is None:
            pil_img = Image.open(sample_file)
            true_lbl = gallery[pick]["true_label"]
            coord_note = f"RA={gallery[pick].get('alpha', 0):.4f}°, DEC={gallery[pick].get('delta', 0):.4f}°"

    if pil_img is not None:
        cnn_model = load_vision_cnn(vs["cnn_weights_file"])
        cnn_pred, cnn_probs = predict_cnn(pil_img, cnn_model)

        flat_vec = image_to_flat_pixels(pil_img)
        km_cid = int(vs["kmeans_model"].predict(flat_vec)[0])
        km_name = vs["cluster_names"][km_cid]

        c1, c2 = st.columns([0.85, 1.4])
        with c1:
            cap = f"Real DESI DR10 Cutout ({coord_note})" if coord_note else "Uploaded Sky Image"
            st.image(pil_img.resize((240, 240)), caption=cap, width="stretch")
        with c2:
            st.markdown(
                f"""
                <div class="verdict-card">
                    <div class="section-tag">SCRATCH CNN &amp; IMAGE K-MEANS OUTPUT</div>
                    <h3 style="margin:0.15rem 0; color:{CLASS_COLORS[cnn_pred]};">PyTorch CNN: {cnn_pred} ({max(cnn_probs)*100:.1f}%)</h3>
                    <p style="margin:0.2rem 0; color:#CBD5E1;"><b>Image K-Means Cluster:</b> {km_name}</p>
                    {"<p style='margin:0.2rem 0; color:#14B8A6;'><b>Ground Truth (SDSS):</b> " + true_lbl + "</p>" if true_lbl else ""}
                </div>
                """,
                unsafe_allow_html=True,
            )
            prob_df = pd.DataFrame({"Class": IMAGE_CLASSES, "CNN Probability (%)": cnn_probs * 100.0})
            fig = px.bar(
                prob_df,
                x="Class",
                y="CNN Probability (%)",
                color="Class",
                color_discrete_map=CLASS_COLORS,
                text_auto=".1f",
                range_y=[0, 108],
                title="Scratch 3-Layer CNN Probabilities",
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_plotly(fig, height=230), width="stretch")

    c_l, c_r = st.columns(2)
    with c_l:
        hist = vs["cnn_history"]
        fig_h = go.Figure()
        fig_h.add_trace(go.Scatter(x=hist["epoch"], y=hist["train_loss"], name="Train Loss", line=dict(color="#F59E0B", width=2.5)))
        fig_h.add_trace(go.Scatter(x=hist["epoch"], y=hist["train_acc"], name="Train Acc", line=dict(color="#14B8A6", width=2.5)))
        fig_h.update_layout(title="Scratch 3-Layer CNN Training Curve", xaxis_title="Epoch", yaxis_title="Loss / Accuracy")
        st.plotly_chart(style_plotly(fig_h, height=300), width="stretch")
    with c_r:
        fig_cm = px.imshow(
            np.array(vm["cnn_cm"]),
            x=IMAGE_CLASSES,
            y=IMAGE_CLASSES,
            text_auto=True,
            color_continuous_scale="YlGnBu",
            labels=dict(x="Predicted", y="Actual", color="Count"),
            title=f"Scratch CNN Confusion Matrix ({vm['n_test']} Held-Out Cutouts)",
        )
        st.plotly_chart(style_plotly(fig_cm, height=300), width="stretch")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_observatory_theme()
    bundle = load_bundle()
    df = load_clean_df()

    best_name = bundle["best_model"]
    best_acc = bundle["metrics_table"][best_name]["accuracy"]
    render_top_banner(best_name, best_acc)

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
        view_feature_selection(bundle)
    elif active == "vision":
        view_vision_lab(bundle)


if __name__ == "__main__":
    main()
