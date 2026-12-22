"""
ASTRA-PR — Deep-Space Celestial Pattern Recognition Observatory (Streamlit)
Course: Pattern Recognition (PR-2026)

Loads ONLY the 7 pure saved model files from models/ with ZERO retraining:
  - models/svm.joblib, knn.joblib, logreg.joblib, nb.joblib
  - models/pca.joblib, kmeans.joblib
  - models/cnn.pt (simple 3-layer Scratch PyTorch nn.Sequential CNN)
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data_pipeline import CLASS_NAMES, FEATURE_METADATA, LEAKAGE_ID_COLS, RAW_FEATURES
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
REAL_IMAGES_DIR = DATA_DIR / "real_sky_images"
SELECTED_FEATURES = ["redshift", "z", "g", "i", "u", "r"]

st.set_page_config(
    page_title="ASTRA-PR | Celestial Pattern Recognition Observatory",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def build_cnn() -> nn.Sequential:
    """Same simple 3-layer nn.Sequential CNN defined in Notebook 09."""
    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 8 * 8, 64), nn.ReLU(),
        nn.Linear(64, 3),
    )


@st.cache_data
def load_clean_df() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "sdss_clean.csv")


@st.cache_resource
def load_all_models() -> dict:
    """Load the 7 saved model files & compute held-out test metrics once (zero retraining)."""
    df = load_clean_df()
    train_idx, test_idx = joblib.load(DATA_DIR / "split.joblib")

    X_train = df.loc[train_idx, SELECTED_FEATURES]
    X_test = df.loc[test_idx, SELECTED_FEATURES]
    y_test = df.loc[test_idx, "class"]

    # 1. Load 4 saved classifiers and evaluate on held-out X_test (takes ~2s, cached!)
    model_files = {
        "SVM (RBF)": "svm.joblib",
        "KNN": "knn.joblib",
        "Logistic Regression": "logreg.joblib",
        "Gaussian Naive Bayes": "nb.joblib",
    }
    classifiers = {}
    metrics_table = {}
    for name, fname in model_files.items():
        model = joblib.load(MODELS_DIR / fname)
        y_pred = model.predict(X_test)
        classifiers[name] = model
        metrics_table[name] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=CLASS_NAMES),
        }

    ranking = sorted(
        metrics_table.keys(),
        key=lambda n: (metrics_table[n]["accuracy"], metrics_table[n]["f1_macro"]),
        reverse=True,
    )

    # 2. Load saved PCA & K-Means models
    pca_model = joblib.load(MODELS_DIR / "pca.joblib")
    kmeans_model = joblib.load(MODELS_DIR / "kmeans.joblib")

    X_train_3d = pca_model.transform(X_train)
    coords_3d_full = pca_model.transform(df[SELECTED_FEATURES]).astype(np.float32)
    full_clusters = kmeans_model.predict(coords_3d_full)
    train_clusters = kmeans_model.predict(X_train_3d)
    best_sil = float(silhouette_score(X_train_3d[:3000], train_clusters[:3000]))

    # PCA scree variance across all 6 features
    pca_full = PCA(random_state=42).fit(StandardScaler().fit_transform(X_train))
    pca_var = pca_full.explained_variance_ratio_
    pca_cum = np.cumsum(pca_var)

    # Elbow & Silhouette quick sweep (on 3000 sample for instant startup)
    k_range = list(range(2, 9))
    inertias, silhouettes = [], []
    sub_3d = X_train_3d[:3000]
    for k in k_range:
        km_tmp = KMeans(n_clusters=k, n_init=5, random_state=42).fit(sub_3d)
        inertias.append(float(km_tmp.inertia_))
        silhouettes.append(float(silhouette_score(sub_3d, km_tmp.labels_)))

    # Cluster profiles
    df_tmp = df.copy()
    df_tmp["Cluster"] = full_clusters
    means = df_tmp.groupby("Cluster")[["r", "redshift"]].mean()
    high_z, low_z = int(means["redshift"].idxmax()), int(means["redshift"].idxmin())
    profiles = {}
    for cid, row in means.iterrows():
        cid = int(cid)
        cname = "High-Redshift Quasar Cluster" if cid == high_z else ("Local Stellar Cluster" if cid == low_z else "Extragalactic Galaxy Cluster")
        sub = df_tmp[df_tmp["Cluster"] == cid]
        dom = str(sub["class"].mode().iloc[0])
        profiles[cid] = {
            "Cluster Name": cname,
            "Objects": int(len(sub)),
            "Avg Redshift": round(float(row["redshift"]), 4),
            "Avg r-mag": round(float(row["r"]), 2),
            "Dominant Class": dom,
            "Purity (%)": round(float((sub["class"] == dom).mean()) * 100, 1),
        }

    # 3. Feature Selection Mutual Information ranking (on training sample for instant startup)
    rng = np.random.RandomState(42)
    mi_idx = rng.choice(len(train_idx), size=min(15000, len(train_idx)), replace=False)
    mi_rows = train_idx[mi_idx]
    mi_scores = mutual_info_classif(df.loc[mi_rows, RAW_FEATURES], df.loc[mi_rows, "class"], random_state=42)
    mi_df = pd.DataFrame({"Feature": RAW_FEATURES, "Mutual Info": np.round(mi_scores, 4)}).sort_values("Mutual Info", ascending=False)
    mi_df["Status"] = mi_df["Feature"].apply(lambda f: "Selected (Top-6)" if f in SELECTED_FEATURES else "Dropped (Noise)")

    # 4. Load saved 3-layer Scratch PyTorch CNN & evaluate on the 112 held-out real cutouts
    cnn = build_cnn()
    cnn.load_state_dict(torch.load(MODELS_DIR / "cnn.pt", map_location="cpu", weights_only=True))
    cnn.eval()

    meta = pd.read_csv(REAL_IMAGES_DIR / "metadata.csv")
    imgs_list, lbls_list, rows_list = [], [], []
    for _, r in meta.iterrows():
        img_p = REAL_IMAGES_DIR / r["file"]
        if img_p.exists():
            im = Image.open(img_p).convert("RGB").resize((64, 64))
            imgs_list.append(np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0)
            lbls_list.append(CLASS_NAMES.index(r["class"]))
            rows_list.append(r.to_dict())

    X_img = torch.tensor(np.array(imgs_list))
    y_img = np.array(lbls_list)
    _, img_te_idx = train_test_split(np.arange(len(y_img)), test_size=0.20, random_state=42, stratify=y_img)
    with torch.no_grad():
        cnn_preds = cnn(X_img[img_te_idx]).argmax(dim=1).numpy()
    y_img_te = y_img[img_te_idx]

    # Pick 9 unseen real held-out test cutouts (3 per class) for gallery testing
    gallery = []
    seen = {c: 0 for c in CLASS_NAMES}
    for idx_i in img_te_idx:
        r = rows_list[idx_i]
        c = r["class"]
        if seen[c] < 3:
            seen[c] += 1
            gallery.append(r)

    return {
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "classifiers": classifiers,
        "metrics_table": metrics_table,
        "ranking": ranking,
        "best_model": ranking[0],
        "pca_model": pca_model,
        "kmeans_model": kmeans_model,
        "best_silhouette": best_sil,
        "pca_var": pca_var,
        "pca_cum": pca_cum,
        "k_range": k_range,
        "inertias": inertias,
        "silhouettes": silhouettes,
        "profiles": profiles,
        "coords_3d_full": coords_3d_full,
        "full_clusters": full_clusters,
        "viz_idx": rng.choice(len(df), size=2500, replace=False),
        "mi_df": mi_df,
        "cnn": cnn,
        "cnn_params": sum(p.numel() for p in cnn.parameters()),
        "cnn_acc": float(accuracy_score(y_img_te, cnn_preds)),
        "cnn_f1": float(f1_score(y_img_te, cnn_preds, average="macro")),
        "cnn_cm": confusion_matrix(y_img_te, cnn_preds),
        "n_images": len(y_img),
        "n_img_test": len(y_img_te),
        "gallery": gallery,
    }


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
# View 1: Overview
# ---------------------------------------------------------------------------
def view_overview(b: dict, df: pd.DataFrame) -> None:
    best_name = b["best_model"]
    best_m = b["metrics_table"][best_name]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Cleaned SDSS Objects", f"{len(df):,}", "Cleaned from 100,000 raw rows")
    with k2:
        render_kpi_card(f"Top Model ({best_name})", f"{best_m['accuracy']*100:.2f}%", f"Macro F1: {best_m['f1_macro']*100:.2f}%")
    with k3:
        render_kpi_card("K-Means Silhouette", f"{b['best_silhouette']:.3f}", f"3D PCA: {b['pca_cum'][2]*100:.1f}% variance")
    with k4:
        render_kpi_card("Scratch 3-Layer CNN", f"{b['cnn_acc']*100:.1f}%", f"{b['n_images']} real DESI DR10 images")

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown('<div class="section-tag">DATA CLEANING &amp; ZERO-LEAKAGE AUDIT</div>', unsafe_allow_html=True)
        audit_df = pd.DataFrame(
            [
                {"Stage": "Raw SDSS DR17 Dataset", "Details": "100,000 rows × 18 columns"},
                {"Stage": "Leakage ID Columns Dropped", "Details": f"{len(LEAKAGE_ID_COLS)} non-physical ID columns removed"},
                {"Stage": "Sensor Errors & Outliers Removed", "Details": "1 corrupted (-9999) + 72 extreme outliers removed"},
                {"Stage": "Feature Selection (Notebook 02)", "Details": f"Top-6 raw features kept: {', '.join(SELECTED_FEATURES)}"},
                {"Stage": "Stratified Split (Zero Leakage)", "Details": f"Train: {b['n_train']:,} (80%) | Test: {b['n_test']:,} (20%)"},
            ]
        )
        st.dataframe(audit_df, width="stretch", hide_index=True)

    with c2:
        st.markdown('<div class="section-tag">CELESTIAL CLASS DISTRIBUTION</div>', unsafe_allow_html=True)
        vc = df["class"].value_counts()
        cls_df = pd.DataFrame({"Class": vc.index, "Objects": vc.values})
        fig = px.pie(cls_df, names="Class", values="Objects", hole=0.52, color="Class", color_discrete_map=CLASS_COLORS, title="Full Cleaned SDSS DR17 Classes")
        st.plotly_chart(style_plotly(fig, height=310), width="stretch")

    st.markdown('<div class="section-tag">CLEANED DATASET PREVIEW</div>', unsafe_allow_html=True)
    st.dataframe(df.head(10), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# View 2: Model Arena
# ---------------------------------------------------------------------------
def view_model_arena(b: dict) -> None:
    st.markdown('<div class="section-tag">SUPERVISED CLASSIFICATION BENCHMARK (4 MODELS)</div>', unsafe_allow_html=True)
    st.subheader("⚖️ Model Comparison on 19,986 Held-Out Test Objects")

    mt = b["metrics_table"]
    rows = []
    for name in b["ranking"]:
        m = mt[name]
        rows.append(
            {
                "Model": f"🏆 {name}" if name == b["best_model"] else name,
                "Accuracy (%)": round(m["accuracy"] * 100, 2),
                "Precision (%)": round(m["precision"] * 100, 2),
                "Recall (%)": round(m["recall"] * 100, 2),
                "Macro F1 (%)": round(m["f1_macro"] * 100, 2),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("5-Fold Stratified Cross-Validation scores are computed & printed inside each model's individual notebook (Notebooks 04–07).")

    c1, c2 = st.columns([1.25, 1])
    with c1:
        chart_df = pd.DataFrame(
            [{"Model": k, "Accuracy": v["accuracy"] * 100, "Macro F1": v["f1_macro"] * 100} for k, v in mt.items()]
        ).melt(id_vars="Model", var_name="Metric", value_name="Score (%)")
        fig = px.bar(chart_df, x="Model", y="Score (%)", color="Metric", barmode="group", range_y=[80, 101], color_discrete_sequence=["#F59E0B", "#14B8A6"], title="Test Accuracy & Macro F1 Comparison")
        st.plotly_chart(style_plotly(fig, height=360), width="stretch")

    with c2:
        selected = st.selectbox("Inspect Confusion Matrix:", b["ranking"])
        fig_cm = px.imshow(mt[selected]["confusion_matrix"], x=CLASS_NAMES, y=CLASS_NAMES, text_auto=True, color_continuous_scale="YlGnBu", labels=dict(x="Predicted", y="Actual", color="Count"), title=f"Confusion Matrix — {selected}")
        st.plotly_chart(style_plotly(fig_cm, height=320), width="stretch")


# ---------------------------------------------------------------------------
# View 3: Live Predictor (Clean & Simple)
# ---------------------------------------------------------------------------
def view_live_predictor(b: dict, df: pd.DataFrame) -> None:
    st.markdown('<div class="section-tag">REAL-TIME CLASSIFICATION &amp; K-MEANS CLUSTERING</div>', unsafe_allow_html=True)
    st.subheader("🔭 Live Celestial Predictor")

    top_c1, top_c2, top_c3, top_c4 = st.columns([2, 1, 1, 1])
    chosen_model = top_c1.selectbox("Active Classifier", b["ranking"], index=0)
    for col_btn, cls_label in [(top_c2, "GALAXY"), (top_c3, "QSO"), (top_c4, "STAR")]:
        if col_btn.button(f"🎲 Sample {cls_label}", width="stretch"):
            row = df[df["class"] == cls_label].sample(1).iloc[0]
            for f in SELECTED_FEATURES:
                st.session_state[f"pred_{f}"] = float(row[f])
            st.session_state["pred_true"] = cls_label

    inp_cols = st.columns(3)
    user_vals = {}
    for idx, f in enumerate(SELECTED_FEATURES):
        meta = FEATURE_METADATA[f]
        key = f"pred_{f}"
        if key not in st.session_state:
            st.session_state[key] = round(float(df[f].median()), 4)
        with inp_cols[idx % 3]:
            user_vals[f] = st.number_input(f"{meta['label']} ({meta['unit']})", step=0.05 if f == "redshift" else 0.5, format="%.4f", help=meta["desc"], key=key)

    input_df = pd.DataFrame([user_vals])[SELECTED_FEATURES]
    model = b["classifiers"][chosen_model]
    probs = model.predict_proba(input_df)[0]
    classes_order = list(model.classes_)
    pred_idx = int(np.argmax(probs))
    pred_class = classes_order[pred_idx]
    confidence = float(probs[pred_idx])

    pred_cluster = int(b["kmeans_model"].predict(b["pca_model"].transform(input_df))[0])
    cluster_name = b["profiles"][pred_cluster]["Cluster Name"]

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

    prob_df = pd.DataFrame({"Class": classes_order, "Probability (%)": probs * 100.0})
    fig_p = px.bar(prob_df, x="Class", y="Probability (%)", color="Class", color_discrete_map=CLASS_COLORS, text_auto=".1f", range_y=[0, 108], title="Class Probabilities")
    fig_p.update_layout(showlegend=False)
    st.plotly_chart(style_plotly(fig_p, height=290), width="stretch")


# ---------------------------------------------------------------------------
# View 4: K-Means & 3D PCA
# ---------------------------------------------------------------------------
def view_clustering_pca(b: dict, df: pd.DataFrame) -> None:
    st.markdown('<div class="section-tag">3D PCA (NOTEBOOK 03) • K-MEANS CLUSTERING (NOTEBOOK 08)</div>', unsafe_allow_html=True)
    st.subheader("🌌 K-Means Clustering & 3D PCA Universe Map")

    idx = b["viz_idx"]
    coords = b["coords_3d_full"][idx]
    clusters = b["full_clusters"][idx]
    viz_df = pd.DataFrame(
        {
            "PC1": coords[:, 0],
            "PC2": coords[:, 1],
            "PC3": coords[:, 2],
            "K-Means Cluster": [f"C{c}: {b['profiles'][int(c)]['Cluster Name']}" for c in clusters],
            "True Class": df["class"].iloc[idx].values,
            "redshift": df["redshift"].iloc[idx].values,
        }
    )

    color_mode = st.radio("Color 3D PCA By:", ["K-Means Cluster", "True Class"], horizontal=True)
    fig3d = px.scatter_3d(
        viz_df, x="PC1", y="PC2", z="PC3", color=color_mode,
        color_discrete_map=CLASS_COLORS if color_mode == "True Class" else None,
        hover_data=["redshift", "True Class"], opacity=0.72,
        title=f"Interactive 3D PCA ({b['pca_cum'][2]*100:.1f}% variance in 3 PCs)",
    )
    fig3d.update_traces(marker=dict(size=3))
    st.plotly_chart(style_plotly(fig3d, height=470), width="stretch")

    st.markdown('<div class="section-tag">DISCOVERED K-MEANS CLUSTERS (K = 3)</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame.from_dict(b["profiles"], orient="index"), width="stretch")

    c1, c2, c3 = st.columns(3)
    with c1:
        fig_e = px.line(x=b["k_range"], y=b["inertias"], markers=True, labels={"x": "K", "y": "Inertia"}, title="Elbow Curve")
        fig_e.update_traces(line_color="#F59E0B")
        st.plotly_chart(style_plotly(fig_e, height=280), width="stretch")
    with c2:
        fig_s = px.line(x=b["k_range"], y=b["silhouettes"], markers=True, labels={"x": "K", "y": "Silhouette"}, title="Silhouette vs K")
        fig_s.update_traces(line_color="#14B8A6")
        st.plotly_chart(style_plotly(fig_s, height=280), width="stretch")
    with c3:
        pcs = [f"PC{i+1}" for i in range(len(b["pca_var"]))]
        fig_sc = go.Figure()
        fig_sc.add_trace(go.Bar(x=pcs, y=b["pca_var"] * 100, name="Individual %", marker_color="#38BDF8"))
        fig_sc.add_trace(go.Scatter(x=pcs, y=b["pca_cum"] * 100, name="Cumulative %", mode="lines+markers", line=dict(color="#F59E0B", width=2.5)))
        fig_sc.update_layout(title="PCA Explained Variance", yaxis_title="Variance (%)")
        st.plotly_chart(style_plotly(fig_sc, height=280), width="stretch")


# ---------------------------------------------------------------------------
# View 5: Feature Selection
# ---------------------------------------------------------------------------
def view_feature_selection(b: dict) -> None:
    st.markdown('<div class="section-tag">MUTUAL INFORMATION FEATURE SELECTION (NOTEBOOK 02)</div>', unsafe_allow_html=True)
    st.subheader("🧬 Feature Selection (Top-6 of 8 Raw Features)")
    st.caption(f"Kept Top-6 physical features: `{', '.join(SELECTED_FEATURES)}` — dropped sky-position noise `alpha` and `delta`.")

    c1, c2 = st.columns([1.3, 1])
    with c1:
        fig_mi = px.bar(
            b["mi_df"], x="Mutual Info", y="Feature", orientation="h", color="Status",
            color_discrete_map={"Selected (Top-6)": "#14B8A6", "Dropped (Noise)": "#64748B"},
            text_auto=".3f", title="Mutual Information Ranking (8 Raw Features)",
        )
        fig_mi.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(style_plotly(fig_mi, height=380), width="stretch")
    with c2:
        st.markdown('<div class="section-tag">FEATURE RANKING TABLE</div>', unsafe_allow_html=True)
        st.dataframe(b["mi_df"], width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# View 6: Vision Lab (Simple 3-Layer Scratch CNN ONLY — No K-Means!)
# ---------------------------------------------------------------------------
def view_vision_lab(b: dict) -> None:
    st.markdown('<div class="section-tag">REAL DESI DR10 TELESCOPE CUTOUTS • SIMPLE 3-LAYER SCRATCH CNN</div>', unsafe_allow_html=True)
    st.subheader("📷 Real-Telescope Vision Lab (Scratch PyTorch CNN)")
    st.caption(
        f"Simple 3-layer PyTorch nn.Sequential CNN ({b['cnn_params']:,} params, ZERO pretrained weights) "
        f"trained from scratch on {b['n_images']} real DESI Legacy Survey DR10 telescope cutouts."
    )

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Scratch CNN Accuracy", f"{b['cnn_acc']*100:.1f}%", f"On {b['n_img_test']} unseen real cutouts")
    with k2:
        render_kpi_card("Scratch CNN Macro F1", f"{b['cnn_f1']*100:.1f}%", "3 Classes: GALAXY / QSO / STAR")
    with k3:
        render_kpi_card("CNN Parameters", f"{b['cnn_params']:,}", "3 Conv2d Layers (From Scratch)")

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    t_up, t_gal = st.tabs(["📤 Upload Telescope Image", "🗂️ Real DESI DR10 Test Cutouts"])

    pil_img, true_lbl, coord_note = None, None, ""
    with t_up:
        up = st.file_uploader("Upload a telescope / sky image (.png, .jpg)", type=["png", "jpg", "jpeg"], key="sky_up")
        if up is not None:
            pil_img = Image.open(up)

    with t_gal:
        gallery = b["gallery"]
        pick = st.selectbox(
            "Select an unseen real DESI DR10 test cutout:",
            range(len(gallery)),
            format_func=lambda i: f"{gallery[i]['file']} (True: {gallery[i]['class']} | RA={gallery[i]['alpha']:.2f}°, DEC={gallery[i]['delta']:.2f}°)",
        )
        sample_path = REAL_IMAGES_DIR / gallery[pick]["file"]
        if sample_path.exists() and pil_img is None:
            pil_img = Image.open(sample_path)
            true_lbl = gallery[pick]["class"]
            coord_note = f"RA={gallery[pick]['alpha']:.4f}°, DEC={gallery[pick]['delta']:.4f}°"

    if pil_img is not None:
        arr = np.asarray(pil_img.convert("RGB").resize((64, 64)), dtype=np.float32).transpose(2, 0, 1) / 255.0
        with torch.no_grad():
            probs = F.softmax(b["cnn"](torch.tensor(arr).unsqueeze(0)), dim=1).numpy()[0]
        pred_cls = CLASS_NAMES[int(np.argmax(probs))]

        c1, c2 = st.columns([0.85, 1.4])
        with c1:
            cap = f"Real DESI DR10 Cutout ({coord_note})" if coord_note else "Uploaded Sky Image"
            st.image(pil_img.resize((240, 240)), caption=cap, width="stretch")
        with c2:
            st.markdown(
                f"""
                <div class="verdict-card">
                    <div class="section-tag">SCRATCH 3-LAYER CNN PREDICTION</div>
                    <h3 style="margin:0.15rem 0; color:{CLASS_COLORS[pred_cls]};">PyTorch CNN: {pred_cls} ({max(probs)*100:.1f}%)</h3>
                    {"<p style='margin:0.2rem 0; color:#14B8A6;'><b>Ground Truth (SDSS):</b> " + true_lbl + "</p>" if true_lbl else ""}
                </div>
                """,
                unsafe_allow_html=True,
            )
            prob_df = pd.DataFrame({"Class": CLASS_NAMES, "Probability (%)": probs * 100.0})
            fig = px.bar(prob_df, x="Class", y="Probability (%)", color="Class", color_discrete_map=CLASS_COLORS, text_auto=".1f", range_y=[0, 108], title="CNN Class Probabilities")
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_plotly(fig, height=230), width="stretch")

    fig_cm = px.imshow(b["cnn_cm"], x=CLASS_NAMES, y=CLASS_NAMES, text_auto=True, color_continuous_scale="YlGnBu", labels=dict(x="Predicted", y="Actual", color="Count"), title=f"Scratch 3-Layer CNN Confusion Matrix ({b['n_img_test']} Held-Out Cutouts)")
    st.plotly_chart(style_plotly(fig_cm, height=320), width="stretch")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_observatory_theme()
    b = load_all_models()
    df = load_clean_df()

    best_name = b["best_model"]
    render_top_banner(best_name, b["metrics_table"][best_name]["accuracy"])

    active = render_top_nav()
    if active == "overview":
        view_overview(b, df)
    elif active == "arena":
        view_model_arena(b)
    elif active == "predict":
        view_live_predictor(b, df)
    elif active == "cluster":
        view_clustering_pca(b, df)
    elif active == "features":
        view_feature_selection(b)
    elif active == "vision":
        view_vision_lab(b)


if __name__ == "__main__":
    main()
