"""
Bespoke 'Deep-Space Observatory Command Deck' UI styling, top horizontal navigation,
and custom Plotly dark-editorial charts.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

CLASS_COLORS = {
    "GALAXY": "#38BDF8",
    "QSO": "#F59E0B",
    "STAR": "#14B8A6",
}


def inject_observatory_theme() -> None:
    """Apply bespoke Observatory editorial theme and hide stock Streamlit chrome/sidebar."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

        [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }
        #MainMenu, footer { visibility: hidden; }

        .stApp {
            background: radial-gradient(circle at 12% 8%, rgba(245, 158, 11, 0.08), transparent 36%),
                        radial-gradient(circle at 88% 12%, rgba(20, 184, 166, 0.09), transparent 38%),
                        #070B14;
            color: #F1F5F9;
            font-family: 'Space Grotesk', sans-serif;
        }
        .block-container {
            max-width: 1280px;
            padding-top: 1.1rem;
            padding-bottom: 2.5rem;
        }
        .obs-banner {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
            padding: 1.2rem 1.6rem;
            border-radius: 16px;
            background: linear-gradient(125deg, rgba(14, 22, 39, 0.96) 0%, rgba(15, 29, 52, 0.92) 60%, rgba(20, 184, 166, 0.14) 100%);
            border: 1px solid rgba(245, 158, 11, 0.28);
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
            margin-bottom: 1rem;
        }
        .obs-title {
            font-size: 1.7rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #F8FAFC;
            margin: 0;
        }
        .obs-title span { color: #F59E0B; }
        .obs-sub {
            color: #94A3B8;
            font-size: 0.92rem;
            margin: 0.25rem 0 0 0;
        }
        .obs-badge {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            padding: 0.42rem 0.85rem;
            border-radius: 999px;
            background: rgba(245, 158, 11, 0.14);
            border: 1px solid rgba(245, 158, 11, 0.45);
            color: #FCD34D;
        }
        .kpi-card {
            padding: 1rem 1.15rem;
            border-radius: 14px;
            background: rgba(14, 22, 39, 0.86);
            border: 1px solid rgba(148, 163, 184, 0.16);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            margin-bottom: 0.3rem;
        }
        .kpi-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.55rem;
            font-weight: 600;
            color: #F8FAFC;
        }
        .kpi-delta {
            font-size: 0.8rem;
            color: #14B8A6;
            margin-top: 0.2rem;
        }
        .verdict-card {
            padding: 1.15rem 1.35rem;
            border-radius: 14px;
            background: linear-gradient(135deg, rgba(14, 22, 39, 0.95), rgba(20, 184, 166, 0.12));
            border-left: 4px solid #F59E0B;
            border-top: 1px solid rgba(148, 163, 184, 0.16);
            border-right: 1px solid rgba(148, 163, 184, 0.16);
            border-bottom: 1px solid rgba(148, 163, 184, 0.16);
            margin-bottom: 0.8rem;
        }
        .section-tag {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: #F59E0B;
            margin-bottom: 0.2rem;
        }
        div[data-testid="stHorizontalBlock"] button[kind="secondary"] {
            border-radius: 999px;
            border: 1px solid rgba(148, 163, 184, 0.22);
            background: rgba(14, 22, 39, 0.78);
            color: #CBD5E1;
            font-weight: 500;
        }
        div[data-testid="stHorizontalBlock"] button[kind="primary"] {
            border-radius: 999px;
            background: linear-gradient(90deg, #F59E0B, #D97706);
            color: #070B14;
            font-weight: 700;
            border: none;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_top_banner(champ_name: str, champ_acc: float) -> None:
    st.markdown(
        f"""
        <div class="obs-banner">
            <div>
                <p class="obs-title">✦ ASTRA-<span>PR</span> &nbsp;|&nbsp; Deep-Space Pattern Recognition Observatory</p>
                <p class="obs-sub">Sloan Digital Sky Survey (SDSS DR17) • 4 Leak-Free Classifiers • K-Means &amp; 3D PCA • Feature Selection • Handcrafted Vision Lab</p>
            </div>
            <div class="obs-badge">AUTO-RECOMMENDED: {champ_name} ({champ_acc*100:.2f}%)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-val">{value}</div>
            <div class="kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 370) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(14, 22, 39, 0.55)",
        plot_bgcolor="rgba(7, 11, 20, 0.65)",
        font=dict(family="Space Grotesk, sans-serif", color="#E2E8F0"),
        height=height,
        margin=dict(l=20, r=20, t=48, b=24),
    )
    return fig


def plot_spectral_radar(values_dict: dict[str, float], class_means: pd.DataFrame) -> go.Figure:
    """Compare an object's 5 optical bands (u, g, r, i, z) against Star/Galaxy/Quasar means."""
    bands = ["u", "g", "r", "i", "z"]
    fig = go.Figure()
    for cls_name in ["GALAXY", "QSO", "STAR"]:
        vals = [float(class_means.loc[cls_name, b]) for b in bands]
        fig.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=bands + [bands[0]],
                name=f"{cls_name} Avg",
                line=dict(color=CLASS_COLORS[cls_name], dash="dot", width=2),
                opacity=0.75,
            )
        )
    u_vals = [float(values_dict[b]) for b in bands]
    fig.add_trace(
        go.Scatterpolar(
            r=u_vals + [u_vals[0]],
            theta=bands + [bands[0]],
            name="★ Observed Object",
            fill="toself",
            fillcolor="rgba(245, 158, 11, 0.22)",
            line=dict(color="#F59E0B", width=3),
        )
    )
    fig.update_layout(
        polar=dict(bgcolor="rgba(7,11,20,0.7)", radialaxis=dict(visible=True, gridcolor="rgba(148,163,184,0.2)")),
        title="Optical Spectral Fingerprint (u-g-r-i-z Magnitudes)",
    )
    return style_plotly(fig, height=340)
