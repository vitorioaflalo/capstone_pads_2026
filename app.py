# -*- coding: utf-8 -*-
"""
Aplicativo Web Streamlit — Produto 2 (Caracterização Territorial da Carteira SPP).

Identidade visual baseada no Manual de Marca da São Paulo Parcerias S.A. (V.01 | 09/2023)
e inspirada na ergonomia do Mapa das Parcerias.

Execução local:
    python -m streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from src.app.data_loader import get_bundle, logo_branca_b64
from src.app.tab_carteira import render_tab_carteira
from src.app.tab_metodologia import render_tab_metodologia
from src.app.tab_simulador import render_tab_simulador

st.set_page_config(
    page_title="Caracterização Territorial da Carteira da São Paulo Parcerias",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Fira+Sans+Condensed:wght@600;700;800&family=Fira+Sans:ital,wght@0,300;0,400;0,500;0,600;0,700;0,800;1,600;1,700&display=swap');

    :root {
        --spp-orange: #F08200;
        --spp-orange-hover: #D97300;
        --spp-orange-soft: #FFF6EB;
        --spp-blue: #00506E;
        --spp-blue-soft: #EBF3F6;
        --bg-canvas: #F6F7F9;
        --bg-surface: #FFFFFF;
        --border-subtle: #E5E7EB;
        --text-primary: #111827;
        --text-muted: #64748B;
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Fira Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: var(--text-primary);
    }

    /* Espaçamento superior suficiente para não ser coberto pela barra fixa do Streamlit */
    .block-container {
        padding-top: 3.35rem;
        padding-bottom: 2rem;
        max-width: 1520px;
    }

    /* ── Topbar Institucional Laranja São Paulo (#F08200) ─────────────────── */
    .spp-topbar {
        position: relative;
        overflow: hidden;
        background-color: var(--spp-orange);
        color: #FFFFFF;
        padding: 0.85rem 1.5rem;
        border-radius: 11px;
        margin-bottom: 0.9rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        box-shadow: 0 3px 10px rgba(240, 130, 0, 0.20);
    }
    .spp-topbar-bg {
        position: absolute;
        right: 12%;
        top: -28px;
        height: 140px;
        opacity: 0.14;
        pointer-events: none;
    }
    .spp-topbar-left {
        display: flex;
        align-items: center;
        gap: 0.9rem;
        z-index: 1;
    }
    .spp-topbar-center {
        text-align: center;
        z-index: 1;
        flex: 1 1 auto;
    }
    .spp-topbar-title {
        font-family: 'Fira Sans', sans-serif;
        font-size: 1.28rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        color: #FFFFFF;
        line-height: 1.2;
    }
    .spp-topbar-sub {
        font-size: 0.92rem;
        font-weight: 500;
        color: rgba(255, 255, 255, 0.94);
        margin-top: 0.15rem;
    }
    .spp-topbar-right {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        z-index: 1;
    }
    .spp-topbar-sep {
        width: 1px;
        height: 24px;
        background: rgba(255, 255, 255, 0.35);
    }
    .spp-topbar-tag {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: rgba(255, 255, 255, 0.92);
    }

    /* ── Navegação Principal em Pill Bar (compatível com BaseWeb e React Aria) */
    .stTabs [data-baseweb="tab-list"],
    [data-testid="stTabs"] [data-baseweb="tab-list"],
    div[data-baseweb="tab-list"],
    div[role="tablist"] {
        gap: 0.25rem !important;
        background-color: #FFFFFF !important;
        border: 1px solid var(--spp-orange) !important;
        padding: 0.24rem !important;
        border-radius: 999px !important;
        margin-bottom: 0.9rem !important;
        width: fit-content !important;
        max-width: 100% !important;
        box-shadow: none !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] div[role="tablist"] [role="tab"] {
        padding: 0.34rem 0.85rem !important;
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
        padding-inline: 0.85rem !important;
        font-size: 0.82rem !important;
    }
    .stTabs [data-baseweb="tab"],
    [data-testid="stTabs"] [data-baseweb="tab"],
    button[data-baseweb="tab"],
    [data-testid="stTabs"] [data-testid="stTab"],
    div[role="tablist"] [role="tab"] {
        border-radius: 999px !important;
        padding: 0.42rem 1.2rem !important;
        padding-left: 1.2rem !important;
        padding-right: 1.2rem !important;
        padding-inline: 1.2rem !important;
        margin: 0 !important;
        min-height: 0 !important;
        height: auto !important;
        font-family: 'Fira Sans', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        color: var(--text-primary) !important;
        background-color: transparent !important;
        border: none !important;
        border-bottom: 0px solid transparent !important;
        transition: all 0.15s ease !important;
        box-shadow: none !important;
    }
    .stTabs [data-baseweb="tab"]::before,
    .stTabs [data-baseweb="tab"]::after,
    div[role="tablist"] [role="tab"]::before,
    div[role="tablist"] [role="tab"]::after {
        display: none !important;
        content: none !important;
        border: none !important;
        height: 0 !important;
    }
    .stTabs [data-baseweb="tab"]:hover,
    [data-testid="stTabs"] [data-baseweb="tab"]:hover,
    button[data-baseweb="tab"]:hover,
    [data-testid="stTabs"] [data-testid="stTab"]:hover,
    div[role="tablist"] [role="tab"]:hover {
        background-color: var(--spp-orange-soft) !important;
        color: var(--spp-orange) !important;
    }
    .stTabs [aria-selected="true"],
    [data-testid="stTabs"] [aria-selected="true"],
    button[data-baseweb="tab"][aria-selected="true"],
    [data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
    div[role="tablist"] [role="tab"][aria-selected="true"] {
        background-color: var(--spp-orange) !important;
        color: #FFFFFF !important;
        border-radius: 999px !important;
        border: none !important;
        border-bottom: 0px solid transparent !important;
    }
    .stTabs [data-baseweb="tab-highlight"],
    [data-testid="stTabs"] [data-baseweb="tab-highlight"],
    div[data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"],
    div[data-baseweb="tab-border"],
    .react-aria-SelectionIndicator,
    [data-testid="stTab"] .react-aria-SelectionIndicator {
        display: none !important;
        height: 0 !important;
        background-color: transparent !important;
        border: none !important;
    }

    /* ── Cards / Painéis Flutuantes Brancos ───────────────────────────────── */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-subtle) !important;
        border-radius: 14px !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }

    /* Botões estilo pill (Mapa das Parcerias) */
    .stButton > button,
    [data-testid="stPopover"] > div > button,
    [data-testid="stPopover"] button {
        border-radius: 999px !important;
        font-family: 'Fira Sans', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.86rem !important;
        transition: all 0.15s ease;
    }
    .stButton > button[kind="primary"] {
        background-color: var(--spp-orange) !important;
        border-color: var(--spp-orange) !important;
        color: #FFFFFF !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: var(--spp-orange-hover) !important;
        border-color: var(--spp-orange-hover) !important;
    }
    .stDownloadButton > button {
        border-radius: 999px !important;
        border-color: var(--spp-blue) !important;
        color: var(--spp-blue) !important;
        font-weight: 600 !important;
    }
    .stDownloadButton > button:hover {
        background-color: var(--spp-blue-soft) !important;
    }

    /* ── Segmented Controls em Pill Bar arredondada (todas as páginas) ────── */
    [data-baseweb="button-group"],
    [data-testid="stBaseButtonGroup"] {
        background-color: #FFFFFF !important;
        border: 1px solid var(--spp-orange) !important;
        border-radius: 999px !important;
        padding: 0.2rem !important;
        gap: 0.22rem !important;
    }
    [data-baseweb="button-group"] button,
    [data-testid="stBaseButtonGroup"] button,
    button[kind="segmented_control"],
    button[kind="segmented_controlActive"] {
        border-radius: 999px !important;
        border: none !important;
        font-family: 'Fira Sans', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.84rem !important;
        padding: 0.34rem 0.9rem !important;
        transition: all 0.15s ease !important;
        box-shadow: none !important;
    }
    button[kind="segmented_control"] {
        background-color: transparent !important;
        color: var(--text-primary) !important;
    }
    button[kind="segmented_control"]:hover {
        background-color: var(--spp-orange-soft) !important;
        color: var(--spp-orange) !important;
    }
    button[kind="segmented_controlActive"],
    [data-baseweb="button-group"] button[aria-checked="true"],
    [data-baseweb="button-group"] button[aria-pressed="true"],
    [data-testid="stBaseButtonGroup"] button[aria-checked="true"],
    [data-testid="stBaseButtonGroup"] button[aria-pressed="true"] {
        background-color: var(--spp-orange) !important;
        color: #FFFFFF !important;
    }

    /* ── Componentes Customizados do Design System SPP ────────────────────── */
    .spp-section-label {
        font-family: 'Fira Sans', sans-serif;
        font-size: 0.98rem;
        font-weight: 700;
        font-style: italic;
        color: var(--spp-orange);
        margin: 0.25rem 0 0.5rem 0;
    }
    .spp-section-label-blue {
        font-family: 'Fira Sans', sans-serif;
        font-size: 0.98rem;
        font-weight: 700;
        color: var(--spp-blue);
        margin: 0.2rem 0 0.45rem 0;
    }
    .spp-highlight-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 0.65rem 0.85rem;
        margin-bottom: 0.55rem;
        text-align: center;
    }
    .spp-highlight-title {
        font-size: 0.78rem;
        font-weight: 600;
        color: #374151;
        margin-bottom: 0.2rem;
    }
    .spp-highlight-value {
        font-family: 'Fira Sans', sans-serif;
        font-size: 1.02rem;
        font-weight: 700;
        font-style: italic;
        color: var(--spp-orange);
        line-height: 1.25;
    }
    .spp-highlight-sub {
        font-size: 0.75rem;
        color: var(--text-muted);
        margin-top: 0.18rem;
    }
    .spp-kpi-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.48rem 0.25rem;
        border-bottom: 1px solid #F1F5F9;
    }
    .spp-kpi-row:last-child {
        border-bottom: none;
    }
    .spp-kpi-label {
        font-size: 0.84rem;
        font-weight: 700;
        color: #1F2937;
        line-height: 1.25;
    }
    .spp-kpi-value {
        font-family: 'Fira Sans Condensed', 'Fira Sans', sans-serif;
        font-size: 1.55rem;
        font-weight: 800;
        color: var(--spp-orange);
        line-height: 1.0;
        white-space: nowrap;
        margin-left: 0.5rem;
    }
    .spp-kpi-value-blue {
        font-family: 'Fira Sans Condensed', 'Fira Sans', sans-serif;
        font-size: 1.45rem;
        font-weight: 800;
        color: var(--spp-blue);
        line-height: 1.0;
        white-space: nowrap;
        margin-left: 0.5rem;
    }

    /* Métricas nativas alinhadas à paleta SPP */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid var(--border-subtle);
        border-radius: 11px;
        padding: 0.7rem 0.95rem;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        color: var(--text-muted) !important;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    [data-testid="stMetricValue"] {
        font-family: 'Fira Sans Condensed', 'Fira Sans', sans-serif !important;
        font-size: 1.55rem !important;
        font-weight: 800 !important;
        color: var(--spp-blue) !important;
    }

    h2, h3, h4 {
        font-family: 'Fira Sans', sans-serif !important;
        color: var(--spp-blue) !important;
        letter-spacing: -0.01em;
    }

    /* ── Estilos da Apresentação Executiva (Aba 3 · Metodologia) ──────────── */
    .pres-stage {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 16px;
        padding: 1.55rem 1.85rem 1.45rem 1.85rem;
        box-shadow: 0 6px 22px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.9rem;
    }
    .pres-kicker {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--spp-orange);
        background: var(--spp-orange-soft);
        border: 1px solid #FCD9B6;
        border-radius: 999px;
        padding: 0.22rem 0.72rem;
        margin-bottom: 0.55rem;
    }
    .pres-title {
        font-family: 'Fira Sans', sans-serif;
        font-size: 1.65rem;
        font-weight: 800;
        color: var(--spp-blue);
        line-height: 1.18;
        letter-spacing: -0.015em;
        margin: 0 0 0.45rem 0;
    }
    .pres-subtitle {
        font-size: 1.02rem;
        color: #475569;
        line-height: 1.5;
        margin: 0 0 1.1rem 0;
        max-width: 960px;
    }
    .pres-kpi-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-top: 4px solid var(--spp-orange);
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        height: 100%;
    }
    .pres-kpi-num {
        font-family: 'Fira Sans Condensed', 'Fira Sans', sans-serif;
        font-size: 2.05rem;
        font-weight: 800;
        color: var(--spp-blue);
        line-height: 1.05;
    }
    .pres-kpi-label {
        font-size: 0.88rem;
        font-weight: 700;
        color: #1E293B;
        margin-top: 0.28rem;
    }
    .pres-kpi-sub {
        font-size: 0.80rem;
        color: #64748B;
        margin-top: 0.14rem;
        line-height: 1.35;
    }
    .pres-callout {
        background: linear-gradient(90deg, #EBF3F6 0%, #F8FAFC 100%);
        border-left: 5px solid var(--spp-blue);
        border-radius: 10px;
        padding: 0.9rem 1.15rem;
        font-size: 0.96rem;
        color: #0F172A;
        line-height: 1.5;
        margin-top: 0.9rem;
    }
    .pres-callout-orange {
        background: linear-gradient(90deg, #FFF6EB 0%, #FFFDF9 100%);
        border-left: 5px solid var(--spp-orange);
        border-radius: 10px;
        padding: 0.9rem 1.15rem;
        font-size: 0.95rem;
        color: #431407;
        line-height: 1.5;
        margin-top: 0.9rem;
    }
    .pres-product-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        height: 100%;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }
    .pres-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 0.2rem 0.62rem;
        border-radius: 999px;
        margin-bottom: 0.5rem;
    }
    .pres-list {
        margin: 0.55rem 0 0 0;
        padding-left: 1.15rem;
        color: #334155;
        font-size: 0.94rem;
        line-height: 1.55;
    }
    .pres-list li {
        margin-bottom: 0.42rem;
    }
    .pres-progress-track {
        width: 100%;
        height: 5px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
        margin: 0.45rem 0 0.85rem 0;
    }
    .pres-progress-fill {
        height: 100%;
        background: linear-gradient(90deg, var(--spp-blue) 0%, var(--spp-orange) 100%);
        border-radius: 999px;
        transition: width 0.25s ease;
    }
</style>
"""

CHEVRON_SVG = (
    '<svg class="spp-topbar-bg" viewBox="0 0 220 140" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M40 5 L15 35 L55 75 L25 110 L25 138" stroke="white" stroke-width="2.2"/>'
    '<path d="M95 25 L135 65 L105 100 L105 138" stroke="white" stroke-width="2.2"/>'
    '<path d="M150 25 L190 65 L160 100 L160 138" stroke="white" stroke-width="2.2"/>'
    '</svg>'
)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Pré-carrega o bundle uma única vez (cacheado via @st.cache_resource)
    get_bundle()

    b64_spp = logo_branca_b64("Logo_spp.png")
    b64_insper = logo_branca_b64("Logo_Insper.png")

    logo_spp_html = (
        f'<img src="data:image/png;base64,{b64_spp}" alt="SP Parcerias" style="height:30px; width:auto; display:block;" />'
        if b64_spp
        else '<span style="font-weight:800;font-size:1.1rem;">spparcerias</span>'
    )
    logo_insper_html = (
        f'<img src="data:image/png;base64,{b64_insper}" alt="Insper" style="height:22px; width:auto; display:block;" />'
        if b64_insper
        else '<span style="font-weight:700;">Insper</span>'
    )

    topbar_html = (
        f'<div class="spp-topbar">'
        f'{CHEVRON_SVG}'
        f'<div class="spp-topbar-left">{logo_spp_html}</div>'
        f'<div class="spp-topbar-center">'
        f'<div class="spp-topbar-title">Caracterização Territorial da Carteira da São Paulo Parcerias</div>'
        f'<div class="spp-topbar-sub">Vitório Aflalo</div>'
        f'</div>'
        f'<div class="spp-topbar-right">'
        f'<span class="spp-topbar-tag">Capstone</span>'
        f'<span class="spp-topbar-sep"></span>'
        f'{logo_insper_html}'
        f'</div>'
        f'</div>'
    )
    st.markdown(topbar_html, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(
        [
            "Mapa da Carteira",
            "Simulador de Terreno",
            "Metodologia",
        ]
    )

    with tab1:
        render_tab_carteira()

    with tab2:
        render_tab_simulador()

    with tab3:
        render_tab_metodologia()


if __name__ == "__main__":
    main()
