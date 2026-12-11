# -*- coding: utf-8 -*-
"""Aba 2 — Simulador de Terreno (Produto 2 — Layout Map-First estilo SPP)."""

from __future__ import annotations

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from shapely.geometry import Point
from streamlit_folium import st_folium

from src.app.data_loader import (
    CLUSTER_COLORS_K4,
    CLUSTER_DESCRIPTIONS_K4,
    FEATURE_META,
    MAP_STYLES,
    SPP_BLUE,
    SPP_ORANGE,
    criar_mapa_base,
    criar_poligono_bacia_wgs84,
    formatar_valor,
    get_bundle,
    get_camadas,
    get_carteira_completa,
    render_explicacao_leigo,
)
from src.features.calcular_bacias_spp import (
    OFFSET_THRESHOLD_M,
    TARGET_CRS,
    WALK_DISTANCE_M,
    extrair_features_ponto,
)
from src.models.inference import inferir_features

DEFAULT_LAT = -23.5503
DEFAULT_LON = -46.6339
DIVISA_THRESHOLD = 0.80


def _init_state() -> None:
    st.session_state.setdefault("sim_lat", DEFAULT_LAT)
    st.session_state.setdefault("sim_lon", DEFAULT_LON)
    st.session_state.setdefault("sim_area_m2", 0.0)
    st.session_state.setdefault("sim_last_click", None)
    st.session_state.setdefault("sim_result", None)
    st.session_state.setdefault("sim_auto_run", True)
    st.session_state.setdefault("sim_run_pending", False)
    st.session_state.setdefault("sim_error_msg", None)
    st.session_state.setdefault("sim_contorno_sp", True)

    pending = st.session_state.pop("sim_pending_click", None)
    if pending is not None:
        st.session_state["sim_lat"] = float(np.clip(pending[0], -24.10, -23.30))
        st.session_state["sim_lon"] = float(np.clip(pending[1], -46.90, -46.30))


def _executar_simulacao(lat: float, lon: float, area_m2: float) -> tuple[dict | None, str | None]:
    bundle = get_bundle()
    camadas = get_camadas()
    df_carteira, _ = get_carteira_completa()

    r_off = round(float(np.sqrt(max(float(area_m2 or 0.0), 0.0) / np.pi)), 2)
    pt_utm = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs(TARGET_CRS).iloc[0]
    poly_outer = pt_utm.buffer(r_off + WALK_DISTANCE_M)
    poly_check = poly_outer.difference(pt_utm.buffer(r_off)) if r_off > OFFSET_THRESHOLD_M else poly_outer
    sp_union = camadas.get("sp_union")
    if sp_union is not None and (not poly_check.intersects(sp_union) or poly_check.intersection(sp_union).area <= 1.0):
        return None, (
            "O ponto selecionado está fora dos limites do Município de São Paulo "
            "(nenhum setor censitário da capital na bacia de 15 min). "
            "Clique dentro da área delimitada pelo contorno de São Paulo."
        )

    try:
        feats = extrair_features_ponto(lat, lon, area_m2, camadas)
    except (ValueError, KeyError):
        return None, (
            "Não foi possível extrair indicadores válidos para esta coordenada "
            "(sem interseção suficiente com a malha censitária de São Paulo)."
        )

    area_coberta = float(feats.get("area_coberta_sp_km2", 0.0) or 0.0)
    area_bacia = float(feats.get("area_bacia_km2", 0.0) or 0.0)
    feature_cols = bundle["feature_cols"]
    valores_modelo = [feats.get(c, np.nan) for c in feature_cols]

    if area_coberta <= 0.0 or any(pd.isna(v) for v in valores_modelo):
        return None, (
            "O ponto informado não possui cobertura válida nos setores censitários de São Paulo."
        )

    res = inferir_features(bundle, feats[feature_cols], top_n=3)

    viz_enriquecidos = []
    for v in res["vizinhos_reais"]:
        match = df_carteira[df_carteira["id_ativo"] == v["id_ativo"]]
        item = dict(v)
        if not match.empty:
            r = match.iloc[0]
            item["lat"] = float(r["lat"])
            item["lon"] = float(r["lon"])
            item["tipologia"] = r["tipologia"]
            item["ppp_modali"] = r["ppp_modali"]
            item["renda_media_15min"] = float(r["renda_media_15min"])
            item["valor_m2_terreno_iptu_15min"] = (
                float(r["valor_m2_terreno_iptu_15min"])
                if pd.notna(r["valor_m2_terreno_iptu_15min"])
                else np.nan
            )
        viz_enriquecidos.append(item)

    bacia_geojson, r_offset_m = criar_poligono_bacia_wgs84(lat, lon, area_m2)
    pct_cobertura_sp = float(np.clip(area_coberta / area_bacia, 0.0, 1.0)) if area_bacia > 0 else 0.0

    feats_dict = {c: float(feats[c]) for c in feature_cols}
    val_iptu = feats.get("valor_m2_terreno_iptu_15min", np.nan)
    feats_dict["valor_m2_terreno_iptu_15min"] = float(val_iptu) if pd.notna(val_iptu) else np.nan

    return (
        {
            "lat": float(lat),
            "lon": float(lon),
            "area_m2": float(area_m2),
            "r_offset_m": float(r_offset_m),
            "area_bacia_km2": area_bacia,
            "area_coberta_sp_km2": area_coberta,
            "pct_cobertura_sp": pct_cobertura_sp,
            "populacao_15min": int(feats.get("populacao_15min", 0) or 0),
            "bacia_geojson": bacia_geojson,
            "inferencia": res,
            "vizinhos": viz_enriquecidos,
            "features": feats_dict,
        },
        None,
    )


def _make_safe_tooltip(html_body: str) -> folium.Tooltip:
    """Tooltip no padrão SPP (largura definida via CSS global do mapa, direction='auto')."""
    return folium.Tooltip(html_body, direction="auto", sticky=True)


def _construir_mapa_simulador(
    lat: float,
    lon: float,
    sim: dict | None,
    estilo_mapa: str = "Mapa Vetorial",
    mostrar_contorno_sp: bool = True,
) -> folium.Map:
    zoom = 13 if sim is not None else 11
    m = criar_mapa_base(
        lat,
        lon,
        zoom=zoom,
        estilo=estilo_mapa,
        mostrar_contorno_sp=mostrar_contorno_sp,
    )

    if sim is not None:
        nome_c = sim["inferencia"]["nome_cluster"]
        cor = CLUSTER_COLORS_K4.get(nome_c, SPP_BLUE)

        # Polígono não-interativo para cliques dentro da bacia registrarem novas coordenadas
        folium.GeoJson(
            sim["bacia_geojson"],
            name="Bacia de 15 min",
            style_function=lambda _, c=cor: {
                "fillColor": c,
                "color": c,
                "weight": 2.5,
                "fillOpacity": 0.24,
                "interactive": False,
            },
        ).add_to(m)

        # Marcadores numerados (#1, #2, #3) dos 3 ativos mais semelhantes em perfil
        for idx, v in enumerate(sim["vizinhos"], start=1):
            if "lat" in v and "lon" in v:
                cor_v = CLUSTER_COLORS_K4.get(v["nome_k4"], SPP_BLUE)
                folium.Marker(
                    location=[v["lat"], v["lon"]],
                    icon=folium.DivIcon(
                        html=(
                            f"<div style='width:24px;height:24px;border-radius:50%;"
                            f"background:{cor_v};color:#FFFFFF;border:2px solid #111827;"
                            f"display:flex;align-items:center;justify-content:center;"
                            f"font-weight:700;font-size:12px;font-family:Fira Sans,sans-serif;"
                            f"box-shadow:0 1px 4px rgba(0,0,0,0.35);'>{idx}</div>"
                        ),
                        icon_size=(24, 24),
                        icon_anchor=(12, 12),
                    ),
                    tooltip=_make_safe_tooltip(
                        f"<b>#{idx} {v['ppp']}</b><br>"
                        f"Parceria: {v['Parceria']}<br>"
                        f"Cluster: {v['nome_k4']}"
                    ),
                ).add_to(m)

        tipo_geom = "Anel de entorno" if sim["r_offset_m"] > 30 else "Círculo 1.000 m"
        folium.Marker(
            location=[sim["lat"], sim["lon"]],
            tooltip=_make_safe_tooltip(
                f"<b>Terreno Simulado</b><br>"
                f"Cluster: {nome_c}<br>"
                f"Bacia: {tipo_geom} ({sim['area_bacia_km2']:.2f} km²)<br>"
                f"Cobertura em SP: {sim['pct_cobertura_sp'] * 100:.1f}%"
            ),
            icon=folium.Icon(color="black", icon="star", prefix="fa"),
        ).add_to(m)

        if abs(lat - sim["lat"]) > 1e-5 or abs(lon - sim["lon"]) > 1e-5:
            folium.Marker(
                location=[lat, lon],
                tooltip=_make_safe_tooltip(
                    f"Novo ponto ({lat:.5f}, {lon:.5f}) — clique em Simular Terreno"
                ),
                icon=folium.Icon(color="orange", icon="map-pin", prefix="fa"),
            ).add_to(m)
    else:
        folium.Marker(
            location=[lat, lon],
            tooltip=_make_safe_tooltip(f"Ponto selecionado ({lat:.5f}, {lon:.5f})"),
            icon=folium.Icon(color="orange", icon="map-pin", prefix="fa"),
        ).add_to(m)

    return m


def _tabela_comparativa(sim: dict, df_carteira: pd.DataFrame) -> pd.DataFrame:
    nome_cluster = sim["inferencia"]["nome_cluster"]
    df_cluster = df_carteira[df_carteira["nome_k4"] == nome_cluster]
    feats = sim["features"]

    linhas = []
    for meta in FEATURE_META:
        col = meta["col"]
        val_sim = feats.get(col, np.nan)
        med_cluster = float(df_cluster[col].mean()) if col in df_cluster.columns else np.nan
        med_carteira = float(df_carteira[col].mean()) if col in df_carteira.columns else np.nan

        if pd.notna(val_sim) and pd.notna(med_cluster) and med_cluster != 0:
            delta_pct = (val_sim - med_cluster) / abs(med_cluster) * 100.0
            delta_str = f"{delta_pct:+.1f}%".replace(".", ",")
        else:
            delta_str = "—"

        label_limpo = meta["label"].replace(" (IPTU 2026 — Externo)", " (IPTU 2026)")
        pilar_limpo = "Mercado Imobiliário" if meta["externo"] else meta["pilar"]

        linhas.append(
            {
                "Pilar": pilar_limpo,
                "Indicador": label_limpo,
                "Terreno Simulado": formatar_valor(val_sim, meta["fmt"]),
                "Média do Cluster": formatar_valor(med_cluster, meta["fmt"]),
                "Média Carteira SPP": formatar_valor(med_carteira, meta["fmt"]),
                "Δ vs. Cluster": delta_str,
            }
        )
    return pd.DataFrame(linhas)


def _grafico_desvio_relativo(sim: dict, df_carteira: pd.DataFrame) -> go.Figure:
    nome_cluster = sim["inferencia"]["nome_cluster"]
    df_cluster = df_carteira[df_carteira["nome_k4"] == nome_cluster]
    feats = sim["features"]

    labels, deltas, cores = [], [], []
    for meta in FEATURE_META:
        col = meta["col"]
        v = feats.get(col, np.nan)
        m = float(df_cluster[col].mean()) if col in df_cluster.columns else np.nan
        if pd.notna(v) and pd.notna(m) and m != 0:
            d = float(np.clip((v - m) / abs(m) * 100.0, -100.0, 200.0))
        else:
            d = 0.0
        labels.append(meta["label"].replace(" (IPTU 2026 — Externo)", " (IPTU 2026)"))
        deltas.append(d)
        cores.append(SPP_BLUE if d >= 0 else SPP_ORANGE)

    fig = go.Figure(
        go.Bar(
            x=deltas,
            y=labels,
            orientation="h",
            marker_color=cores,
            text=[f"{d:+.0f}%" for d in deltas],
            textposition="outside",
            hovertemplate="%{y}: <b>%{x:+.1f}%</b> vs. média do cluster<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#374151", line_width=1.4)
    fig.update_layout(
        xaxis=dict(
            title="Desvio em relação à média do cluster (%)",
            ticksuffix="%",
            showgrid=True,
            gridcolor="#F1F5F9",
        ),
        yaxis=dict(autorange="reversed", title=""),
        height=310,
        margin=dict(l=8, r=36, t=14, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Fira Sans, sans-serif", color="#111827"),
    )
    return fig


@st.fragment
def _render_detalhamento_simulador(sim: dict, df_carteira: pd.DataFrame) -> None:
    """Bloco detalhado isolado em fragmento para não recarregar o mapa Folium ao trocar sub-abas."""
    with st.container(border=True):
        st.markdown('<div class="spp-section-label-blue">Detalhamento do Terreno Simulado</div>', unsafe_allow_html=True)
        t_ind, t_viz, t_dev = st.tabs(
            [
                "Indicadores Territoriais",
                "3 Ativos Mais Semelhantes",
                "Desvio vs. Média do Cluster (%)",
            ]
        )

        with t_ind:
            df_comp = _tabela_comparativa(sim, df_carteira)
            st.dataframe(
                df_comp,
                width="stretch",
                hide_index=True,
                column_config={
                    "Δ vs. Cluster": st.column_config.TextColumn(
                        "Δ vs. Cluster",
                        help=(
                            "Diferença percentual do terreno simulado em relação à média dos ativos "
                            "pertencentes ao mesmo cluster territorial. Valores positivos indicam "
                            "acima da média do grupo; negativos, abaixo."
                        ),
                    ),
                },
            )

        with t_viz:
            df_viz = pd.DataFrame(
                [
                    {
                        "#": i,
                        "Ativo SPP Mais Semelhante": v["ppp"],
                        "Parceria": v["Parceria"],
                        "Tipologia": v.get("tipologia", "—"),
                        "Modalidade": v.get("ppp_modali", "—"),
                        "Cluster": v["nome_k4"],
                        "Renda Média": formatar_valor(v.get("renda_media_15min"), "brl"),
                        "Valor m² IPTU": formatar_valor(v.get("valor_m2_terreno_iptu_15min"), "brl_m2"),
                    }
                    for i, v in enumerate(sim["vizinhos"], start=1)
                ]
            )
            st.dataframe(df_viz, width="stretch", hide_index=True)
            st.caption(
                "Ativos da carteira SPP com perfil socioeconômico, demográfico, de mobilidade e de "
                "uso do solo mais próximo ao terreno simulado (marcadores 1, 2 e 3 no mapa)."
            )

        with t_dev:
            st.plotly_chart(_grafico_desvio_relativo(sim, df_carteira), width="stretch")


def render_tab_simulador() -> None:
    _init_state()
    render_explicacao_leigo(contexto="simulador")

    # Layout Map-First em 3 zonas: Parâmetros (esq) | Mapa Principal (centro) | Destaques (dir)
    col_ctrl, col_map, col_dest = st.columns([0.95, 1.95, 1.10], gap="medium")

    with col_ctrl:
        with st.container(border=True):
            st.markdown('<div class="spp-section-label">Parâmetros</div>', unsafe_allow_html=True)

            st.toggle(
                "Simular ao clicar no mapa",
                key="sim_auto_run",
                help="Executa o diagnóstico automaticamente a cada clique no mapa.",
            )

            c_lat, c_lon = st.columns(2)
            with c_lat:
                lat_val = st.number_input(
                    "Latitude",
                    min_value=-24.10,
                    max_value=-23.30,
                    step=0.0005,
                    format="%.5f",
                    key="sim_lat",
                )
            with c_lon:
                lon_val = st.number_input(
                    "Longitude",
                    min_value=-46.90,
                    max_value=-46.30,
                    step=0.0005,
                    format="%.5f",
                    key="sim_lon",
                )

            area_val = st.number_input(
                "Área do terreno (m²)",
                min_value=0.0,
                max_value=5_000_000.0,
                step=500.0,
                format="%.0f",
                key="sim_area_m2",
                help="0 = ponto puro (círculo 1.000 m). Acima de ~2.830 m² (raio > 30 m), aplica anel de entorno.",
            )

            r_preview = np.sqrt(max(area_val, 0.0) / np.pi)
            if r_preview > 30.0:
                st.caption(
                    f"Anel: r interno {r_preview:,.0f} m · externo {r_preview + 1000:,.0f} m".replace(",", ".")
                )
            else:
                st.caption("Círculo pontual de 1.000 m (15 min a pé)")

            simular_clicked = st.button("Simular Terreno", type="primary", width="stretch")
            if st.button("Limpar seleção", width="stretch"):
                st.session_state["sim_result"] = None
                st.session_state["sim_error_msg"] = None
                st.rerun()

            st.markdown('<div class="spp-section-label" style="margin-top:0.75rem;">Aparência</div>', unsafe_allow_html=True)
            mostrar_contorno = st.checkbox(
                "Contorno do Município de SP",
                key="sim_contorno_sp",
            )

            deve_rodar = simular_clicked or st.session_state.pop("sim_run_pending", False)
            if deve_rodar:
                with st.spinner("Calculando bacia de 15 min..."):
                    resultado, err = _executar_simulacao(lat_val, lon_val, area_val)
                st.session_state["sim_error_msg"] = err
                if resultado is not None:
                    st.session_state["sim_result"] = resultado

            if st.session_state.get("sim_error_msg"):
                st.error(st.session_state["sim_error_msg"])

    with col_map:
        with st.container(border=True):
            estilo_mapa = st.radio(
                "Estilo do mapa",
                options=MAP_STYLES,
                horizontal=True,
                key="sim_estilo_mapa",
                label_visibility="collapsed",
            )
            sim = st.session_state.get("sim_result")
            mapa = _construir_mapa_simulador(
                lat_val,
                lon_val,
                sim,
                estilo_mapa=estilo_mapa,
                mostrar_contorno_sp=mostrar_contorno,
            )
            map_out = st_folium(
                mapa,
                width=None,
                height=475,
                key=f"mapa_simulador_{estilo_mapa}_{mostrar_contorno}",
                returned_objects=["last_clicked"],
            )

            if sim is not None:
                cor_leg = CLUSTER_COLORS_K4.get(sim["inferencia"]["nome_cluster"], SPP_BLUE)
                st.markdown(
                    f"""
                    <div style="display:flex; flex-wrap:wrap; gap:12px; align-items:center;
                                font-size:0.78rem; color:#475569; margin-top:-0.25rem;">
                        <span><strong>★</strong> Terreno + bacia 15 min</span>
                        <span style="display:inline-flex; align-items:center; gap:4px;">
                            <span style="width:17px;height:17px;border-radius:50%;background:{cor_leg};
                                         color:#FFF;border:1.5px solid #111827;display:inline-flex;
                                         align-items:center;justify-content:center;font-size:10px;font-weight:700;">1</span>
                            <span style="width:17px;height:17px;border-radius:50%;background:{cor_leg};
                                         color:#FFF;border:1.5px solid #111827;display:inline-flex;
                                         align-items:center;justify-content:center;font-size:10px;font-weight:700;">2</span>
                            <span style="width:17px;height:17px;border-radius:50%;background:{cor_leg};
                                         color:#FFF;border:1.5px solid #111827;display:inline-flex;
                                         align-items:center;justify-content:center;font-size:10px;font-weight:700;">3</span>
                            3 mais semelhantes em perfil
                        </span>
                        <span style="color:#00506E;">--- Divisa SP</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.caption("Clique em qualquer ponto dentro do contorno de São Paulo para simular.")

            # Sincroniza cliques repetidos no mapa
            clicked = map_out.get("last_clicked") if map_out else None
            if clicked is not None:
                click_pair = (round(clicked["lat"], 6), round(clicked["lng"], 6))
                if click_pair != st.session_state.get("sim_last_click"):
                    st.session_state["sim_last_click"] = click_pair
                    st.session_state["sim_pending_click"] = click_pair
                    if st.session_state.get("sim_auto_run", True):
                        st.session_state["sim_run_pending"] = True
                    st.rerun()

    # ── Painel Direito: Destaques (título fixo, sem abas) ─────────────────────
    sim = st.session_state.get("sim_result")
    with col_dest:
        with st.container(border=True):
            st.markdown('<div class="spp-section-label">★ Destaques</div>', unsafe_allow_html=True)
            if sim is None:
                st.markdown(
                    """
                    <div class="spp-highlight-card" style="padding:1.25rem 0.9rem;">
                        <div class="spp-highlight-title">Nenhum terreno simulado</div>
                        <div class="spp-highlight-sub" style="margin-top:0.4rem; line-height:1.5;">
                            Clique em qualquer ponto de São Paulo no mapa ou informe as coordenadas
                            à esquerda para visualizar o perfil territorial e os indicadores da bacia de 15 min.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                res = sim["inferencia"]
                nome_k4 = res["nome_cluster"]
                cor_k4 = CLUSTER_COLORS_K4.get(nome_k4, SPP_BLUE)

                st.markdown(
                    f"""
                    <div class="spp-highlight-card" style="border-left: 5px solid {cor_k4}; text-align:left;">
                        <div class="spp-highlight-title">Cluster Territorial Principal</div>
                        <div class="spp-highlight-value" style="color:{cor_k4}; font-size:1.1rem;">
                            {nome_k4}
                        </div>
                        <div class="spp-highlight-sub" style="line-height:1.45; margin-top:0.25rem;">
                            {CLUSTER_DESCRIPTIONS_K4.get(nome_k4, "")}
                        </div>
                    </div>
                    <div style="margin-top:0.45rem;">
                        <div class="spp-kpi-row">
                            <span class="spp-kpi-label">População (15 min)</span>
                            <span class="spp-kpi-value-blue">{formatar_valor(sim['populacao_15min'], 'int_br')}</span>
                        </div>
                        <div class="spp-kpi-row">
                            <span class="spp-kpi-label">Renda Média</span>
                            <span class="spp-kpi-value-blue">{formatar_valor(sim['features']['renda_media_15min'], 'brl')}</span>
                        </div>
                        <div class="spp-kpi-row">
                            <span class="spp-kpi-label">Valor m² IPTU</span>
                            <span class="spp-kpi-value">{formatar_valor(sim['features']['valor_m2_terreno_iptu_15min'], 'brl_m2')}</span>
                        </div>
                        <div class="spp-kpi-row">
                            <span class="spp-kpi-label">Distância a Trilhos</span>
                            <span class="spp-kpi-value-blue">{formatar_valor(sim['features']['dist_estacao_alta_cap_m'], 'meters')}</span>
                        </div>
                        <div class="spp-kpi-row">
                            <span class="spp-kpi-label">% População em Vulnerabilidade</span>
                            <span class="spp-kpi-value-blue">{formatar_valor(sim['features']['prop_pop_alta_vulnerabilidade_15min'], 'pct1')}</span>
                        </div>
                        <div class="spp-kpi-row">
                            <span class="spp-kpi-label">Cobertura em SP</span>
                            <span class="spp-kpi-value">{sim['pct_cobertura_sp'] * 100:.0f}%</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if sim is None:
        return

    # ── Faixa de Alertas Automáticos (somente quando acionados) ───────────────
    res = sim["inferencia"]
    ood_status = res["ood_status"]

    if ood_status == "FORA_DO_DOMINIO":
        st.error(
            f"**Alerta Out-of-Distribution:** este terreno possui perfil urbano muito distinto "
            f"do histórico conhecido da carteira SPP (D² = {res['ood_d2']:.2f}; p = {res['ood_p_valor']:.4f}). "
            "Interprete o cluster com cautela."
        )
    elif ood_status == "LIMITE_ESTATISTICO":
        st.warning(
            f"**Atenção — Limite do Histórico da Carteira:** este terreno situa-se na borda do perfil "
            f"observado na carteira SPP (D² = {res['ood_d2']:.2f}; p = {res['ood_p_valor']:.4f})."
        )

    if sim["pct_cobertura_sp"] < DIVISA_THRESHOLD:
        st.warning(
            f"**Alerta de Divisa Municipal:** apenas **{sim['pct_cobertura_sp'] * 100:.1f}%** da bacia "
            f"({sim['area_coberta_sp_km2']:.2f} de {sim['area_bacia_km2']:.2f} km²) está dentro do Município "
            "de São Paulo (< 80%). As densidades foram normalizadas estritamente pela área coberta na capital."
        )

    # ── Detalhamento do Terreno Simulado (isolado em @st.fragment) ────────────
    df_carteira, _ = get_carteira_completa()
    _render_detalhamento_simulador(sim, df_carteira)
