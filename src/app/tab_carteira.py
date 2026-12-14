# -*- coding: utf-8 -*-
"""Aba 1 — Mapa da Carteira (Produto 1 — Inspirado no Mapa das Parcerias SPP)."""

from __future__ import annotations

import folium
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from src.app.data_loader import (
    CLUSTER_COLORS_K4,
    CLUSTER_ORDER_K4,
    FEATURE_META,
    MAP_STYLES,
    SPP_BLUE,
    SPP_ORANGE,
    build_bacias_feature_collection,
    criar_mapa_base,
    formatar_valor,
    get_carteira_completa,
    render_explicacao_leigo,
)

# Labels para exibição horizontal limpa no eixo X (sem rotação)
CLUSTER_LABELS_2L = {
    "Centro Comercial": "Centro Comercial",
    "Regiões de Alta Renda": "Regiões de<br>Alta Renda",
    "Periferias Densas": "Periferias<br>Densas",
    "Extremos do Município": "Extremos do<br>Município",
}
CLUSTER_ORDER_2L = [CLUSTER_LABELS_2L[c] for c in CLUSTER_ORDER_K4]
CLUSTER_COLORS_2L = {CLUSTER_LABELS_2L[k]: v for k, v in CLUSTER_COLORS_K4.items()}


def _section_title_with_help(titulo: str, help_text: str) -> None:
    """Título azul SPP acompanhado de ícone circular `?` com tooltip explicativo."""
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:7px; margin:0.15rem 0 0.55rem 0;">
            <span class="spp-section-label-blue" style="margin:0;">{titulo}</span>
            <span title="{help_text}"
                  style="display:inline-flex; align-items:center; justify-content:center;
                         width:18px; height:18px; border-radius:50%; border:1.5px solid #64748B;
                         color:#64748B; font-size:11px; font-weight:700; cursor:help;
                         user-select:none;">?</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _limpar_filtros_carteira() -> None:
    for k in (
        "cart_sel_clusters",
        "cart_sel_tipologias",
        "cart_sel_equipamentos",
        "cart_sel_parcerias",
        "cart_sel_modalidades",
    ):
        st.session_state[k] = []


def _construir_mapa_carteira(
    df_filt: pd.DataFrame,
    gdf_bacias,
    mostrar_bacias: bool,
    estilo_mapa: str = "Mapa Vetorial",
    mostrar_contorno_sp: bool = True,
) -> folium.Map:
    center_lat = float(df_filt["lat"].mean()) if not df_filt.empty else -23.5505
    center_lon = float(df_filt["lon"].mean()) if not df_filt.empty else -46.6333

    m = criar_mapa_base(
        center_lat,
        center_lon,
        zoom=11,
        estilo=estilo_mapa,
        mostrar_contorno_sp=mostrar_contorno_sp,
    )

    # Camada única GeoJSON para todas as bacias filtradas (renderização rápida)
    if mostrar_bacias and not df_filt.empty:
        ids = set(df_filt["id_ativo"].tolist())
        fc = build_bacias_feature_collection(gdf_bacias, ids, "nome_k4", CLUSTER_COLORS_K4)
        folium.GeoJson(
            fc,
            name="Bacias de 15 min",
            style_function=lambda feat: {
                "fillColor": feat["properties"]["color"],
                "color": feat["properties"]["color"],
                "weight": 1.2,
                "fillOpacity": 0.14,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["ppp", "cluster"],
                aliases=["Equipamento:", "Cluster:"],
                sticky=False,
            ),
        ).add_to(m)

    for _, row in df_filt.iterrows():
        cor = CLUSTER_COLORS_K4.get(row["nome_k4"], "#64748B")
        tooltip_html = (
            f"<b>{row['ppp']}</b><br>"
            f"<b>Cluster:</b> {row['nome_k4']}<br>"
            f"<b>Parceria:</b> {row['Parceria']}<br>"
            f"<b>Modalidade:</b> {row['ppp_modali']}<br>"
            f"<b>Renda média:</b> {formatar_valor(row['renda_media_15min'], 'brl')}<br>"
            f"<b>Valor m² IPTU:</b> {formatar_valor(row['valor_m2_terreno_iptu_15min'], 'brl_m2')}<br>"
            f"<b>% Pop. em Vulnerabilidade:</b> {formatar_valor(row['prop_pop_alta_vulnerabilidade_15min'], 'pct1')}<br>"
            f"<b>Dist. Trilhos:</b> {formatar_valor(row['dist_estacao_alta_cap_m'], 'meters')}"
        )
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=7.5,
            color="#FFFFFF",
            weight=1.8,
            fill=True,
            fill_color=cor,
            fill_opacity=0.95,
            tooltip=folium.Tooltip(tooltip_html, direction="auto", sticky=True),
        ).add_to(m)

    return m


def _render_legenda_clusters(df_filt: pd.DataFrame) -> None:
    cont = df_filt["nome_k4"].value_counts().to_dict()
    itens = []
    for nome in CLUSTER_ORDER_K4:
        cor = CLUSTER_COLORS_K4[nome]
        n = cont.get(nome, 0)
        itens.append(
            f"<span style='display:inline-flex;align-items:center;margin-right:12px;font-size:0.78rem;color:#334155;'>"
            f"<span style='width:10px;height:10px;border-radius:50%;background:{cor};"
            f"display:inline-block;margin-right:5px;'></span><strong>{nome}</strong>"
            f"<span style='color:#64748B;margin-left:3px;'>({n})</span></span>"
        )
    st.markdown(
        f"<div style='margin: 0.1rem 0 0.45rem 0; line-height: 1.7;'>{''.join(itens)}</div>",
        unsafe_allow_html=True,
    )


def _preparar_tabela_export(df_filt: pd.DataFrame) -> pd.DataFrame:
    cols_tabela = [
        "id_ativo",
        "ppp",
        "Parceria",
        "tipologia",
        "ppp_modali",
        "nome_k4",
        "renda_media_15min",
        "valor_m2_terreno_iptu_15min",
        "prop_pop_alta_vulnerabilidade_15min",
        "densidade_demografica_hab_km2",
        "dist_estacao_alta_cap_m",
        "densidade_pontos_onibus_km2",
        "prop_area_con_comercial_iptu_15min",
        "densidade_equip_cultura_km2",
        "pct_cobertura_sp",
    ]
    df_tab = df_filt[cols_tabela].copy()
    df_tab["prop_pop_alta_vulnerabilidade_15min"] = (df_tab["prop_pop_alta_vulnerabilidade_15min"] * 100).round(1)
    df_tab["prop_area_con_comercial_iptu_15min"] = (df_tab["prop_area_con_comercial_iptu_15min"] * 100).round(1)
    df_tab["pct_cobertura_sp"] = (df_tab["pct_cobertura_sp"] * 100).round(1)
    return df_tab.rename(
        columns={
            "id_ativo": "ID",
            "ppp": "Equipamento",
            "tipologia": "Tipologia",
            "ppp_modali": "Modalidade",
            "nome_k4": "Cluster",
            "renda_media_15min": "Renda Média (R$)",
            "valor_m2_terreno_iptu_15min": "Valor m² IPTU (R$)",
            "prop_pop_alta_vulnerabilidade_15min": "% Pop. em Vulnerabilidade",
            "densidade_demografica_hab_km2": "Densidade (hab/km²)",
            "dist_estacao_alta_cap_m": "Dist. Trilhos (m)",
            "densidade_pontos_onibus_km2": "Ônibus (/km²)",
            "prop_area_con_comercial_iptu_15min": "Comércio IPTU (%)",
            "densidade_equip_cultura_km2": "Cultura (/km²)",
            "pct_cobertura_sp": "Cobertura SP (%)",
        }
    )


@st.fragment
def _render_painel_analitico_carteira(df_filt: pd.DataFrame) -> None:
    """Painel de gráficos isolado em @st.fragment para interação instantânea sem recarregar o mapa."""
    with st.container(border=True):
        _section_title_with_help(
            "Análise Comparativa da Carteira",
            "Esta análise é atualizada dinamicamente de acordo com os filtros selecionados no painel à esquerda.",
        )
        t_dist, t_ind, t_mat_mod, t_mat_tip = st.tabs(
            [
                "Distribuição × Modalidade",
                "Indicadores por Cluster",
                "Matriz Cluster × Modalidade",
                "Matriz Cluster × Tipologia",
            ]
        )

        df_viz = df_filt.copy()
        df_viz["cluster_2l"] = df_viz["nome_k4"].map(CLUSTER_LABELS_2L)

        with t_dist:
            quebra = st.radio(
                "Quebra de composição",
                options=["Sem quebra", "Modalidade Contratual"],
                horizontal=True,
                key="carteira_quebra_barras",
                label_visibility="collapsed",
            )
            if quebra == "Sem quebra":
                contagem = (
                    df_viz["cluster_2l"]
                    .value_counts()
                    .reindex(CLUSTER_ORDER_2L, fill_value=0)
                    .reset_index()
                )
                contagem.columns = ["Cluster", "Ativos"]
                fig_bar = px.bar(
                    contagem,
                    x="Cluster",
                    y="Ativos",
                    color="Cluster",
                    color_discrete_map=CLUSTER_COLORS_2L,
                    text="Ativos",
                )
                fig_bar.update_traces(
                    textposition="outside",
                    textangle=0,
                    cliponaxis=False,
                    texttemplate="<b>%{text}</b>",
                    textfont=dict(size=15, color="#111827", family="Fira Sans, sans-serif"),
                )
                fig_bar.update_layout(showlegend=False)
            else:
                agrup = df_viz.groupby(["cluster_2l", "ppp_modali"], as_index=False).size()
                agrup.columns = ["Cluster", "Modalidade Contratual", "Ativos"]
                fig_bar = px.bar(
                    agrup,
                    x="Cluster",
                    y="Ativos",
                    color="Modalidade Contratual",
                    category_orders={"Cluster": CLUSTER_ORDER_2L},
                    text="Ativos",
                    color_discrete_sequence=[SPP_BLUE, SPP_ORANGE, "#3895B8", "#A64B00"],
                )
                fig_bar.update_traces(
                    textposition="inside",
                    textangle=0,
                    insidetextanchor="middle",
                    constraintext="none",
                    texttemplate="<b>%{text}</b>",
                    textfont=dict(size=13.5, color="#FFFFFF", family="Fira Sans, sans-serif"),
                )

            max_y = int(df_viz["cluster_2l"].value_counts().max()) if not df_viz.empty else 10
            fig_bar.update_layout(
                xaxis=dict(title="", tickangle=0, tickfont=dict(size=13.5, color="#111827")),
                yaxis=dict(
                    title="Nº de Ativos",
                    title_font=dict(size=13),
                    tickfont=dict(size=12),
                    range=[0, max_y * 1.22],
                    gridcolor="#F1F5F9",
                ),
                height=445,
                margin=dict(l=16, r=16, t=42, b=58),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Fira Sans, sans-serif", color="#111827"),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.03,
                    xanchor="left",
                    x=0,
                    title="",
                    font=dict(size=12.5),
                ),
            )
            st.plotly_chart(fig_bar, width="stretch")

        with t_ind:
            opcoes_ind = {
                m["label"].replace(" (IPTU 2026, Externo)", " (IPTU 2026)"): m for m in FEATURE_META
            }
            ind_label = st.selectbox(
                "Indicador territorial para comparação",
                options=list(opcoes_ind.keys()),
                index=1,
                key="carteira_ind_box",
            )
            meta_sel = opcoes_ind[ind_label]
            df_plot = df_viz.copy()
            y_col = meta_sel["col"]
            y_title = f"{ind_label} ({meta_sel['unidade']})"
            if meta_sel["fmt"] == "pct1":
                df_plot["_y_plot"] = df_plot[y_col] * 100.0
                y_col_plot = "_y_plot"
            else:
                y_col_plot = y_col

            fig_box = px.box(
                df_plot,
                x="cluster_2l",
                y=y_col_plot,
                color="cluster_2l",
                color_discrete_map=CLUSTER_COLORS_2L,
                category_orders={"cluster_2l": CLUSTER_ORDER_2L},
                points="all",
                hover_name="ppp",
                hover_data={"Parceria": True, "tipologia": True, "cluster_2l": False},
            )
            fig_box.update_layout(
                showlegend=False,
                xaxis=dict(title="", tickangle=0, tickfont=dict(size=13.5, color="#111827")),
                yaxis=dict(title=y_title, title_font=dict(size=13), tickfont=dict(size=12), gridcolor="#F1F5F9"),
                height=430,
                margin=dict(l=16, r=16, t=22, b=54),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Fira Sans, sans-serif", color="#111827"),
            )
            st.plotly_chart(fig_box, width="stretch")

        with t_mat_mod:
            ct_mod = pd.crosstab(df_viz["ppp_modali"], df_viz["cluster_2l"]).reindex(
                columns=CLUSTER_ORDER_2L, fill_value=0
            )
            fig_heat_mod = px.imshow(
                ct_mod,
                text_auto=True,
                aspect="auto",
                color_continuous_scale=[[0.0, "#F8FAFC"], [0.45, "#B7D9E4"], [1.0, SPP_BLUE]],
                labels=dict(x="", y="Modalidade Contratual", color="Ativos"),
            )
            fig_heat_mod.update_traces(textfont=dict(size=14, family="Fira Sans, sans-serif"))
            fig_heat_mod.update_layout(
                xaxis=dict(tickangle=0, tickfont=dict(size=13, color="#111827")),
                yaxis=dict(tickfont=dict(size=12.5, color="#111827")),
                height=400,
                margin=dict(l=12, r=12, t=20, b=46),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Fira Sans, sans-serif", color="#111827"),
            )
            st.plotly_chart(fig_heat_mod, width="stretch")
            st.caption(
                "Cruzamento entre os perfis territoriais e a modalidade contratual dos equipamentos no recorte atual."
            )

        with t_mat_tip:
            ct_tip = pd.crosstab(df_viz["tipologia"], df_viz["cluster_2l"]).reindex(
                columns=CLUSTER_ORDER_2L, fill_value=0
            )
            fig_heat_tip = px.imshow(
                ct_tip,
                text_auto=True,
                aspect="auto",
                color_continuous_scale=[[0.0, "#FFF6EB"], [0.45, "#F9B86B"], [1.0, SPP_ORANGE]],
                labels=dict(x="", y="Tipologia", color="Ativos"),
            )
            fig_heat_tip.update_traces(textfont=dict(size=14, family="Fira Sans, sans-serif"))
            fig_heat_tip.update_layout(
                xaxis=dict(tickangle=0, tickfont=dict(size=13, color="#111827")),
                yaxis=dict(tickfont=dict(size=12.5, color="#111827")),
                height=430,
                margin=dict(l=12, r=12, t=20, b=46),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Fira Sans, sans-serif", color="#111827"),
            )
            st.plotly_chart(fig_heat_tip, width="stretch")
            st.caption(
                "Cruzamento entre os perfis territoriais e a tipologia dos equipamentos, útil para identificar padrões de presença e lacunas na carteira."
            )


def render_tab_carteira() -> None:
    render_explicacao_leigo(contexto="carteira")
    df, gdf_bacias = get_carteira_completa()

    st.session_state.setdefault("cart_sel_clusters", [])
    st.session_state.setdefault("cart_sel_tipologias", [])
    st.session_state.setdefault("cart_sel_equipamentos", [])
    st.session_state.setdefault("cart_sel_parcerias", [])
    st.session_state.setdefault("cart_sel_modalidades", [])
    st.session_state.setdefault("cart_mostrar_bacias", False)
    st.session_state.setdefault("cart_contorno_sp", True)

    # Layout 3 colunas estilo Mapa das Parcerias: Filtros/Downloads | Mapa | Destaques
    col_filt, col_map, col_dest = st.columns([0.95, 1.95, 1.10], gap="medium")

    with col_filt:
        with st.container(border=True):
            f_tab, d_tab = st.tabs(["Filtros", "Downloads"])

            with f_tab:
                st.markdown('<div class="spp-section-label">Filtros</div>', unsafe_allow_html=True)

                sel_clusters = st.multiselect(
                    "Cluster Territorial",
                    options=CLUSTER_ORDER_K4,
                    key="cart_sel_clusters",
                    placeholder="Todos os clusters",
                )
                sel_tipologias = st.multiselect(
                    "Tipologia",
                    options=sorted(df["tipologia"].dropna().unique().tolist()),
                    key="cart_sel_tipologias",
                    placeholder="Todas as tipologias",
                )
                sel_equipamentos = st.multiselect(
                    "Equipamento",
                    options=sorted(df["ppp"].dropna().unique().tolist()),
                    key="cart_sel_equipamentos",
                    placeholder="Todos os equipamentos",
                )
                sel_parcerias = st.multiselect(
                    "Parceria",
                    options=sorted(df["Parceria"].dropna().unique().tolist()),
                    key="cart_sel_parcerias",
                    placeholder="Todas as parcerias",
                )
                sel_modalidades = st.multiselect(
                    "Modalidade",
                    options=sorted(df["ppp_modali"].dropna().unique().tolist()),
                    key="cart_sel_modalidades",
                    placeholder="Todas as modalidades",
                )

                st.button(
                    "Remover filtros",
                    on_click=_limpar_filtros_carteira,
                    width="stretch",
                )

                st.markdown('<div class="spp-section-label" style="margin-top:0.65rem;">Aparência</div>', unsafe_allow_html=True)
                mostrar_bacias = st.checkbox(
                    "Exibir bacias de 15 min",
                    key="cart_mostrar_bacias",
                )
                mostrar_contorno = st.checkbox(
                    "Contorno do Município de SP",
                    key="cart_contorno_sp",
                )

    mask = pd.Series(True, index=df.index)
    if sel_clusters:
        mask &= df["nome_k4"].isin(sel_clusters)
    if sel_tipologias:
        mask &= df["tipologia"].isin(sel_tipologias)
    if sel_equipamentos:
        mask &= df["ppp"].isin(sel_equipamentos)
    if sel_parcerias:
        mask &= df["Parceria"].isin(sel_parcerias)
    if sel_modalidades:
        mask &= df["ppp_modali"].isin(sel_modalidades)

    df_filt = df[mask].copy()
    df_tab = _preparar_tabela_export(df_filt) if not df_filt.empty else pd.DataFrame()

    # Preenche aba Downloads no painel esquerdo
    with col_filt:
        with d_tab:
            st.markdown('<div class="spp-section-label">Exportar Dados</div>', unsafe_allow_html=True)
            if df_filt.empty:
                st.caption("Nenhum ativo no recorte atual para exportar.")
            else:
                csv_ativos = df_tab.to_csv(sep=";", decimal=",", index=False).encode("utf-8-sig")
                st.download_button(
                    label=f"Base de ativos ({len(df_tab)} · CSV)",
                    data=csv_ativos,
                    file_name=f"carteira_spp_{len(df_tab)}_ativos.csv",
                    mime="text/csv",
                    width="stretch",
                )

                resumo_cl = (
                    df_filt.groupby("nome_k4", as_index=False)
                    .agg(
                        ativos=("id_ativo", "count"),
                        renda_media=("renda_media_15min", "mean"),
                        valor_m2_iptu=("valor_m2_terreno_iptu_15min", "mean"),
                        pct_vulnerabilidade=("prop_pop_alta_vulnerabilidade_15min", lambda s: s.mean() * 100),
                        dist_trilhos_m=("dist_estacao_alta_cap_m", "mean"),
                    )
                    .round(1)
                )
                csv_res = resumo_cl.to_csv(sep=";", decimal=",", index=False).encode("utf-8-sig")
                st.download_button(
                    label="Resumo por Cluster (CSV)",
                    data=csv_res,
                    file_name="resumo_clusters_spp.csv",
                    mime="text/csv",
                    width="stretch",
                )
                st.caption("Arquivos em formato CSV (UTF-8, separador ';').")

    with col_map:
        with st.container(border=True):
            estilo_carteira = st.radio(
                "Estilo do mapa",
                options=MAP_STYLES,
                horizontal=True,
                key="carteira_estilo_mapa",
                label_visibility="collapsed",
            )
            if df_filt.empty:
                st.warning("Nenhum ativo encontrado com a combinação de filtros selecionada.")
            else:
                _render_legenda_clusters(df_filt)
                mapa = _construir_mapa_carteira(
                    df_filt,
                    gdf_bacias,
                    mostrar_bacias,
                    estilo_mapa=estilo_carteira,
                    mostrar_contorno_sp=mostrar_contorno,
                )
                map_height = 568
                st_folium(
                    mapa,
                    width=None,
                    height=map_height,
                    key=f"mapa_carteira_h{map_height}_{mostrar_bacias}_{mostrar_contorno}_{len(df_filt)}_{estilo_carteira}",
                    returned_objects=[],
                )

    with col_dest:
        with st.container(border=True):
            st.markdown('<div class="spp-section-label" style="margin-bottom:0.85rem;">★ Destaques</div>', unsafe_allow_html=True)
            if df_filt.empty:
                st.caption("Ajuste os filtros ao lado para visualizar os indicadores do recorte.")
            else:
                top_cluster = df_filt["nome_k4"].value_counts().idxmax()
                top_cluster_n = int(df_filt["nome_k4"].value_counts().max())
                cor_top = CLUSTER_COLORS_K4.get(top_cluster, SPP_ORANGE)

                top_mod = df_filt["ppp_modali"].value_counts().idxmax()
                top_mod_pct = df_filt["ppp_modali"].value_counts(normalize=True).max() * 100

                st.markdown(
                    f"""
                    <div style="display:flex; flex-direction:column; justify-content:space-between; min-height:656px;">
                        <div>
                            <div class="spp-highlight-card" style="border-left: 4px solid {cor_top}; padding: 1.1rem 1rem; margin-bottom: 1.0rem;">
                                <div class="spp-highlight-title" style="font-size:0.9rem; margin-bottom:0.35rem;">Cluster predominante</div>
                                <div class="spp-highlight-value" style="color:{cor_top}; font-size:1.28rem;">{top_cluster}</div>
                                <div class="spp-highlight-sub" style="font-size:0.86rem; margin-top:0.3rem;">{top_cluster_n} de {len(df_filt)} ativos ({top_cluster_n/len(df_filt)*100:.0f}%)</div>
                            </div>
                            <div class="spp-highlight-card" style="padding: 1.1rem 1rem; margin-bottom: 0.6rem;">
                                <div class="spp-highlight-title" style="font-size:0.9rem; margin-bottom:0.35rem;">Modalidade predominante</div>
                                <div class="spp-highlight-value" style="font-size:1.22rem;">{top_mod}</div>
                                <div class="spp-highlight-sub" style="font-size:0.86rem; margin-top:0.3rem;">{top_mod_pct:.0f}% dos ativos</div>
                            </div>
                        </div>
                        <div style="display:flex; flex-direction:column; justify-content:space-between; flex:1; padding-top:0.45rem;">
                            <div class="spp-kpi-row" style="padding:1.08rem 0.35rem;">
                                <span class="spp-kpi-label" style="font-size:0.95rem;">Ativos no recorte</span>
                                <span class="spp-kpi-value" style="font-size:1.72rem;">{len(df_filt)}</span>
                            </div>
                            <div class="spp-kpi-row" style="padding:1.08rem 0.35rem;">
                                <span class="spp-kpi-label" style="font-size:0.95rem;">Parcerias</span>
                                <span class="spp-kpi-value" style="font-size:1.72rem;">{df_filt['Parceria'].nunique()}</span>
                            </div>
                            <div class="spp-kpi-row" style="padding:1.08rem 0.35rem;">
                                <span class="spp-kpi-label" style="font-size:0.95rem;">Renda Média</span>
                                <span class="spp-kpi-value-blue" style="font-size:1.62rem;">{formatar_valor(df_filt['renda_media_15min'].mean(), 'brl')}</span>
                            </div>
                            <div class="spp-kpi-row" style="padding:1.08rem 0.35rem;">
                                <span class="spp-kpi-label" style="font-size:0.95rem;">Valor m² IPTU</span>
                                <span class="spp-kpi-value" style="font-size:1.72rem;">{formatar_valor(df_filt['valor_m2_terreno_iptu_15min'].mean(), 'brl_m2')}</span>
                            </div>
                            <div class="spp-kpi-row" style="padding:1.08rem 0.35rem;">
                                <span class="spp-kpi-label" style="font-size:0.95rem;">% População em Vulnerabilidade</span>
                                <span class="spp-kpi-value-blue" style="font-size:1.62rem;">{formatar_valor(df_filt['prop_pop_alta_vulnerabilidade_15min'].mean(), 'pct1')}</span>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if df_filt.empty:
        return

    # ── Análise Comparativa da Carteira (isolada em @st.fragment) ─────────────
    _render_painel_analitico_carteira(df_filt)

    # ── Base Completa dos Ativos ──────────────────────────────────────────────
    with st.container(border=True):
        _section_title_with_help(
            "Base Completa dos Ativos",
            "Esta tabela reflete os filtros selecionados no painel à esquerda.",
        )
        st.dataframe(
            df_tab,
            width="stretch",
            hide_index=True,
            height=380,
            column_config={
                "Renda Média (R$)": st.column_config.NumberColumn(format="R$ %.0f"),
                "Valor m² IPTU (R$)": st.column_config.NumberColumn(format="R$ %.0f"),
                "% Pop. em Vulnerabilidade": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                "Comércio IPTU (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                "Dist. Trilhos (m)": st.column_config.NumberColumn(format="%.0f m"),
                "Cobertura SP (%)": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )
