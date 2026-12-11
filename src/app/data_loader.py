# -*- coding: utf-8 -*-
"""
Carregamento cacheado de modelos, camadas espaciais e dados da carteira SPP,
além do Design System oficial da São Paulo Parcerias S.A. (Manual de Marca V.01).
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from shapely.geometry import Point, mapping

from src.etl.load_spatial import load_setores_sp
from src.features.calcular_bacias_spp import (
    OFFSET_THRESHOLD_M,
    TARGET_CRS,
    WALK_DISTANCE_M,
    carregar_camadas,
)
from src.models.inference import carregar_bundle

GEOJSON_BACIAS_PATH = "artifacts/spatial/bacias_carteira_spp.geojson"

# Cores oficiais do Manual de Marca SPP (V.01 | 09/2023, p. 14)
SPP_ORANGE = "#F08200"
SPP_ORANGE_HOVER = "#D97300"
SPP_ORANGE_SOFT = "#FFF6EB"
SPP_BLUE = "#00506E"
SPP_BLUE_SOFT = "#EBF3F6"

# Ordem canônica de apresentação (do mais central/alta renda ao extremo periférico)
CLUSTER_ORDER_K4 = [
    "Centralidade Comercial e Conectividade",
    "Polos Consolidados de Alta Renda",
    "Periferias Urbanas Densas",
    "Extremos Desconectados e Mananciais",
]

# Paleta DataViz derivada diretamente das cores oficiais da marca SPP (#00506E e #F08200):
# 2 primeiros em tons de Azul Parcerias | 2 últimos em tons de Laranja São Paulo
CLUSTER_COLORS_K4 = {
    "Centralidade Comercial e Conectividade": "#00506E",  # Azul Parcerias (oficial)
    "Polos Consolidados de Alta Renda": "#3895B8",        # Azul Parcerias Claro
    "Periferias Urbanas Densas": "#F08200",               # Laranja São Paulo (oficial)
    "Extremos Desconectados e Mananciais": "#A64B00",     # Laranja Queimado (escuro)
}

CLUSTER_DESCRIPTIONS_K4 = {
    "Centralidade Comercial e Conectividade": (
        "Região central de altíssima acessibilidade sobre trilhos (média ~266 m), "
        "forte predominância comercial no IPTU (55%), maior valor venal do solo e ampla oferta cultural."
    ),
    "Polos Consolidados de Alta Renda": (
        "Bairros consolidados de maior renda domiciliar média (~R$ 9,3 mil), baixa vulnerabilidade "
        "(2,2% em IPVS 5–6), alto valor imobiliário e predominância histórica de Concessões Comuns."
    ),
    "Periferias Urbanas Densas": (
        "Alta densidade populacional (~15,2 mil hab/km²), forte dependência do transporte por ônibus, "
        "distância média de ~2,2 km aos trilhos, vulnerabilidade relevante (22%) e predomínio de PPPs/MROSCs."
    ),
    "Extremos Desconectados e Mananciais": (
        "Menor densidade habitacional (~7,4 mil hab/km²), maior distância a metrô/trem (~3,1 km), "
        "menor oferta de ônibus, maior concentração de vulnerabilidade (43% em IPVS 5–6) e predomínio de PPPs."
    ),
}

# Mapeamento dos 5 clusters do modelo secundário (kmeans_k5_secundario)
CLUSTER_NAMES_K5 = {
    0: "Centralidade Comercial e Conectividade",
    3: "Polos de Altíssima Renda",
    4: "Classe Média Consolidada",
    1: "Periferias Urbanas Densas",
    2: "Extremos Desconectados e Mananciais",
}

CLUSTER_ORDER_K5 = [
    "Centralidade Comercial e Conectividade",
    "Polos de Altíssima Renda",
    "Classe Média Consolidada",
    "Periferias Urbanas Densas",
    "Extremos Desconectados e Mananciais",
]

CLUSTER_COLORS_K5 = {
    "Centralidade Comercial e Conectividade": "#003B52",
    "Polos de Altíssima Renda": "#00506E",
    "Classe Média Consolidada": "#3895B8",
    "Periferias Urbanas Densas": "#F08200",
    "Extremos Desconectados e Mananciais": "#A64B00",
}

# Metadados das 7 variáveis do modelo + 1 variável externa (valor venal m² IPTU 2026)
FEATURE_META = [
    {
        "col": "densidade_demografica_hab_km2",
        "label": "Densidade Demográfica",
        "pilar": "Demografia",
        "unidade": "hab/km²",
        "fmt": "int_br",
        "externo": False,
    },
    {
        "col": "renda_media_15min",
        "label": "Renda Média Domiciliar",
        "pilar": "Socioeconomia",
        "unidade": "R$",
        "fmt": "brl",
        "externo": False,
    },
    {
        "col": "prop_pop_alta_vulnerabilidade_15min",
        "label": "% População em Vulnerabilidade",
        "pilar": "Socioeconomia",
        "unidade": "%",
        "fmt": "pct1",
        "externo": False,
    },
    {
        "col": "dist_estacao_alta_cap_m",
        "label": "Distância a Metrô / Trem",
        "pilar": "Mobilidade",
        "unidade": "m",
        "fmt": "meters",
        "externo": False,
    },
    {
        "col": "densidade_pontos_onibus_km2",
        "label": "Densidade de Paradas de Ônibus",
        "pilar": "Mobilidade",
        "unidade": "paradas/km²",
        "fmt": "dec1",
        "externo": False,
    },
    {
        "col": "prop_area_con_comercial_iptu_15min",
        "label": "Área Construída Comercial (IPTU 2026)",
        "pilar": "Uso do Solo / Cultura",
        "unidade": "%",
        "fmt": "pct1",
        "externo": False,
    },
    {
        "col": "densidade_equip_cultura_km2",
        "label": "Densidade de Equip. Culturais",
        "pilar": "Uso do Solo / Cultura",
        "unidade": "equip/km²",
        "fmt": "dec2",
        "externo": False,
    },
    {
        "col": "valor_m2_terreno_iptu_15min",
        "label": "Valor Venal m² Terreno (IPTU 2026 — Externo)",
        "pilar": "Validação Externa",
        "unidade": "R$/m²",
        "fmt": "brl_m2",
        "externo": True,
    },
]

# Presets rápidos para demonstração na Aba 1
PRESET_LOCATIONS = {
    "Personalizado (clique no mapa)": None,
    "Centro Histórico (Praça da Sé)": (-23.5503, -46.6339, 0.0),
    "Av. Paulista (MASP)": (-23.5614, -46.6559, 5000.0),
    "Itaquera (Zona Leste)": (-23.5422, -46.4712, 10000.0),
    "Parelheiros (Extremo Sul)": (-23.8266, -46.7279, 8000.0),
    "Divisa Municipal (Campo Limpo)": (-23.6490, -46.7590, 5000.0),
}

MAP_STYLES = ["Mapa Vetorial", "Mapa em Satélite"]


def formatar_valor(valor: float | None, fmt: str) -> str:
    """Formata números no padrão brasileiro (pt-BR)."""
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return "—"
    v = float(valor)
    if fmt == "brl":
        return f"R$ {v:,.0f}".replace(",", ".")
    if fmt == "brl_m2":
        return f"R$ {v:,.0f}/m²".replace(",", ".")
    if fmt == "pct1":
        return f"{v * 100:,.1f}%".replace(".", ",")
    if fmt == "meters":
        return f"{v:,.0f} m".replace(",", ".")
    if fmt == "int_br":
        return f"{v:,.0f}".replace(",", ".")
    if fmt == "dec1":
        return f"{v:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")
    if fmt == "dec2":
        return f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{v:.2f}"


def classificar_tipologia(parceria: str) -> str:
    """Deriva a tipologia do equipamento a partir da parceria."""
    p = str(parceria or "")
    if "Terminal" in p:
        return "Terminal de Ônibus"
    if "CEU" in p:
        return "CEU"
    if "Cemitério" in p:
        return "Cemitério"
    if "Parque" in p:
        return "Parque"
    if "Mercado" in p:
        return "Mercado Municipal"
    return "Cultural / Outros"


@st.cache_data(show_spinner=False)
def logo_branca_b64(path: str) -> str | None:
    """
    Converte logo PNG (fundo transparente) para versão monocromática branca pura
    conforme Manual de Marca SPP pág. 6 (uso sobre fundo Laranja São Paulo #F08200),
    sem sombras ou distorções.
    """
    p = Path(path)
    if not p.exists():
        return None
    img = Image.open(p).convert("RGBA")
    arr = np.array(img)
    # Preserva exatamente o canal alpha original; onde alpha > 0, pinta de branco puro
    white = np.zeros_like(arr)
    white[..., 0] = 255
    white[..., 1] = 255
    white[..., 2] = 255
    white[..., 3] = arr[..., 3]
    out_img = Image.fromarray(white, mode="RGBA")
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@st.cache_resource(show_spinner="Carregando modelo territorial (model_bundle.pkl)...")
def get_bundle() -> dict:
    """Carrega o bundle de modelos uma única vez por sessão do servidor."""
    return carregar_bundle()


@st.cache_resource(show_spinner="Carregando camadas espaciais de São Paulo (Censo 2022, GeoSampa e IPTU 2026)...")
def get_camadas() -> dict:
    """Carrega todas as camadas geoespaciais uma única vez (uso no simulador)."""
    return carregar_camadas()


@st.cache_data(show_spinner=False)
def get_contorno_sp_geojson() -> dict | None:
    """
    Gera e cacheia o contorno simplificado do Município de São Paulo em WGS84 (~15 KB)
    para exibição leve de divisa municipal nos mapas das Abas 1 e 2.
    """
    try:
        gdf_set = load_setores_sp()
        union_geom = gdf_set.geometry.union_all()
        contorno_wgs = (
            gpd.GeoSeries([union_geom], crs=TARGET_CRS)
            .to_crs("EPSG:4326")
            .simplify(0.0006, preserve_topology=True)
            .iloc[0]
        )
        return mapping(contorno_wgs)
    except Exception:
        return None


@st.cache_data(show_spinner="Carregando base consolidada da carteira SPP (106 ativos)...")
def get_carteira_completa() -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """
    Combina o GeoJSON das 106 bacias (com IPTU 2026 e cobertura SP) com a tabela de
    referência do bundle (clusters K=4, K=5, scores PCA e status OOD).
    Retorna (df_tabular, gdf_bacias_wgs84).
    """
    bundle = get_bundle()
    ref = bundle["referencia"].copy()
    gdf = gpd.read_file(GEOJSON_BACIAS_PATH)

    extra_cols = [
        "id_ativo",
        "area_declarada_m2",
        "r_offset_m",
        "area_bacia_km2",
        "area_coberta_sp_km2",
        "populacao_15min",
        "valor_m2_terreno_iptu_15min",
        "qtd_estacoes_alta_cap_15min",
        "qtd_pontos_onibus_entorno_15min",
        "qtd_equipamentos_cultura_entorno_15min",
        "ppp_conced",
        "ppp_invest",
    ]
    extra_cols = [c for c in extra_cols if c in gdf.columns]
    df = ref.merge(gdf[extra_cols], on="id_ativo", how="left")

    pc_cols = ["pca_dim_1", "pca_dim_2", "pca_dim_3"]
    df["cluster_k5"] = bundle["kmeans_k5_secundario"].predict(df[pc_cols].values)
    df["nome_k5"] = df["cluster_k5"].map(CLUSTER_NAMES_K5)

    df["tipologia"] = df["Parceria"].apply(classificar_tipologia)
    df["pct_cobertura_sp"] = (
        (df["area_coberta_sp_km2"] / df["area_bacia_km2"].replace(0, np.nan)).clip(0, 1)
    )

    pts_utm = gpd.GeoSeries(
        gpd.points_from_xy(df["coord_x_utm23s"], df["coord_y_utm23s"]),
        crs=TARGET_CRS,
    ).to_crs("EPSG:4326")
    df["lon"] = pts_utm.x.values
    df["lat"] = pts_utm.y.values

    gdf_wgs = gdf[["id_ativo", "geometry"]].to_crs("EPSG:4326").copy()
    gdf_wgs["geometry"] = gdf_wgs["geometry"].simplify(0.00015, preserve_topology=True)
    gdf_wgs = gdf_wgs.merge(
        df[["id_ativo", "ppp", "Parceria", "nome_k4", "nome_k5", "tipologia"]],
        on="id_ativo",
        how="left",
    )

    return df, gdf_wgs


def build_bacias_feature_collection(
    gdf_bacias: gpd.GeoDataFrame,
    ids_ativos: set[int],
    col_cluster: str,
    color_map: dict[str, str],
) -> dict:
    """
    Constrói uma única GeoJSON FeatureCollection para todas as bacias filtradas,
    permitindo renderização rápida em camada única no Folium.
    """
    gdf_sub = gdf_bacias[gdf_bacias["id_ativo"].isin(ids_ativos)]
    features = []
    for _, row in gdf_sub.iterrows():
        cor = color_map.get(row[col_cluster], "#64748B")
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(row["geometry"]),
                "properties": {
                    "ppp": str(row["ppp"]),
                    "cluster": str(row[col_cluster]),
                    "color": cor,
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def criar_poligono_bacia_wgs84(
    lat: float,
    lon: float,
    area_m2: float = 0.0,
    walk_dist: float = WALK_DISTANCE_M,
) -> tuple[dict, float]:
    """
    Constrói o polígono da bacia de 15 min (círculo ou anel quando r_offset > 30m)
    em EPSG:31983 e converte para GeoJSON (EPSG:4326).
    """
    area = float(area_m2 or 0.0)
    r_offset = round(float(np.sqrt(max(area, 0.0) / np.pi)), 2)

    pt_utm = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs(TARGET_CRS).iloc[0]
    poly_outer = pt_utm.buffer(r_offset + walk_dist)
    if r_offset > OFFSET_THRESHOLD_M:
        poly_bacia = poly_outer.difference(pt_utm.buffer(r_offset))
    else:
        poly_bacia = poly_outer

    poly_wgs = gpd.GeoSeries([poly_bacia], crs=TARGET_CRS).to_crs("EPSG:4326").iloc[0]
    return mapping(poly_wgs), r_offset


def criar_mapa_base(
    lat: float,
    lon: float,
    zoom: int = 11,
    estilo: str = "Mapa Vetorial",
    mostrar_contorno_sp: bool = True,
) -> folium.Map:
    """
    Cria mapa Folium no estilo escolhido (`Mapa Vetorial` ou `Mapa em Satélite`),
    com `max_native_zoom` configurado corretamente e contorno opcional do Município de SP.
    """
    m = folium.Map(
        location=[lat, lon],
        zoom_start=zoom,
        min_zoom=9,
        max_zoom=19,
        tiles=None,
        control_scale=True,
    )

    if estilo == "Mapa em Satélite":
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri, Maxar, Earthstar Geographics",
            name="Mapa em Satélite",
            max_native_zoom=18,
            max_zoom=19,
            show=True,
        ).add_to(m)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
            attr="Esri",
            name="Rótulos de Bairros e Vias",
            overlay=True,
            control=False,
            max_native_zoom=16,
            max_zoom=19,
            show=True,
        ).add_to(m)
    else:
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Esri, HERE, Garmin",
            name="Mapa Vetorial",
            max_native_zoom=16,
            max_zoom=19,
            show=True,
        ).add_to(m)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
            attr="Esri",
            name="Rótulos de Bairros e Vias",
            overlay=True,
            control=False,
            max_native_zoom=16,
            max_zoom=19,
            show=True,
        ).add_to(m)

    if mostrar_contorno_sp:
        contorno = get_contorno_sp_geojson()
        if contorno is not None:
            cor_borda = "#FFFFFF" if estilo == "Mapa em Satélite" else SPP_BLUE
            folium.GeoJson(
                contorno,
                name="Limite Município de São Paulo",
                style_function=lambda _, cb=cor_borda: {
                    "fillColor": "transparent",
                    "color": cb,
                    "weight": 1.6,
                    "dashArray": "5 4",
                    "fillOpacity": 0.0,
                    "interactive": False,
                },
            ).add_to(m)

    # Estilização dos tooltips do Leaflet no padrão visual SPP (borda laranja, largura legível)
    tooltip_css = folium.Element(
        """
        <style>
        .leaflet-tooltip {
            background-color: #FFFFFF !important;
            border: 2px solid #F08200 !important;
            border-radius: 10px !important;
            padding: 8px 12px !important;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.14) !important;
            color: #111827 !important;
            font-family: 'Fira Sans', -apple-system, sans-serif !important;
            font-size: 12.5px !important;
            line-height: 1.45 !important;
            min-width: 245px !important;
            max-width: 310px !important;
            white-space: normal !important;
        }
        .leaflet-tooltip-left::before { border-left-color: #F08200 !important; }
        .leaflet-tooltip-right::before { border-right-color: #F08200 !important; }
        .leaflet-tooltip-top::before { border-top-color: #F08200 !important; }
        .leaflet-tooltip-bottom::before { border-bottom-color: #F08200 !important; }
        </style>
        """
    )
    m.get_root().header.add_child(tooltip_css)

    return m


def render_explicacao_leigo(contexto: str = "carteira") -> None:
    """
    Exibe uma introdução curta e um guia expansível em linguagem simples (para leigos)
    explicando o objetivo da ferramenta, o conceito de agrupamento (clusters) e os 4 perfis.
    """
    if contexto == "carteira":
        resumo = (
            "Esta ferramenta analisa o entorno de até <strong>15 minutos a pé (1 km)</strong> dos "
            "<strong>106 equipamentos da carteira da São Paulo Parcerias</strong> e os organiza em "
            "<strong>4 perfis territoriais</strong> — grupos de locais com características urbanas "
            "semelhantes (renda, população, transporte, comércio e vulnerabilidade)."
        )
    else:
        resumo = (
            "Clique em qualquer ponto de São Paulo (ou informe as coordenadas) para avaliar o entorno "
            "de <strong>15 minutos a pé (1 km)</strong> de um novo terreno e descobrir em qual dos "
            "<strong>4 perfis territoriais</strong> da carteira SPP ele se encaixa — além dos "
            "<strong>3 projetos existentes mais parecidos</strong>."
        )

    st.markdown(
        f"<div style='font-size:0.9rem; color:#334155; margin:0 0 0.45rem 0; line-height:1.5;'>{resumo}</div>",
        unsafe_allow_html=True,
    )

    with st.expander("O que são esses 4 perfis (clusters) e de onde eles vieram?", expanded=False):
        c_o_que, c_como = st.columns(2, gap="medium")
        with c_o_que:
            st.markdown(
                """
                **Por que agrupar os terrenos?**  
                Dois equipamentos do mesmo tipo — como dois parques ou dois terminais de ônibus — podem
                estar inseridos em realidades urbanas completamente diferentes. Para apoiar decisões de
                concessões e PPPs com base em dados, analisamos tudo o que existe em um raio de
                **15 minutos de caminhada (~1 km)** ao redor de cada ativo usando bases públicas oficiais
                (*Censo IBGE 2022, IPVS/SEADE, GeoSampa, SPTrans e IPTU 2026*).
                """
            )
        with c_como:
            st.markdown(
                """
                **O que é um agrupamento (cluster)?**  
                Em vez de criar categorias manuais ou subjetivas, um método estatístico compara os
                **106 ativos da carteira SPP ao mesmo tempo** e reúne automaticamente aqueles que têm
                vizinhanças parecidas. Assim surgem **4 perfis objetivos** que ajudam a comparar
                projetos semelhantes e avaliar novos terrenos com o mesmo padrão.
                """
            )

        st.markdown(
            "<div style='font-size:0.84rem; font-weight:700; color:#00506E; margin:0.5rem 0 0.4rem 0;'>"
            "Os 4 perfis territoriais encontrados na carteira SPP:</div>",
            unsafe_allow_html=True,
        )

        perfis_simples = [
            (
                "Centralidade Comercial e Conectividade",
                "Região central com forte presença de comércio/serviços, metrô e trem muito próximos e ampla oferta cultural.",
            ),
            (
                "Polos Consolidados de Alta Renda",
                "Bairros consolidados com maior renda domiciliar, baixa vulnerabilidade social e alto valor imobiliário.",
            ),
            (
                "Periferias Urbanas Densas",
                "Bairros muito populosos, mais distantes do metrô/trem e com forte dependência do transporte por ônibus.",
            ),
            (
                "Extremos Desconectados e Mananciais",
                "Regiões mais afastadas, menor densidade habitacional, maior distância a trilhos e maior vulnerabilidade social.",
            ),
        ]
        cols = st.columns(4, gap="small")
        for col_ui, (nome, desc) in zip(cols, perfis_simples):
            cor = CLUSTER_COLORS_K4[nome]
            with col_ui:
                st.markdown(
                    f"""
                    <div style="background:#FFFFFF; border:1px solid #E5E7EB; border-top:4px solid {cor};
                                border-radius:9px; padding:0.65rem 0.75rem; height:100%;">
                        <div style="font-size:0.82rem; font-weight:700; color:{cor}; line-height:1.25; margin-bottom:0.25rem;">
                            {nome}
                        </div>
                        <div style="font-size:0.78rem; color:#4B5563; line-height:1.4;">
                            {desc}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

