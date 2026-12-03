# -*- coding: utf-8 -*-
"""
Módulo de Ingestão e Padronização de Dados Espaciais (GeoSampa e IBGE) — FONTE ÚNICA.
Responsável por carregar shapefiles e garantir o CRS métrico SIRGAS 2000 / UTM 23S (EPSG:31983).
Usado por `consolidar_ibge.py` e `calcular_bacias_spp.py` (V6.1).
"""

import geopandas as gpd
import pandas as pd

TARGET_CRS = "EPSG:31983"


def load_and_project(file_path: str, target_crs: str = TARGET_CRS) -> gpd.GeoDataFrame:
    """Carrega uma base espacial e converte seu CRS para o CRS de referência."""
    gdf = gpd.read_file(file_path)
    if gdf.crs != target_crs:
        gdf = gdf.to_crs(target_crs)
    return gdf


def filtrar_operando(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Filtro defensivo: mantém apenas estações com `tx_situaca == 'OPERANDO'` (se a coluna existir)."""
    if "tx_situaca" in gdf.columns:
        gdf = gdf[gdf["tx_situaca"].astype(str).str.upper() == "OPERANDO"].copy()
    return gdf


def load_metro(metro_path: str = "data/metro/estacao_metro/estacao_metro_v2.shp") -> gpd.GeoDataFrame:
    """Carrega as estações de Metrô OPERANDO projetadas em EPSG:31983."""
    return filtrar_operando(load_and_project(metro_path))


def load_trem(trem_path: str = "data/trem/estacao_trem/estacao_trem_v2.shp") -> gpd.GeoDataFrame:
    """Carrega as estações de Trem / CPTM OPERANDO projetadas em EPSG:31983."""
    return filtrar_operando(load_and_project(trem_path))


def load_alta_capacidade() -> gpd.GeoDataFrame:
    """Metrô + Trem OPERANDO (apenas geometria): fonte única de transporte de alta capacidade."""
    return gpd.GeoDataFrame(
        pd.concat([load_metro()[["geometry"]], load_trem()[["geometry"]]], ignore_index=True),
        crs=TARGET_CRS,
    )


def load_onibus(onibus_path: str = "data/onibus/ponto_onibus/ponto_onibus.shp") -> gpd.GeoDataFrame:
    """Carrega os pontos de ônibus da SPTrans projetados em EPSG:31983."""
    return load_and_project(onibus_path)


def load_cultura() -> gpd.GeoDataFrame:
    """Bibliotecas + museus + espaços culturais (apenas geometria) em EPSG:31983."""
    base = "data/equipamentos_cultura"
    paths = [
        f"{base}/bibliotecas/equipamento_cultura_bibliotecas_v3.shp",
        f"{base}/museus/equipamento_cultura_museus_v3.shp",
        f"{base}/espacos_culturais/equipamento_cultura_espacos_culturais_v3.shp",
    ]
    return gpd.GeoDataFrame(
        pd.concat([load_and_project(p)[["geometry"]] for p in paths], ignore_index=True),
        crs=TARGET_CRS,
    )


def load_lotes_distrito(lote_shp_path: str) -> gpd.GeoDataFrame:
    """Carrega shapefile de lotes fiscais de um distrito específico projetado em EPSG:31983."""
    return load_and_project(lote_shp_path)


def load_land_use_quadras(
    uso_path: str = "data/uso_predominante_solo/uso_predominante_solo_2021_simples.shp",
) -> gpd.GeoDataFrame:
    """Carrega as quadras fiscais de uso predominante do solo."""
    return load_and_project(uso_path)


def load_setores_sp(
    ipvs_path: str = "data/ipvs/IPVS_2022.shp",
    target_crs: str = TARGET_CRS,
) -> gpd.GeoDataFrame:
    """Carrega os setores censitários do Município de São Paulo projetados em EPSG:31983."""
    gdf = gpd.read_file(ipvs_path)
    msp = gdf[gdf["CD_MUN"] == "3550308"].copy()
    if msp.crs != target_crs:
        msp = msp.to_crs(target_crs)
    return msp
