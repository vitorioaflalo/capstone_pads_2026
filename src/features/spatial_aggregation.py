# -*- coding: utf-8 -*-
"""
Módulo de Agregação Espacial de Atributos por Polígonos Territoriais.
Agrega camadas temáticas diretamente nos polígonos das unidades territoriais.
"""

import geopandas as gpd
import pandas as pd
import numpy as np

def count_points_in_territory(points_gdf: gpd.GeoDataFrame, territory_gdf: gpd.GeoDataFrame) -> pd.Series:
    """Retorna a contagem de pontos contidos no interior de cada polígono territorial."""
    if points_gdf.empty or territory_gdf.empty:
        return pd.Series(0, index=territory_gdf.index)
    joined = gpd.sjoin(points_gdf, territory_gdf, how="inner", predicate="within")
    counts = joined.groupby('index_right').size()
    return pd.Series(territory_gdf.index.map(counts), index=territory_gdf.index).fillna(0).astype(int)

def compute_commercial_ratio(quadras_gdf: gpd.GeoDataFrame, territory_gdf: gpd.GeoDataFrame) -> pd.Series:
    """
    Calcula a proporção exata de área (m²) de quadras comerciais e de serviços
    intersectadas em cada polígono territorial (alinhado com calcular_bacias_spp.py).
    """
    if quadras_gdf.empty or territory_gdf.empty:
        return pd.Series(0.0, index=territory_gdf.index)

    quadras = quadras_gdf.copy()
    quadras['is_comercial'] = quadras['tx_uso_h_p'].str.contains('Comércio', case=False, na=False).astype(int)

    terr = territory_gdf[['geometry']].copy()
    terr['_terr_idx'] = territory_gdf.index

    over = gpd.overlay(quadras[['is_comercial', 'geometry']], terr, how='intersection')
    if over.empty:
        return pd.Series(0.0, index=territory_gdf.index)

    over['area_m2'] = over.geometry.area
    over['area_com_m2'] = over['area_m2'] * over['is_comercial']
    grouped = over.groupby('_terr_idx').agg(
        area_total=('area_m2', 'sum'),
        area_com=('area_com_m2', 'sum'),
    )
    ratio = (grouped['area_com'] / grouped['area_total'].replace(0, np.nan)).fillna(0.0)
    return pd.Series(territory_gdf.index.map(ratio), index=territory_gdf.index).fillna(0.0)

