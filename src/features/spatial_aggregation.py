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
    return territory_gdf.index.map(counts).fillna(0).astype(int)

def compute_commercial_ratio(quadras_gdf: gpd.GeoDataFrame, territory_gdf: gpd.GeoDataFrame) -> pd.Series:
    """
    Calcula a proporção de quadras comerciais contidas/interceptadas em cada polígono territorial.
    """
    if quadras_gdf.empty or territory_gdf.empty:
        return pd.Series(0.0, index=territory_gdf.index)
        
    quadras = quadras_gdf.copy()
    quadras['is_comercial'] = quadras['tx_uso_h_p'].str.contains('Comércio', case=False, na=False).astype(int)
    
    # Cruzamento dos centróides das quadras com os polígonos territoriais
    quadras_pts = gpd.GeoDataFrame(
        {'is_comercial': quadras['is_comercial']},
        geometry=quadras.geometry.centroid,
        crs=quadras.crs
    )
    
    joined = gpd.sjoin(quadras_pts, territory_gdf, how='inner', predicate='within')
    grouped = joined.groupby('index_right')['is_comercial'].agg(['count', 'sum'])
    ratio = (grouped['sum'] / grouped['count']).fillna(0.0)
    return territory_gdf.index.map(ratio).fillna(0.0)

