# -*- coding: utf-8 -*-
"""
Exporta as camadas geoespaciais pré-processadas de São Paulo (EPSG:31983) em
formato GeoParquet compactado (`artifacts/spatial/camadas_simulador/`), permitindo
que o Simulador de Terreno funcione no Streamlit Cloud sem depender da pasta `data/`.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import geopandas as gpd

from src.features.calcular_bacias_spp import TARGET_CRS, carregar_camadas

OUT_DIR = Path("artifacts/spatial/camadas_simulador")


def exportar_camadas_simulador() -> None:
    t0 = time.time()
    print("-> Carregando camadas brutas a partir de data/ ...")
    cam = carregar_camadas(prefer_cache=False)
    print(f"   Camadas brutas carregadas em {time.time() - t0:.1f}s.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    uso_cols = [
        c
        for c in [
            "cd_setor_q",
            "is_comercial",
            "area_quadra_orig_m2",
            "area_con_total",
            "area_con_com",
            "valor_m2_terreno_iptu",
            "geometry",
        ]
        if c in cam["uso"].columns
    ]

    uso_slim = cam["uso"][uso_cols].copy()
    # Simplificação milimétrica (1 mm) remove vértices colineares preservando paridade exata
    # e reduz uso.parquet de ~58 MB para ~32 MB (abaixo do limite de 50 MB do GitHub)
    uso_slim["geometry"] = uso_slim.geometry.simplify(0.001, preserve_topology=True)

    datasets = {
        "setores": cam["setores"],
        "alta_cap": cam["alta_cap"][["geometry"]],
        "onibus": cam["onibus"][["geometry"]],
        "onibus_dedup": cam["onibus_dedup"][["geometry"]],
        "cultura": cam["cultura"][["geometry"]],
        "uso": uso_slim,
        "sp_union": gpd.GeoDataFrame(geometry=[cam["sp_union"]], crs=TARGET_CRS),
    }

    total_mb = 0.0
    for nome, gdf in datasets.items():
        path = OUT_DIR / f"{nome}.parquet"
        gdf.to_parquet(path, compression="zstd")
        mb = os.path.getsize(path) / (1024 * 1024)
        total_mb += mb
        print(f"   {nome}.parquet: {len(gdf):,} linhas -> {mb:.2f} MB")

    print(f"-> Concluído! Tamanho total em {OUT_DIR}: {total_mb:.2f} MB")


if __name__ == "__main__":
    exportar_camadas_simulador()
