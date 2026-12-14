# -*- coding: utf-8 -*-
"""
Módulo de Engenharia de Features Territoriais da Carteira da SPP.
Gera as Bacias de Demanda de 15 minutos a pé (isócronas calibradas com offset de borda)
e executa o Spatial Join com interpolação proporcional por área sobre os 27.301 setores
censitários do Censo 2022 / IPVS SEADE, camadas de infraestrutura do GeoSampa e IPTU 2026.

Correções metodológicas implementadas (Auditoria P0 / P1.1 / P3.1):
- P0.1: Cálculo explícito de `area_outer_coberta_sp_km2` (alinhamento numerador/denominador).
- P0.2: Tratamento de endogeneidade (asset leakage) em terminais de ônibus e cultura:
        deduplicação espacial de pontos de ônibus (< 35m) + contagem estrita no anel de entorno.
- P0.3: Filtro defensivo `tx_situaca == 'OPERANDO'` para Metrô e Trem.
- P1.1: Variáveis cardinais de vulnerabilidade social (`prop_pop_alta_vulnerabilidade_15min`
        para IPVS 5-6 e `prop_pop_vuln_media_alta_15min` para IPVS 4-5-6).
- P3.1: Integração do IPTU 2026 por setor-quadra (`valor_m2_terreno_iptu_15min` e
        `prop_area_con_comercial_iptu_15min`).

Outputs gerados:
1. artifacts/spatial/bacias_carteira_spp.geojson (Polígonos vetoriais das 106 bacias)
2. artifacts/spatial/features_carteira_spp.parquet (Dataset analítico para Modelagem / ML)
3. artifacts/spatial/features_carteira_spp.csv (Tabela legível para negócio / SPP)
"""

import os
import re
import time
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from src.etl.load_spatial import (
    load_alta_capacidade,
    load_cultura,
    load_land_use_quadras,
    load_onibus,
    load_setores_sp,
)

TARGET_CRS = "EPSG:31983"
WALK_DISTANCE_M = 1000.0  # Raio equivalente a 15 min de caminhada urbana (~1.200m com circuidade 1.2)
OFFSET_THRESHOLD_M = 30.0  # Abaixo disso, o ativo é tratado como pontual puro
BUS_DEDUP_RADIUS_M = 35.0  # Agrupa baias internas de terminais e paradas gêmeas a < 35m


def deduplicar_pontos_espaciais(gdf_pts: gpd.GeoDataFrame, raio_m: float = BUS_DEDUP_RADIUS_M) -> gpd.GeoDataFrame:
    """
    Agrupa pontos situados a menos de `raio_m` metros via componentes conexos (cKDTree),
    substituindo cada aglomerado (ex.: 20-48 baias internas de um terminal de ônibus)
    pelo seu centróide único. Reduz endogeneidade de terminais na densidade de paradas.
    """
    if gdf_pts.empty:
        return gdf_pts.copy()

    coords = np.column_stack([gdf_pts.geometry.x.values, gdf_pts.geometry.y.values])
    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=raio_m, output_type="ndarray")

    n = len(coords)
    if len(pairs) == 0:
        return gdf_pts[["geometry"]].copy()

    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(rows), dtype=np.int8)
    graph = csr_matrix((data, (rows, cols)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)

    df_c = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "lbl": labels})
    cent = df_c.groupby("lbl", as_index=False)[["x", "y"]].mean()
    return gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(cent["x"], cent["y"]),
        crs=gdf_pts.crs,
    )


CAMADAS_CACHE_DIR = "artifacts/spatial/camadas_simulador"


def carregar_camadas(prefer_cache: bool = True) -> dict:
    """
    Carrega UMA vez todas as camadas espaciais/tabulares usadas no cálculo de features
    (fonte única: `src.etl.load_spatial`). Reutilizável por batch, sensibilidade (V2) e
    extração de ponto único (Streamlit).

    Quando `prefer_cache=True` e o pacote compactado em `artifacts/spatial/camadas_simulador/`
    existe, carrega diretamente dos GeoParquets (muito mais rápido e compatível com deploy
    em nuvem sem a pasta bruta `data/`).
    """
    cache_files = {
        k: os.path.join(CAMADAS_CACHE_DIR, f"{k}.parquet")
        for k in ("setores", "alta_cap", "onibus", "onibus_dedup", "cultura", "uso", "sp_union")
    }
    if prefer_cache and all(os.path.exists(p) for p in cache_files.values()):
        uso = gpd.read_parquet(cache_files["uso"])
        sp_union_gdf = gpd.read_parquet(cache_files["sp_union"])
        return {
            "setores": gpd.read_parquet(cache_files["setores"]),
            "sp_union": sp_union_gdf.geometry.iloc[0],
            "alta_cap": gpd.read_parquet(cache_files["alta_cap"]),
            "onibus": gpd.read_parquet(cache_files["onibus"]),
            "onibus_dedup": gpd.read_parquet(cache_files["onibus_dedup"]),
            "cultura": gpd.read_parquet(cache_files["cultura"]),
            "uso": uso,
            "has_iptu": "area_con_com" in uso.columns,
        }

    df_censo = pd.read_parquet("data/consolidado_ibge/consolidado_ibge_setores_sp.parquet")
    df_censo["CD_SETOR"] = df_censo["CD_SETOR"].astype(str).str.strip()

    gdf_setores = load_setores_sp()
    gdf_setores["CD_SETOR"] = gdf_setores["CD_SETOR"].astype(str).str.strip()
    gdf_setores["area_setor_orig_m2"] = gdf_setores.geometry.area
    cols_censo = [
        "CD_SETOR", "C_IPVS", "N_IPVS", "populacao_total", "renda_media_responsavel",
        "taxa_alfabetizacao_15mais_pct", "pct_preta_ou_parda", "pct_criancas_0_a_14",
        "pct_idosos_60_mais", "pct_mulheres",
    ]
    gdf_setores = gdf_setores[["CD_SETOR", "area_setor_orig_m2", "geometry"]].merge(
        df_censo[cols_censo], on="CD_SETOR", how="left"
    )

    onibus = load_onibus()
    uso = load_land_use_quadras()
    uso["is_comercial"] = uso["tx_uso_h_p"].str.contains("Comércio", case=False, na=False).astype(int)
    uso["area_quadra_orig_m2"] = uso.geometry.area
    uso["cd_setor_q"] = uso["cd_setor_q"].astype(str).str.strip().str.zfill(6)
    iptu_path = "artifacts/spatial/iptu_2026_por_quadra.parquet"
    has_iptu = os.path.exists(iptu_path)
    if has_iptu:
        df_iptu = pd.read_parquet(iptu_path)
        df_iptu["cd_setor_q"] = df_iptu["cd_setor_q"].astype(str).str.strip().str.zfill(6)
        uso = uso.merge(
            df_iptu[["cd_setor_q", "area_con_total", "area_con_com", "valor_m2_terreno_iptu"]],
            on="cd_setor_q",
            how="left",
        )

    return {
        "setores": gdf_setores,
        "sp_union": gdf_setores.geometry.unary_union,
        "alta_cap": load_alta_capacidade(),
        "onibus": onibus,
        "onibus_dedup": deduplicar_pontos_espaciais(onibus, raio_m=BUS_DEDUP_RADIUS_M),
        "cultura": load_cultura(),
        "uso": uso,
        "has_iptu": has_iptu,
    }


def carregar_carteira_spp(caminho_excel: str = "data/parcerias_lat_long.xlsx") -> gpd.GeoDataFrame:
    """Lê a carteira da SPP, valida geometrias e projeta para EPSG:31983."""
    print("-> [1/6] Lendo carteira de ativos da SPP...")
    df = pd.read_excel(caminho_excel)

    pts = []
    for val in df["geometry"]:
        m = re.search(r"POINT\s*\(\s*([-\d\.]+)\s+([-\d\.]+)\s*\)", str(val))
        if m:
            lat, lon = float(m.group(1)), float(m.group(2))
            pts.append(Point(lon, lat))
        else:
            pts.append(None)

    gdf = gpd.GeoDataFrame(df, geometry=pts, crs="EPSG:4326").to_crs(TARGET_CRS)
    gdf["id_ativo"] = range(1, len(gdf) + 1)

    # Tratamento da área física declarada e raio equivalente
    gdf["area_declarada_m2"] = pd.to_numeric(gdf["ppp_area m2"], errors="coerce").fillna(0.0)
    gdf["r_offset_m"] = np.sqrt(gdf["area_declarada_m2"] / np.pi).round(2)

    # Coordenadas projetadas
    gdf["coord_x_utm23s"] = gdf.geometry.x.round(2)
    gdf["coord_y_utm23s"] = gdf.geometry.y.round(2)

    return gdf


def gerar_poligonos_bacias(gdf_spp: gpd.GeoDataFrame, walk_dist: float = WALK_DISTANCE_M) -> gpd.GeoDataFrame:
    """
    Constrói a geometria da bacia de demanda de 15 minutos:
    - Borda externa (`geometry_outer`): R_offset + D_walk
    - Anel de entorno (`geometry`): subtrai o miolo interno (`R_offset`) quando > 30m
    - Anel estrito sem micro-núcleo (`geometry_entorno_estrito`): subtrai max(R_offset, 30m)
      para evitar auto-contagem de infraestrutura interna ao próprio ativo (terminais/cultura).
    """
    print(f"-> [2/6] Gerando geometrias das bacias de demanda (Walk Distance = {walk_dist}m)...")
    bacias = []
    bacias_outer = []
    bacias_entorno_estrito = []
    for _, row in gdf_spp.iterrows():
        pt = row.geometry
        r_off = float(row["r_offset_m"])
        poly_fis = row["geometry_fisica"] if "geometry_fisica" in gdf_spp.columns else None
        if poly_fis is not None and not pd.isna(poly_fis):
            # V2.3: polígono real do ativo em vez do círculo equivalente
            poly_outer = poly_fis.buffer(walk_dist)
            bacias_outer.append(poly_outer)
            bacias.append(poly_outer.difference(poly_fis))
            bacias_entorno_estrito.append(poly_outer.difference(poly_fis.union(pt.buffer(OFFSET_THRESHOLD_M))))
            continue
        poly_outer = pt.buffer(r_off + walk_dist)
        bacias_outer.append(poly_outer)

        if r_off > OFFSET_THRESHOLD_M:
            poly_inner = pt.buffer(r_off)
            poly_bacia = poly_outer.difference(poly_inner)
        else:
            poly_bacia = poly_outer

        # Para contagem de paradas/cultura do entorno sem endogeneidade do próprio lote
        r_excl = max(r_off, OFFSET_THRESHOLD_M)
        poly_entorno = poly_outer.difference(pt.buffer(r_excl))

        bacias.append(poly_bacia)
        bacias_entorno_estrito.append(poly_entorno)

    gdf_bacias = gdf_spp.copy()
    gdf_bacias["geometry_ponto"] = gdf_spp.geometry
    gdf_bacias["geometry_outer"] = bacias_outer
    gdf_bacias["geometry_entorno_estrito"] = bacias_entorno_estrito
    gdf_bacias["geometry"] = bacias
    gdf_bacias["area_bacia_km2"] = (gdf_bacias.geometry.area / 1e6).round(4)
    gdf_bacias["area_outer_km2"] = (
        gpd.GeoSeries(bacias_outer, crs=TARGET_CRS).area.values / 1e6
    ).round(4)
    gdf_bacias["area_bacia_ha"] = (gdf_bacias.geometry.area / 1e4).round(2)

    return gdf_bacias


def cruzar_socioeconomia_censo_ipvs(gdf_bacias: gpd.GeoDataFrame, camadas: dict | None = None) -> pd.DataFrame:
    """
    Executa interpolação proporcional por área com os 27.301 setores censitários (IBGE Censo 2022 + IPVS 2022).
    Inclui cálculo de `area_outer_coberta_sp_km2` (P0.1) e proporções cardinais de vulnerabilidade (P1.1).
    """
    print("-> [3/6] Realizando overlay espacial e interpolação proporcional com Censo 2022 e IPVS...")

    camadas = camadas or carregar_camadas()
    gdf_setores = camadas["setores"]

    # 2.1 Área efetivamente coberta em SP para `geometry_outer` e `geometry_entorno_estrito` (P0.1)
    sp_union = camadas["sp_union"]
    area_outer_sp = [
        poly.intersection(sp_union).area / 1e6 for poly in gdf_bacias["geometry_outer"]
    ]
    area_entorno_sp = [
        poly.intersection(sp_union).area / 1e6 for poly in gdf_bacias["geometry_entorno_estrito"]
    ]
    df_areas_sp = pd.DataFrame(
        {
            "id_ativo": gdf_bacias["id_ativo"].values,
            "area_outer_coberta_sp_km2": np.round(area_outer_sp, 4),
            "area_entorno_estrito_sp_km2": np.round(area_entorno_sp, 4),
        }
    )

    # 3. Intersecção vetorial das bacias (anel) com a malha censitária
    cols_bacia_over = ["id_ativo", "area_bacia_km2", "geometry"]
    overlay_df = gpd.overlay(gdf_setores, gdf_bacias[cols_bacia_over], how="intersection")

    # Fração territorial do setor contida na bacia
    overlay_df["area_inter_m2"] = overlay_df.geometry.area
    overlay_df["frac_area"] = (
        overlay_df["area_inter_m2"] / overlay_df["area_setor_orig_m2"]
    ).clip(upper=1.0)

    # Ponderação de população
    overlay_df["pop_inter"] = overlay_df["populacao_total"] * overlay_df["frac_area"]
    overlay_df["renda_pond"] = overlay_df["renda_media_responsavel"] * overlay_df["pop_inter"]
    overlay_df["ipvs_num"] = pd.to_numeric(overlay_df["C_IPVS"], errors="coerce")
    overlay_df["ipvs_pond"] = overlay_df["ipvs_num"] * overlay_df["pop_inter"]

    # Indicadores cardinais de vulnerabilidade (P1.1)
    overlay_df["is_ipvs_alta"] = overlay_df["ipvs_num"].isin([5.0, 6.0]).astype(float)
    overlay_df["is_ipvs_media_alta"] = overlay_df["ipvs_num"].isin([4.0, 5.0, 6.0]).astype(float)
    overlay_df["pop_ipvs_alta"] = overlay_df["is_ipvs_alta"] * overlay_df["pop_inter"]
    overlay_df["pop_ipvs_media_alta"] = overlay_df["is_ipvs_media_alta"] * overlay_df["pop_inter"]

    # Ponderação demográfica adicional
    overlay_df["alfa_pond"] = overlay_df["taxa_alfabetizacao_15mais_pct"] * overlay_df["pop_inter"]
    overlay_df["preta_parda_pond"] = overlay_df["pct_preta_ou_parda"] * overlay_df["pop_inter"]
    overlay_df["idosos_pond"] = overlay_df["pct_idosos_60_mais"] * overlay_df["pop_inter"]
    overlay_df["criancas_pond"] = overlay_df["pct_criancas_0_a_14"] * overlay_df["pop_inter"]

    def _calc_stats(g):
        p_tot = g["pop_inter"].sum()
        area_cob_km2 = g["area_inter_m2"].sum() / 1e6

        mask_renda = g["renda_media_responsavel"].notna()
        pop_renda = g.loc[mask_renda, "pop_inter"].sum()
        renda_med = (g.loc[mask_renda, "renda_pond"].sum() / pop_renda) if pop_renda > 0 else np.nan

        mask_ipvs = g["ipvs_num"].notna()
        pop_ipvs = g.loc[mask_ipvs, "pop_inter"].sum()
        ipvs_med = (g.loc[mask_ipvs, "ipvs_pond"].sum() / pop_ipvs) if pop_ipvs > 0 else np.nan
        prop_alta_vuln = (
            g.loc[mask_ipvs, "pop_ipvs_alta"].sum() / pop_ipvs if pop_ipvs > 0 else np.nan
        )
        prop_media_alta_vuln = (
            g.loc[mask_ipvs, "pop_ipvs_media_alta"].sum() / pop_ipvs if pop_ipvs > 0 else np.nan
        )

        mode_vals = g["ipvs_num"].dropna().mode()
        ipvs_moda = mode_vals.iloc[0] if len(mode_vals) > 0 else np.nan

        mask_alfa = g["taxa_alfabetizacao_15mais_pct"].notna()
        pop_alfa = g.loc[mask_alfa, "pop_inter"].sum()
        alfa_med = (g.loc[mask_alfa, "alfa_pond"].sum() / pop_alfa) if pop_alfa > 0 else np.nan

        mask_pp = g["pct_preta_ou_parda"].notna()
        pop_pp = g.loc[mask_pp, "pop_inter"].sum()
        preta_parda = (g.loc[mask_pp, "preta_parda_pond"].sum() / pop_pp) if pop_pp > 0 else np.nan

        mask_id = g["pct_idosos_60_mais"].notna()
        pop_id = g.loc[mask_id, "pop_inter"].sum()
        idosos = (g.loc[mask_id, "idosos_pond"].sum() / pop_id) if pop_id > 0 else np.nan

        mask_cr = g["pct_criancas_0_a_14"].notna()
        pop_cr = g.loc[mask_cr, "pop_inter"].sum()
        criancas = (g.loc[mask_cr, "criancas_pond"].sum() / pop_cr) if pop_cr > 0 else np.nan

        return pd.Series(
            {
                "area_coberta_sp_km2": area_cob_km2,
                "populacao_15min": p_tot,
                "renda_media_15min": renda_med,
                "ipvs_medio_15min": ipvs_med,
                "ipvs_moda_15min": ipvs_moda,
                "prop_pop_alta_vulnerabilidade_15min": prop_alta_vuln,
                "prop_pop_vuln_media_alta_15min": prop_media_alta_vuln,
                "taxa_alfabetizacao_15min": alfa_med,
                "pct_preta_ou_parda_15min": preta_parda,
                "pct_idosos_15min": idosos,
                "pct_criancas_15min": criancas,
                "qtd_setores_interceptados": len(g["CD_SETOR"].unique()),
            }
        )

    grp = (
        overlay_df[
            [
                "id_ativo",
                "CD_SETOR",
                "area_inter_m2",
                "pop_inter",
                "renda_media_responsavel",
                "renda_pond",
                "ipvs_num",
                "ipvs_pond",
                "pop_ipvs_alta",
                "pop_ipvs_media_alta",
                "taxa_alfabetizacao_15mais_pct",
                "alfa_pond",
                "pct_preta_ou_parda",
                "preta_parda_pond",
                "pct_idosos_60_mais",
                "idosos_pond",
                "pct_criancas_0_a_14",
                "criancas_pond",
            ]
        ]
        .groupby("id_ativo", as_index=False)
        .apply(_calc_stats)
    )
    if "id_ativo" not in grp.columns:
        grp = grp.reset_index()

    grp = grp.merge(df_areas_sp, on="id_ativo", how="left")

    # Arredondamentos
    grp["area_coberta_sp_km2"] = grp["area_coberta_sp_km2"].round(4)
    grp["populacao_15min"] = grp["populacao_15min"].round(0).astype(int)
    grp["renda_media_15min"] = grp["renda_media_15min"].round(2)
    grp["ipvs_medio_15min"] = grp["ipvs_medio_15min"].round(2)
    grp["prop_pop_alta_vulnerabilidade_15min"] = grp["prop_pop_alta_vulnerabilidade_15min"].round(4)
    grp["prop_pop_vuln_media_alta_15min"] = grp["prop_pop_vuln_media_alta_15min"].round(4)
    grp["taxa_alfabetizacao_15min"] = grp["taxa_alfabetizacao_15min"].round(2)
    grp["pct_preta_ou_parda_15min"] = grp["pct_preta_ou_parda_15min"].round(2)
    grp["pct_idosos_15min"] = grp["pct_idosos_15min"].round(2)
    grp["pct_criancas_15min"] = grp["pct_criancas_15min"].round(2)

    return grp


def cruzar_infraestrutura_geosampa(gdf_bacias: gpd.GeoDataFrame, camadas: dict | None = None) -> pd.DataFrame:
    """
    Agrega camadas pontuais e poligonais do GeoSampa + IPTU 2026 no interior de cada bacia.
    """
    print("-> [4/6] Agregando camadas de transporte, uso do solo, IPTU 2026 e cultura...")

    res_df = pd.DataFrame({"id_ativo": gdf_bacias["id_ativo"]})

    bacias_geom = gdf_bacias[["id_ativo", "geometry"]]
    bacias_outer_geom = gpd.GeoDataFrame(
        {"id_ativo": gdf_bacias["id_ativo"]},
        geometry=gdf_bacias["geometry_outer"],
        crs=TARGET_CRS,
    )
    bacias_entorno_geom = gpd.GeoDataFrame(
        {"id_ativo": gdf_bacias["id_ativo"]},
        geometry=gdf_bacias["geometry_entorno_estrito"],
        crs=TARGET_CRS,
    )

    camadas = camadas or carregar_camadas()
    # 1. Metrô e Trem OPERANDO (fonte única load_spatial)
    alta_cap = camadas["alta_cap"]

    join_alta = gpd.sjoin(alta_cap, bacias_outer_geom, how="inner", predicate="within")
    count_alta = join_alta.groupby("id_ativo").size()
    res_df["qtd_estacoes_alta_cap_15min"] = res_df["id_ativo"].map(count_alta).fillna(0).astype(int)

    # Distância da estação mais próxima até a borda física do ativo (descontando r_offset_m)
    pts_spp = list(zip(gdf_bacias["geometry_ponto"].x, gdf_bacias["geometry_ponto"].y))
    pts_alta = list(zip(alta_cap.geometry.x, alta_cap.geometry.y))
    tree_alta = cKDTree(pts_alta)
    dists_alta_centroide, _ = tree_alta.query(pts_spp)
    dists_alta_borda = np.maximum(0.0, dists_alta_centroide - gdf_bacias["r_offset_m"].values)
    res_df["dist_estacao_alta_cap_m"] = np.round(dists_alta_borda, 1)

    # 2. Ônibus (SPTrans) — Bruto (outer) + Sem Endogeneidade (deduplicado <35m no anel estrito [P0.2])
    gdf_onibus = camadas["onibus"]
    join_onibus_outer = gpd.sjoin(gdf_onibus[["geometry"]], bacias_outer_geom, how="inner", predicate="within")
    count_onibus_outer = join_onibus_outer.groupby("id_ativo").size()
    res_df["qtd_pontos_onibus_15min"] = res_df["id_ativo"].map(count_onibus_outer).fillna(0).astype(int)

    gdf_onibus_dedup = camadas["onibus_dedup"]
    join_onibus_ent = gpd.sjoin(gdf_onibus_dedup[["geometry"]], bacias_entorno_geom, how="inner", predicate="within")
    count_onibus_ent = join_onibus_ent.groupby("id_ativo").size()
    res_df["qtd_pontos_onibus_entorno_15min"] = res_df["id_ativo"].map(count_onibus_ent).fillna(0).astype(int)

    # 3. Equipamentos Culturais (Bibliotecas, Museus, Teatros) — Bruto (outer) + Entorno estrito [P0.2]
    cultura_pts = camadas["cultura"]

    join_cult_outer = gpd.sjoin(cultura_pts, bacias_outer_geom, how="inner", predicate="within")
    count_cult_outer = join_cult_outer.groupby("id_ativo").size()
    res_df["qtd_equipamentos_cultura_15min"] = res_df["id_ativo"].map(count_cult_outer).fillna(0).astype(int)

    join_cult_ent = gpd.sjoin(cultura_pts, bacias_entorno_geom, how="inner", predicate="within")
    count_cult_ent = join_cult_ent.groupby("id_ativo").size()
    res_df["qtd_equipamentos_cultura_entorno_15min"] = res_df["id_ativo"].map(count_cult_ent).fillna(0).astype(int)

    # 4. Uso Predominante do Solo (2021) + Integração IPTU 2026 por cd_setor_q [P3.1]
    gdf_uso = camadas["uso"]
    has_iptu = camadas["has_iptu"]
    if has_iptu:
        cols_uso_over = [
            "is_comercial",
            "area_quadra_orig_m2",
            "area_con_total",
            "area_con_com",
            "valor_m2_terreno_iptu",
            "geometry",
        ]
    else:
        cols_uso_over = ["is_comercial", "area_quadra_orig_m2", "geometry"]

    over_uso = gpd.overlay(gdf_uso[cols_uso_over], bacias_geom, how="intersection")
    over_uso["area_quadra_m2"] = over_uso.geometry.area
    over_uso["area_comercial_m2"] = over_uso["area_quadra_m2"] * over_uso["is_comercial"]

    grp_uso = over_uso.groupby("id_ativo").agg(
        qtd_total=("is_comercial", "count"),
        qtd_comercial=("is_comercial", "sum"),
        area_total_m2=("area_quadra_m2", "sum"),
        area_comercial_m2=("area_comercial_m2", "sum"),
    )
    res_df["qtd_quadras_total_15min"] = res_df["id_ativo"].map(grp_uso["qtd_total"]).fillna(0).astype(int)
    res_df["qtd_quadras_comerciais_15min"] = res_df["id_ativo"].map(grp_uso["qtd_comercial"]).fillna(0).astype(int)
    prop_area_com = (
        grp_uso["area_comercial_m2"] / grp_uso["area_total_m2"].replace(0, np.nan)
    ).fillna(0.0)
    res_df["prop_quadras_comerciais_15min"] = res_df["id_ativo"].map(prop_area_com).fillna(0.0).round(4)

    if has_iptu:
        over_uso["frac_quadra"] = (
            over_uso["area_quadra_m2"] / over_uso["area_quadra_orig_m2"].replace(0, np.nan)
        ).clip(upper=1.0).fillna(0.0)
        over_uso["area_con_tot_inter"] = over_uso["area_con_total"].fillna(0.0) * over_uso["frac_quadra"]
        over_uso["area_con_com_inter"] = over_uso["area_con_com"].fillna(0.0) * over_uso["frac_quadra"]

        mask_val = over_uso["valor_m2_terreno_iptu"].notna() & (over_uso["valor_m2_terreno_iptu"] > 0)
        over_uso["val_m2_pond"] = np.where(
            mask_val, over_uso["valor_m2_terreno_iptu"] * over_uso["area_quadra_m2"], 0.0
        )
        over_uso["area_val_ok"] = np.where(mask_val, over_uso["area_quadra_m2"], 0.0)

        grp_iptu = over_uso.groupby("id_ativo").agg(
            val_m2_pond=("val_m2_pond", "sum"),
            area_val_ok=("area_val_ok", "sum"),
            area_con_tot=("area_con_tot_inter", "sum"),
            area_con_com=("area_con_com_inter", "sum"),
        )
        val_m2_med = (grp_iptu["val_m2_pond"] / grp_iptu["area_val_ok"].replace(0, np.nan)).round(2)
        prop_con_com = (
            grp_iptu["area_con_com"] / grp_iptu["area_con_tot"].replace(0, np.nan)
        ).fillna(0.0).clip(0.0, 1.0).round(4)

        res_df["valor_m2_terreno_iptu_15min"] = res_df["id_ativo"].map(val_m2_med)
        res_df["prop_area_con_comercial_iptu_15min"] = res_df["id_ativo"].map(prop_con_com).fillna(0.0)

    return res_df


def _derivar_densidades(features: pd.DataFrame) -> pd.DataFrame:
    """Densidades derivadas com numerador e denominador estritamente alinhados (P0.1 + P0.2)."""
    features = features.copy()
    area_anel = features["area_coberta_sp_km2"].replace(0, np.nan).fillna(features["area_bacia_km2"])
    area_outer = features["area_outer_coberta_sp_km2"].replace(0, np.nan).fillna(features["area_outer_km2"])
    area_entorno = features["area_entorno_estrito_sp_km2"].replace(0, np.nan).fillna(area_anel)

    features["densidade_demografica_hab_km2"] = (features["populacao_15min"] / area_anel).round(1)
    features["densidade_pontos_onibus_km2"] = (
        features["qtd_pontos_onibus_entorno_15min"] / area_entorno
    ).round(2)
    features["densidade_equip_cultura_km2"] = (
        features["qtd_equipamentos_cultura_entorno_15min"] / area_entorno
    ).round(2)
    features["densidade_pontos_onibus_outer_bruta_km2"] = (
        features["qtd_pontos_onibus_15min"] / area_outer
    ).round(2)
    features["densidade_equip_cultura_outer_bruta_km2"] = (
        features["qtd_equipamentos_cultura_15min"] / area_outer
    ).round(2)
    return features


def calcular_features_bacias(
    gdf_spp: gpd.GeoDataFrame,
    camadas: dict | None = None,
    walk_dist: float = WALK_DISTANCE_M,
) -> pd.DataFrame:
    """Features territoriais para qualquer GeoDataFrame de pontos (carteira, grade SP, ponto único)."""
    camadas = camadas or carregar_camadas()
    gdf_bacias = gerar_poligonos_bacias(gdf_spp, walk_dist)
    df_socio = cruzar_socioeconomia_censo_ipvs(gdf_bacias, camadas)
    df_infra = cruzar_infraestrutura_geosampa(gdf_bacias, camadas)
    base = gdf_bacias[["id_ativo", "area_declarada_m2", "r_offset_m", "area_bacia_km2", "area_outer_km2"]]
    feats = base.merge(df_socio, on="id_ativo", how="left").merge(df_infra, on="id_ativo", how="left")
    return _derivar_densidades(feats)


def extrair_features_ponto(
    lat: float,
    lon: float,
    area_m2: float = 0.0,
    camadas: dict | None = None,
    walk_dist: float = WALK_DISTANCE_M,
) -> pd.Series:
    """
    Extrai as features territoriais de UM terreno simulado (Streamlit), com a MESMA lógica
    do batch da carteira (paridade numérica verificada em tests/ e validacoes/v6_*).
    `lat`/`lon` em EPSG:4326; `area_m2` é a área física declarada (0 = ponto puro).
    """
    area = float(area_m2 or 0.0)
    gdf = gpd.GeoDataFrame(
        {
            "id_ativo": [1],
            "area_declarada_m2": [area],
            "r_offset_m": [round(float(np.sqrt(area / np.pi)), 2)],
        },
        geometry=[Point(lon, lat)],
        crs="EPSG:4326",
    ).to_crs(TARGET_CRS)
    return calcular_features_bacias(gdf, camadas, walk_dist).iloc[0]


def executar_pipeline_bacias():
    """Função mestre que orquestra todo o cálculo das features da carteira SPP."""
    t0 = time.time()
    print("=" * 80)
    print("INICIANDO CÁLCULO DAS BACIAS DE DEMANDA E FEATURES SOCIOESPACIAIS (SPP)")
    print("=" * 80)

    os.makedirs("artifacts/spatial", exist_ok=True)
    os.makedirs("artifacts/models", exist_ok=True)

    # 1. Carrega Carteira
    gdf_spp = carregar_carteira_spp()

    # 2. Gera Polígonos de Demanda (Bacias de 15 minutos com Offset)
    gdf_bacias = gerar_poligonos_bacias(gdf_spp)

    # 3. Interpolação Socioeconômica (Censo 2022 + IPVS 2022)
    camadas = carregar_camadas()
    df_socio = cruzar_socioeconomia_censo_ipvs(gdf_bacias, camadas)

    # 4. Infraestrutura Urbana (GeoSampa + IPTU 2026)
    df_infra = cruzar_infraestrutura_geosampa(gdf_bacias, camadas)

    # 5. Consolidação e Engenharia de Features Finais
    print("-> [5/6] Consolidando dataset mestre de features territoriais...")
    features = gdf_bacias[
        [
            "id_ativo",
            "ppp",
            "Parceria",
            "ppp_conced",
            "ppp_modali",
            "ppp_conces",
            "ppp_invest",
            "area_declarada_m2",
            "r_offset_m",
            "area_bacia_km2",
            "area_outer_km2",
            "coord_x_utm23s",
            "coord_y_utm23s",
            "geometry",
        ]
    ].copy()

    features = _derivar_densidades(features.merge(df_socio, on="id_ativo", how="left").merge(df_infra, on="id_ativo", how="left"))

    # 6. Exportação dos Produtos Finais
    print("-> [6/6] Exportando artefatos espaciais e tabulares...")

    geojson_path = "artifacts/spatial/bacias_carteira_spp.geojson"
    features.to_file(geojson_path, driver="GeoJSON")
    print(f"   [OK] GeoJSON gerado: {geojson_path}")

    df_tabular = features.drop(columns=["geometry"])
    parquet_path = "artifacts/spatial/features_carteira_spp.parquet"
    df_tabular.to_parquet(parquet_path, index=False)
    print(f"   [OK] Parquet ML gerado: {parquet_path}")

    csv_path = "artifacts/spatial/features_carteira_spp.csv"
    df_tabular.to_csv(csv_path, sep=";", decimal=",", index=False, encoding="utf-8-sig")
    print(f"   [OK] CSV de Negocio gerado: {csv_path}")

    duracao = time.time() - t0
    print("\n" + "=" * 80)
    print(f"PIPELINE DE BACIAS CONCLUÍDO COM SUCESSO EM {duracao:.2f} SEGUNDOS!")
    print(f"Ativos processados: {len(features)} equipamentos da carteira SPP")
    print(f"Total de variáveis analíticas extraídas: {df_tabular.shape[1]}")
    print("=" * 80)

    return features


if __name__ == "__main__":
    executar_pipeline_bacias()
