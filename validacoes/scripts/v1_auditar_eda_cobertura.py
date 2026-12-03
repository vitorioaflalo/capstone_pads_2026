# -*- coding: utf-8 -*-
"""
Fase V1 — Auditoria Profunda de EDA e Qualidade de Dados por Bacia.

Gera os outputs em `validacoes/v1_eda_cobertura/`:
- tabelas/cobertura_bacias_spp.csv
- tabelas/pares_proximos_e_areas_zero.csv
- tabelas/estatisticas_por_tipologia.csv
- figuras/eda_boxplots_por_tipologia.png
"""

import os
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.features.calcular_bacias_spp import (
    TARGET_CRS,
    carregar_carteira_spp,
    gerar_poligonos_bacias,
)

OUT_DIR = "validacoes/v1_eda_cobertura"
TAB_DIR = os.path.join(OUT_DIR, "tabelas")
FIG_DIR = os.path.join(OUT_DIR, "figuras")

FEATURE_COLS_FINAL = [
    "densidade_demografica_hab_km2",
    "renda_media_15min",
    "prop_pop_alta_vulnerabilidade_15min",
    "dist_estacao_alta_cap_m",
    "densidade_pontos_onibus_km2",
    "prop_area_con_comercial_iptu_15min",
    "densidade_equip_cultura_km2",
]

FEATURE_LABELS = {
    "densidade_demografica_hab_km2": "Dens. Demográfica (hab/km²)",
    "renda_media_15min": "Renda Média (R$)",
    "prop_pop_alta_vulnerabilidade_15min": "Prop. Alta Vulnerab. (IPVS 5-6)",
    "dist_estacao_alta_cap_m": "Dist. Estação Alta Cap. (m)",
    "densidade_pontos_onibus_km2": "Dens. Pontos Ônibus (/km²)",
    "prop_area_con_comercial_iptu_15min": "Prop. Área Constr. Comercial",
    "densidade_equip_cultura_km2": "Dens. Equip. Cultura (/km²)",
}


def classificar_tipologia(row: pd.Series) -> str:
    txt = f"{row.get('Parceria', '')} {row.get('ppp', '')}".lower()
    if "terminal" in txt or "parada" in txt:
        return "Terminais"
    if "ceu " in txt or txt.startswith("ceu") or "ceus" in txt:
        return "CEUs"
    if "cemitério" in txt or "cemiterio" in txt:
        return "Cemitérios"
    if "parque" in txt or "chácara" in txt or "chacara" in txt:
        return "Parques"
    if "mercado" in txt or "sacolão" in txt or "sacolao" in txt:
        return "Mercados"
    return "Cultura/Outros"


def auditar_cobertura_espacial(gdf_bacias: gpd.GeoDataFrame, df_feat: pd.DataFrame) -> pd.DataFrame:
    # 1. Censo + IPVS
    df_censo = pd.read_parquet("data/consolidado_ibge/consolidado_ibge_setores_sp.parquet")
    df_censo["CD_SETOR"] = df_censo["CD_SETOR"].astype(str).str.strip()

    gdf_setores = gpd.read_file("data/ipvs/IPVS_2022.shp")
    gdf_setores = gdf_setores[gdf_setores["CD_MUN"] == "3550308"].to_crs(TARGET_CRS)
    gdf_setores["CD_SETOR"] = gdf_setores["CD_SETOR"].astype(str).str.strip()
    gdf_setores["area_setor_orig_m2"] = gdf_setores.geometry.area
    gdf_setores = gdf_setores[["CD_SETOR", "area_setor_orig_m2", "geometry"]].merge(
        df_censo[["CD_SETOR", "C_IPVS", "populacao_total", "renda_media_responsavel"]],
        on="CD_SETOR",
        how="left",
    )

    overlay_df = gpd.overlay(
        gdf_setores,
        gdf_bacias[["id_ativo", "geometry"]],
        how="intersection",
    )
    overlay_df["area_inter_m2"] = overlay_df.geometry.area
    overlay_df["frac_area"] = (
        overlay_df["area_inter_m2"] / overlay_df["area_setor_orig_m2"]
    ).clip(upper=1.0)
    overlay_df["pop_inter"] = overlay_df["populacao_total"].fillna(0.0) * overlay_df["frac_area"]
    overlay_df["ipvs_num"] = pd.to_numeric(overlay_df["C_IPVS"], errors="coerce")
    overlay_df["pop_renda_ok"] = np.where(
        overlay_df["renda_media_responsavel"].notna(), overlay_df["pop_inter"], 0.0
    )
    overlay_df["pop_ipvs_ok"] = np.where(
        overlay_df["ipvs_num"].notna(), overlay_df["pop_inter"], 0.0
    )

    grp_censo = overlay_df.groupby("id_ativo", as_index=False).agg(
        pop_total_calc=("pop_inter", "sum"),
        pop_renda_ok=("pop_renda_ok", "sum"),
        pop_ipvs_ok=("pop_ipvs_ok", "sum"),
        qtd_setores=("CD_SETOR", "nunique"),
        qtd_setores_sem_renda=("renda_media_responsavel", lambda s: int(s.isna().sum())),
        qtd_setores_sem_ipvs=("ipvs_num", lambda s: int(s.isna().sum())),
    )

    # 2. Uso do Solo + IPTU 2026
    gdf_uso = gpd.read_file("data/uso_predominante_solo/uso_predominante_solo_2021_simples.shp").to_crs(TARGET_CRS)
    gdf_uso["cd_setor_q"] = gdf_uso["cd_setor_q"].astype(str).str.strip().str.zfill(6)
    df_iptu = pd.read_parquet("artifacts/spatial/iptu_2026_por_quadra.parquet")
    df_iptu["cd_setor_q"] = df_iptu["cd_setor_q"].astype(str).str.strip().str.zfill(6)
    gdf_uso = gdf_uso[["cd_setor_q", "geometry"]].merge(
        df_iptu[["cd_setor_q", "area_con_total", "valor_m2_terreno_iptu"]],
        on="cd_setor_q",
        how="left",
    )

    over_uso = gpd.overlay(gdf_uso, gdf_bacias[["id_ativo", "geometry"]], how="intersection")
    over_uso["area_quadra_m2"] = over_uso.geometry.area
    has_iptu_match = over_uso["valor_m2_terreno_iptu"].notna() & (over_uso["valor_m2_terreno_iptu"] > 0)
    over_uso["area_iptu_match_m2"] = np.where(has_iptu_match, over_uso["area_quadra_m2"], 0.0)

    grp_iptu = over_uso.groupby("id_ativo", as_index=False).agg(
        area_quadras_total_m2=("area_quadra_m2", "sum"),
        area_quadras_iptu_match_m2=("area_iptu_match_m2", "sum"),
    )

    # 3. Consolidação
    cob = df_feat[["id_ativo", "ppp", "Parceria", "area_bacia_km2", "area_coberta_sp_km2"]].copy()
    cob["tipologia"] = cob.apply(classificar_tipologia, axis=1)
    cob = cob.merge(grp_censo, on="id_ativo", how="left").merge(grp_iptu, on="id_ativo", how="left")

    cob["pct_pop_renda_valida"] = np.where(
        cob["pop_total_calc"] > 0, 100.0 * cob["pop_renda_ok"] / cob["pop_total_calc"], 0.0
    ).round(2)
    cob["pct_pop_ipvs_valido"] = np.where(
        cob["pop_total_calc"] > 0, 100.0 * cob["pop_ipvs_ok"] / cob["pop_total_calc"], 0.0
    ).round(2)
    cob["pct_area_quadra_iptu_match"] = np.where(
        cob["area_quadras_total_m2"] > 0,
        100.0 * cob["area_quadras_iptu_match_m2"] / cob["area_quadras_total_m2"],
        0.0,
    ).round(2)
    cob["pct_cobertura_sp"] = (
        100.0 * (cob["area_coberta_sp_km2"] / cob["area_bacia_km2"]).clip(0.0, 1.0)
    ).round(2)
    cob["pct_cortada_divisa_sp"] = (100.0 - cob["pct_cobertura_sp"]).round(2)

    cob["alerta_renda_lt80"] = cob["pct_pop_renda_valida"] < 80.0
    cob["alerta_ipvs_lt80"] = cob["pct_pop_ipvs_valido"] < 80.0
    cob["alerta_iptu_lt80"] = cob["pct_area_quadra_iptu_match"] < 80.0
    cob["alerta_divisa_lt80"] = cob["pct_cobertura_sp"] < 80.0
    cob["alerta_qualquer_lt80"] = (
        cob["alerta_renda_lt80"]
        | cob["alerta_ipvs_lt80"]
        | cob["alerta_iptu_lt80"]
        | cob["alerta_divisa_lt80"]
    )
    return cob


def auditar_anomalias(df_feat: pd.DataFrame) -> pd.DataFrame:
    rows = []
    zeros = df_feat[df_feat["area_declarada_m2"] == 0]
    for _, r in zeros.iterrows():
        rows.append(
            {
                "tipo_anomalia": "AREA_DECLARADA_ZERO",
                "id_ativo_1": int(r["id_ativo"]),
                "ativo_1": r["ppp"],
                "parceria_1": r["Parceria"],
                "id_ativo_2": np.nan,
                "ativo_2": "",
                "parceria_2": "",
                "distancia_m": np.nan,
                "area_declarada_m2_1": float(r["area_declarada_m2"]),
            }
        )

    coords = np.column_stack([df_feat["coord_x_utm23s"].values, df_feat["coord_y_utm23s"].values])
    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=100.0)
    for i, j in sorted(pairs):
        dist = float(np.linalg.norm(coords[i] - coords[j]))
        r1, r2 = df_feat.iloc[i], df_feat.iloc[j]
        rows.append(
            {
                "tipo_anomalia": "PAR_PROXIMO_LT_100M",
                "id_ativo_1": int(r1["id_ativo"]),
                "ativo_1": r1["ppp"],
                "parceria_1": r1["Parceria"],
                "id_ativo_2": int(r2["id_ativo"]),
                "ativo_2": r2["ppp"],
                "parceria_2": r2["Parceria"],
                "distancia_m": round(dist, 2),
                "area_declarada_m2_1": float(r1["area_declarada_m2"]),
            }
        )
    return pd.DataFrame(rows)


def gerar_eda_tipologia(df_feat: pd.DataFrame):
    df = df_feat.copy()
    df["tipologia"] = df.apply(classificar_tipologia, axis=1)

    records = []
    for tip, g in df.groupby("tipologia"):
        for col in FEATURE_COLS_FINAL:
            s = g[col].dropna()
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            records.append(
                {
                    "tipologia": tip,
                    "n_ativos": len(g),
                    "feature": col,
                    "media": round(float(s.mean()), 4),
                    "dp": round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 4),
                    "mediana": round(float(s.median()), 4),
                    "iqr": round(float(q3 - q1), 4),
                    "min": round(float(s.min()), 4),
                    "max": round(float(s.max()), 4),
                }
            )
    df_stats = pd.DataFrame(records)
    df_stats.to_csv(os.path.join(TAB_DIR, "estatisticas_por_tipologia.csv"), index=False)

    order = ["Terminais", "CEUs", "Cemitérios", "Parques", "Mercados", "Cultura/Outros"]
    order = [t for t in order if t in df["tipologia"].unique()]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()
    for idx, col in enumerate(FEATURE_COLS_FINAL):
        ax = axes[idx]
        data = [df.loc[df["tipologia"] == t, col].dropna().values for t in order]
        bp = ax.boxplot(data, tick_labels=order, patch_artist=True, showfliers=True)
        for patch in bp["boxes"]:
            patch.set_facecolor("#4C78A8")
            patch.set_alpha(0.65)
        ax.set_title(FEATURE_LABELS[col], fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Último subplot: contagem por tipologia
    ax_cnt = axes[7]
    counts = df["tipologia"].value_counts().reindex(order)
    ax_cnt.bar(counts.index, counts.values, color="#72B7B2", edgecolor="#333333")
    ax_cnt.set_title("Distribuição da Carteira por Tipologia (n=106)", fontsize=10, fontweight="bold")
    ax_cnt.tick_params(axis="x", rotation=30, labelsize=8)
    for i, v in enumerate(counts.values):
        ax_cnt.text(i, v + 0.5, str(int(v)), ha="center", va="bottom", fontsize=9)
    ax_cnt.grid(axis="y", alpha=0.3, linestyle="--")

    plt.suptitle("EDA Bivariada das 7 Features Finais por Tipologia de Ativo (Carteira SPP)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(FIG_DIR, "eda_boxplots_por_tipologia.png"), dpi=160)
    plt.close(fig)
    return df_stats, counts


def main():
    os.makedirs(TAB_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    df_feat = pd.read_parquet("artifacts/spatial/features_carteira_spp.parquet")
    gdf_spp = carregar_carteira_spp()
    gdf_bacias = gerar_poligonos_bacias(gdf_spp)

    cob = auditar_cobertura_espacial(gdf_bacias, df_feat)
    cob.to_csv(os.path.join(TAB_DIR, "cobertura_bacias_spp.csv"), index=False)

    anom = auditar_anomalias(df_feat)
    anom.to_csv(os.path.join(TAB_DIR, "pares_proximos_e_areas_zero.csv"), index=False)

    _, counts = gerar_eda_tipologia(df_feat)

    print("=== FASE V1 CONCLUIDA ===")
    print(f"Ativos: {len(cob)} | Alertas (<80%): {int(cob['alerta_qualquer_lt80'].sum())}")
    print(f"  - Renda <80%: {int(cob['alerta_renda_lt80'].sum())} | Mediana: {cob['pct_pop_renda_valida'].median():.2f}% | Min: {cob['pct_pop_renda_valida'].min():.2f}%")
    print(f"  - IPVS  <80%: {int(cob['alerta_ipvs_lt80'].sum())} | Mediana: {cob['pct_pop_ipvs_valido'].median():.2f}% | Min: {cob['pct_pop_ipvs_valido'].min():.2f}%")
    print(f"  - IPTU  <80%: {int(cob['alerta_iptu_lt80'].sum())} | Mediana: {cob['pct_area_quadra_iptu_match'].median():.2f}% | Min: {cob['pct_area_quadra_iptu_match'].min():.2f}%")
    print(f"  - Divisa<80%: {int(cob['alerta_divisa_lt80'].sum())} | Mediana SP: {cob['pct_cobertura_sp'].median():.2f}% | Min SP: {cob['pct_cobertura_sp'].min():.2f}%")
    print(f"Areas==0: {int((anom['tipo_anomalia']=='AREA_DECLARADA_ZERO').sum())} | Pares <100m: {int((anom['tipo_anomalia']=='PAR_PROXIMO_LT_100M').sum())}")
    print("Tipologias:", dict(counts))


if __name__ == "__main__":
    main()
