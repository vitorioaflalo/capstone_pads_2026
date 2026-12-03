# -*- coding: utf-8 -*-
"""
Gera os gráficos visuais comparativos entre K=4 (Campeão Estatístico) e K=5 (Desdobramento Secundário):
1. fig09_clusters_pca_k4_vs_k5.png (Dispersão no espaço do PCA com polígonos convexos e centróides)
2. fig10_mapa_espacial_sao_paulo_k4_vs_k5.png (Mapa geográfico do município de São Paulo com os 106 ativos)
3. fig11_heatmap_perfis_centroides_k4_vs_k5.png (Heatmap das 7 variáveis campeãs padronizadas)
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import ConvexHull
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler

from src.models.clustering import nomear_clusters

FEATURE_COLS = [
    "densidade_demografica_hab_km2",
    "renda_media_15min",
    "prop_pop_alta_vulnerabilidade_15min",
    "dist_estacao_alta_cap_m",
    "densidade_pontos_onibus_km2",
    "prop_area_con_comercial_iptu_15min",
    "densidade_equip_cultura_km2",
]

SHORT_LABELS = [
    "Dens. Demográfica",
    "Renda Média",
    "Pop. IPVS 5–6",
    "Dist. Trilhos",
    "Dens. Ônibus",
    "Comércio IPTU",
    "Dens. Cultura",
]


def gerar_graficos_clusters():
    df = pd.read_parquet("artifacts/spatial/features_preparadas_carteira.parquet")
    mask_fit = ~df.duplicated(subset=["coord_x_utm23s", "coord_y_utm23s"], keep="first")
    fit_indices = df[mask_fit].index
    X_fit = df.loc[fit_indices, ["pca_dim_1", "pca_dim_2", "pca_dim_3"]].values
    X_all = df[["pca_dim_1", "pca_dim_2", "pca_dim_3"]].values

    km4 = KMeans(n_clusters=4, init="k-means++", n_init=50, random_state=42).fit(X_fit)
    pred_k4 = km4.predict(X_all)
    sil4 = silhouette_score(X_fit, km4.labels_)
    db4 = davies_bouldin_score(X_fit, km4.labels_)

    km5 = KMeans(n_clusters=5, init="k-means++", n_init=50, random_state=42).fit(X_fit)
    pred_k5 = km5.predict(X_all)
    sil5 = silhouette_score(X_fit, km5.labels_)
    db5 = davies_bouldin_score(X_fit, km5.labels_)

    df["raw_k4"] = pred_k4
    df["raw_k5"] = pred_k5

    # Batismo semântico centralizado (src/models/clustering.py)
    base_k4 = nomear_clusters(df, df["raw_k4"], 4)
    base_k5 = nomear_clusters(df, df["raw_k5"], 5)
    cnt4 = df["raw_k4"].value_counts()
    cnt5 = df["raw_k5"].value_counts()
    map_k4 = {k: f"{v} (n={cnt4[k]})" for k, v in base_k4.items()}
    map_k5 = {k: f"{v} (n={cnt5[k]})" for k, v in base_k5.items()}
    df["nome_cluster_k4"] = df["raw_k4"].map(map_k4)
    df["nome_cluster_k5"] = df["raw_k5"].map(map_k5)

    paleta = {
        "Centralidade Comercial e Conectividade": "#e41a1c",
        "Polos Consolidados de Alta Renda": "#377eb8",
        "Polos de Altíssima Renda": "#377eb8",
        "Bairros de Classe Média Consolidada": "#ff7f00",
        "Periferias Urbanas Densas": "#4daf4a",
        "Extremos Desconectados e Mananciais": "#984ea3",
    }
    cores_k4 = {map_k4[k]: paleta[v] for k, v in base_k4.items()}
    cores_k5 = {map_k5[k]: paleta[v] for k, v in base_k5.items()}

    # FIGURA 9: Dispersão PCA (K=4 vs K=5)
    print("-> Gerando Figura 9: Comparativo no Espaço do PCA (K=4 vs K=5)...")
    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    for ax, col, cores, tit in [
        (
            axes[0],
            "nome_cluster_k4",
            cores_k4,
            f"Cenário A: K = 4 Clusters — Campeão Estatístico\nSilhueta: {sil4:.3f} | Davies-Bouldin: {db4:.3f} | Bootstrap ARI: 0.870",
        ),
        (
            axes[1],
            "nome_cluster_k5",
            cores_k5,
            f"Cenário B: K = 5 Clusters — Granularidade Secundária\nSilhueta: {sil5:.3f} | Davies-Bouldin: {db5:.3f} | Bootstrap ARI: 0.761",
        ),
    ]:
        for nome, grp in df.groupby(col):
            cor = cores[nome]
            pts = grp[["pca_dim_1", "pca_dim_2"]].values
            ax.scatter(pts[:, 0], pts[:, 1], c=cor, label=nome, s=75, edgecolor="k", alpha=0.85, zorder=3)
            if len(pts) >= 3:
                try:
                    hull = ConvexHull(pts)
                    for simplex in hull.simplices:
                        ax.plot(pts[simplex, 0], pts[simplex, 1], color=cor, linestyle="--", linewidth=1.5, alpha=0.6, zorder=2)
                    ax.fill(pts[hull.vertices, 0], pts[hull.vertices, 1], color=cor, alpha=0.1, zorder=1)
                except Exception:
                    pass
            c_x, c_y = pts.mean(axis=0)
            ax.scatter(c_x, c_y, c=cor, s=250, marker="X", edgecolor="black", linewidth=2, zorder=4)
        ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)
        ax.axvline(0, color="gray", linestyle=":", linewidth=0.8)
        ax.set_title(tit, fontsize=12, fontweight="bold")
        ax.set_xlabel("PC1: Centralidade, Renda, Comércio (IPTU 2026) e Trilhos (47,6%)", fontsize=11, fontweight="bold")
        ax.set_ylabel("PC2: Adensamento Habitacional e Capilaridade de Ônibus (20,0%)", fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, fontsize=10)
        ax.grid(True)

    plt.tight_layout()
    plt.savefig("artifacts/figures/fig09_clusters_pca_k4_vs_k5.png", dpi=300, bbox_inches="tight")
    plt.close()

    # FIGURA 10: Mapa Geográfico de São Paulo (K=4 vs K=5)
    print("-> Gerando Figura 10: Mapa Geográfico de São Paulo (K=4 vs K=5)...")
    gdf_setores = gpd.read_file("data/ipvs/IPVS_2022.shp")
    sp_boundary = gdf_setores[gdf_setores["CD_MUN"] == "3550308"].dissolve().to_crs("EPSG:31983")
    gdf_pts = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["coord_x_utm23s"], df["coord_y_utm23s"]),
        crs="EPSG:31983",
    )

    fig, axes = plt.subplots(1, 2, figsize=(20, 12))
    for ax, col, cores, tit in [
        (axes[0], "nome_cluster_k4", cores_k4, "Mapa da Carteira SPP: Cenário K = 4 Clusters (Campeão Estatístico)"),
        (axes[1], "nome_cluster_k5", cores_k5, "Mapa da Carteira SPP: Cenário K = 5 Clusters (Desdobramento Intermediário)"),
    ]:
        sp_boundary.plot(ax=ax, color="#f0f0f0", edgecolor="#888888", linewidth=1.2, zorder=1)
        for nome, grp in gdf_pts.groupby(col):
            grp.plot(ax=ax, color=cores[nome], label=nome, markersize=80, edgecolor="k", linewidth=0.8, alpha=0.9, zorder=3)
        ax.set_title(tit, fontsize=13, fontweight="bold")
        ax.set_axis_off()
        ax.legend(loc="lower left", frameon=True, fontsize=10)

    plt.tight_layout()
    plt.savefig("artifacts/figures/fig10_mapa_espacial_sao_paulo_k4_vs_k5.png", dpi=300, bbox_inches="tight")
    plt.close()

    # FIGURA 11: Heatmap de Assinatura dos Centróides
    print("-> Gerando Figura 11: Heatmap de Assinatura dos Centróides...")
    scaler = StandardScaler()
    df_scaled = pd.DataFrame(scaler.fit_transform(df[FEATURE_COLS]), columns=SHORT_LABELS)
    df_scaled["cluster_k4"] = df["nome_cluster_k4"]
    df_scaled["cluster_k5"] = df["nome_cluster_k5"]

    heat_k4 = df_scaled.groupby("cluster_k4")[SHORT_LABELS].mean()
    heat_k5 = df_scaled.groupby("cluster_k5")[SHORT_LABELS].mean()

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    sns.heatmap(heat_k4, annot=True, fmt=".2f", cmap="vlag", vmin=-1.8, vmax=1.8, ax=axes[0], cbar_kws={"label": "Z-Score Médio"})
    axes[0].set_title("Heatmap de Perfil dos Centróides: Cenário K = 4 Clusters (Campeão Estatístico)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("")

    sns.heatmap(heat_k5, annot=True, fmt=".2f", cmap="vlag", vmin=-1.8, vmax=1.8, ax=axes[1], cbar_kws={"label": "Z-Score Médio"})
    axes[1].set_title("Heatmap de Perfil dos Centróides: Cenário K = 5 Clusters (Desdobramento Intermediário)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("")

    plt.tight_layout()
    plt.savefig("artifacts/figures/fig11_heatmap_perfis_centroides_k4_vs_k5.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("[OK] Figuras 09, 10 e 11 regeneradas com sucesso!")


if __name__ == "__main__":
    gerar_graficos_clusters()
