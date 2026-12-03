# -*- coding: utf-8 -*-
"""
Avaliação Robusta de Clusterização, Estabilidade Bootstrap, Modelos Alternativos (GMM / Ward),
Validação Externa (Post-Hoc) e Teste de Domain Shift contra a Malha de São Paulo (Fases P2 e P3.2).

Outputs gerados:
- artifacts/avaliacao_clusterizacao_completa.json
- artifacts/validacao_externa_clusters.csv
"""

import os
import json
import time
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from scipy.spatial import cKDTree
from scipy.cluster.hierarchy import linkage, fcluster, cophenet
from scipy.spatial.distance import pdist
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)

from src.models.transformers import (
    DomainTransform,
    OutOfDistributionDetector,
    calcular_hopkins_corrigido,
)
from src.features.calcular_bacias_spp import (
    TARGET_CRS,
    WALK_DISTANCE_M,
    BUS_DEDUP_RADIUS_M,
    deduplicar_pontos_espaciais,
)

FEATURE_COLS_FINAL = [
    "densidade_demografica_hab_km2",
    "renda_media_15min",
    "prop_pop_alta_vulnerabilidade_15min",
    "dist_estacao_alta_cap_m",
    "densidade_pontos_onibus_km2",
    "prop_area_con_comercial_iptu_15min",
    "densidade_equip_cultura_km2",
]


def tucker_congruence(v1: np.ndarray, v2: np.ndarray) -> float:
    """Coeficiente de congruência de Tucker (|cos theta|) entre dois vetores de loadings."""
    num = abs(float(np.dot(v1, v2)))
    den = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    return num / den if den > 0 else 0.0


def avaliar_estabilidade_bootstrap(Z: np.ndarray, k_list=(3, 4, 5, 6), n_boot=200, seed=42):
    rng = np.random.default_rng(seed)
    n = len(Z)
    resultados = {}
    for k in k_list:
        km_base = KMeans(n_clusters=k, init="k-means++", n_init=50, random_state=seed).fit(Z)
        base_lbl = km_base.labels_
        aris = []
        for b in range(n_boot):
            idx = rng.choice(n, size=n, replace=True)
            km_b = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=b).fit(Z[idx])
            aris.append(adjusted_rand_score(base_lbl, km_b.predict(Z)))
        aris = np.array(aris)
        resultados[int(k)] = {
            "ari_mean": round(float(aris.mean()), 4),
            "ari_std": round(float(aris.std()), 4),
            "ari_p05": round(float(np.percentile(aris, 5)), 4),
            "ari_p95": round(float(np.percentile(aris, 95)), 4),
            "silhouette": round(float(silhouette_score(Z, base_lbl)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(Z, base_lbl)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(Z, base_lbl)), 2),
            "inertia": round(float(km_base.inertia_), 2),
        }
    return resultados


def avaliar_gmm_e_ward(Z: np.ndarray, k_list=(3, 4, 5, 6), seed=42):
    # Ward Hierárquico
    Z_link = linkage(Z, method="ward")
    coph_r, _ = cophenet(Z_link, pdist(Z))

    gmm_res = {}
    ward_res = {}
    for k in k_list:
        km_lbl = KMeans(n_clusters=k, init="k-means++", n_init=50, random_state=seed).fit_predict(Z)
        w_lbl = fcluster(Z_link, t=k, criterion="maxclust")
        ward_res[int(k)] = {
            "ari_vs_kmeans": round(float(adjusted_rand_score(km_lbl, w_lbl)), 4),
            "silhouette": round(float(silhouette_score(Z, w_lbl)), 4),
        }

        gmm = GaussianMixture(
            n_components=k, covariance_type="full", n_init=30, random_state=seed
        ).fit(Z)
        g_lbl = gmm.predict(Z)
        probs = gmm.predict_proba(Z)
        max_p = probs.max(axis=1)
        gmm_res[int(k)] = {
            "bic": round(float(gmm.bic(Z)), 2),
            "aic": round(float(gmm.aic(Z)), 2),
            "silhouette": round(float(silhouette_score(Z, g_lbl)), 4),
            "ari_vs_kmeans": round(float(adjusted_rand_score(km_lbl, g_lbl)), 4),
            "mean_max_prob": round(float(max_p.mean()), 4),
            "pct_borderline_lt_070": round(float((max_p < 0.70).mean() * 100.0), 1),
        }

    return {"ward_cophenetic_r": round(float(coph_r), 4), "ward": ward_res, "gmm": gmm_res}


def testar_domain_shift_grade_sp(pca_spp: PCA, pipe_spp: Pipeline, espacamento_m: float = 2000.0):
    """
    Gera uma grade regular cobrindo a área urbanizada de São Paulo (pontos a cada 2.000m),
    extrai exatamente as 7 features do modelo campeão e compara os loadings do PCA da cidade
    inteira vs. os loadings ajustados nos 105 ativos da carteira SPP (Tucker congruence).
    """
    print(f"\n-> [Domain Shift P2.3] Construindo grade regular de SP ({espacamento_m:.0f}m)...")
    t0 = time.time()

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

    # Restringe a grade aos setores urbanos habitados (pop > 0 e C_IPVS válido)
    urban_union = gdf_setores[gdf_setores["populacao_total"] > 0].geometry.union_all()
    minx, miny, maxx, maxy = urban_union.bounds
    xs = np.arange(minx + espacamento_m / 2, maxx, espacamento_m)
    ys = np.arange(miny + espacamento_m / 2, maxy, espacamento_m)
    pts = [Point(x, y) for x in xs for y in ys if urban_union.contains(Point(x, y))]
    gdf_grid = gpd.GeoDataFrame(
        {"grid_id": range(1, len(pts) + 1)},
        geometry=pts,
        crs=TARGET_CRS,
    )
    print(f"   Grade gerada: {len(gdf_grid)} pontos regulares na área urbanizada de SP.")

    # Bacias pontuais de 1.000m (exatamente como no Produto 2 / Streamlit)
    gdf_bacias = gdf_grid.copy()
    gdf_bacias["geometry_ponto"] = gdf_grid.geometry
    gdf_bacias["geometry"] = gdf_grid.geometry.buffer(WALK_DISTANCE_M)

    # Censo + IPVS
    ov = gpd.overlay(gdf_setores, gdf_bacias[["grid_id", "geometry"]], how="intersection")
    ov["area_inter_m2"] = ov.geometry.area
    ov["frac"] = (ov["area_inter_m2"] / ov["area_setor_orig_m2"]).clip(upper=1.0)
    ov["pop_inter"] = ov["populacao_total"].fillna(0.0) * ov["frac"]
    ov["ipvs_num"] = pd.to_numeric(ov["C_IPVS"], errors="coerce")
    ov["renda_ok"] = ov["renda_media_responsavel"].notna()
    ov["ipvs_ok"] = ov["ipvs_num"].notna()
    ov["renda_pond"] = np.where(ov["renda_ok"], ov["renda_media_responsavel"] * ov["pop_inter"], 0.0)
    ov["pop_renda"] = np.where(ov["renda_ok"], ov["pop_inter"], 0.0)
    ov["pop_ipvs_alta"] = np.where(ov["ipvs_num"].isin([5.0, 6.0]), ov["pop_inter"], 0.0)
    ov["pop_ipvs"] = np.where(ov["ipvs_ok"], ov["pop_inter"], 0.0)

    g_soc = ov.groupby("grid_id").agg(
        area_sp_km2=("area_inter_m2", lambda s: s.sum() / 1e6),
        pop=("pop_inter", "sum"),
        renda_pond=("renda_pond", "sum"),
        pop_renda=("pop_renda", "sum"),
        pop_ipvs_alta=("pop_ipvs_alta", "sum"),
        pop_ipvs=("pop_ipvs", "sum"),
    )
    g_soc["densidade_demografica_hab_km2"] = g_soc["pop"] / g_soc["area_sp_km2"].replace(0, np.nan)
    g_soc["renda_media_15min"] = g_soc["renda_pond"] / g_soc["pop_renda"].replace(0, np.nan)
    g_soc["prop_pop_alta_vulnerabilidade_15min"] = (
        g_soc["pop_ipvs_alta"] / g_soc["pop_ipvs"].replace(0, np.nan)
    )

    # Metrô/Trem OPERANDO
    gdf_metro = gpd.read_file("data/metro/estacao_metro/estacao_metro_v2.shp").to_crs(TARGET_CRS)
    if "tx_situaca" in gdf_metro.columns:
        gdf_metro = gdf_metro[gdf_metro["tx_situaca"].str.upper() == "OPERANDO"]
    gdf_trem = gpd.read_file("data/trem/estacao_trem/estacao_trem_v2.shp").to_crs(TARGET_CRS)
    if "tx_situaca" in gdf_trem.columns:
        gdf_trem = gdf_trem[gdf_trem["tx_situaca"].str.upper() == "OPERANDO"]
    alta = pd.concat([gdf_metro[["geometry"]], gdf_trem[["geometry"]]], ignore_index=True)
    tree_alta = cKDTree(np.column_stack([alta.geometry.x, alta.geometry.y]))
    dists, _ = tree_alta.query(
        np.column_stack([gdf_bacias["geometry_ponto"].x, gdf_bacias["geometry_ponto"].y])
    )
    g_soc["dist_estacao_alta_cap_m"] = pd.Series(dists, index=gdf_bacias["grid_id"].values)

    # Ônibus deduplicado <35m
    gdf_onibus = deduplicar_pontos_espaciais(
        gpd.read_file("data/onibus/ponto_onibus/ponto_onibus.shp").to_crs(TARGET_CRS),
        raio_m=BUS_DEDUP_RADIUS_M,
    )
    j_bus = gpd.sjoin(gdf_onibus, gdf_bacias[["grid_id", "geometry"]], how="inner", predicate="within")
    g_soc["qtd_bus"] = g_soc.index.map(j_bus.groupby("grid_id").size()).fillna(0)
    g_soc["densidade_pontos_onibus_km2"] = g_soc["qtd_bus"] / g_soc["area_sp_km2"].replace(0, np.nan)

    # Cultura
    gdf_bib = gpd.read_file("data/equipamentos_cultura/bibliotecas/equipamento_cultura_bibliotecas_v3.shp").to_crs(TARGET_CRS)
    gdf_mus = gpd.read_file("data/equipamentos_cultura/museus/equipamento_cultura_museus_v3.shp").to_crs(TARGET_CRS)
    gdf_esp = gpd.read_file("data/equipamentos_cultura/espacos_culturais/equipamento_cultura_espacos_culturais_v3.shp").to_crs(TARGET_CRS)
    cult = gpd.GeoDataFrame(
        pd.concat([gdf_bib[["geometry"]], gdf_mus[["geometry"]], gdf_esp[["geometry"]]], ignore_index=True),
        crs=TARGET_CRS,
    )
    j_cult = gpd.sjoin(cult, gdf_bacias[["grid_id", "geometry"]], how="inner", predicate="within")
    g_soc["qtd_cult"] = g_soc.index.map(j_cult.groupby("grid_id").size()).fillna(0)
    g_soc["densidade_equip_cultura_km2"] = g_soc["qtd_cult"] / g_soc["area_sp_km2"].replace(0, np.nan)

    # IPTU 2026 comercial por quadra
    gdf_uso = gpd.read_file("data/uso_predominante_solo/uso_predominante_solo_2021_simples.shp").to_crs(TARGET_CRS)
    gdf_uso["cd_setor_q"] = gdf_uso["cd_setor_q"].astype(str).str.strip().str.zfill(6)
    gdf_uso["area_orig"] = gdf_uso.geometry.area
    df_iptu = pd.read_parquet("artifacts/spatial/iptu_2026_por_quadra.parquet")
    df_iptu["cd_setor_q"] = df_iptu["cd_setor_q"].astype(str).str.strip().str.zfill(6)
    gdf_uso = gdf_uso[["cd_setor_q", "area_orig", "geometry"]].merge(
        df_iptu[["cd_setor_q", "area_con_total", "area_con_com"]], on="cd_setor_q", how="left"
    )
    ov_u = gpd.overlay(gdf_uso, gdf_bacias[["grid_id", "geometry"]], how="intersection")
    ov_u["frac"] = (ov_u.geometry.area / ov_u["area_orig"].replace(0, np.nan)).clip(upper=1.0).fillna(0.0)
    ov_u["ac_tot"] = ov_u["area_con_total"].fillna(0.0) * ov_u["frac"]
    ov_u["ac_com"] = ov_u["area_con_com"].fillna(0.0) * ov_u["frac"]
    gu = ov_u.groupby("grid_id").agg(ac_tot=("ac_tot", "sum"), ac_com=("ac_com", "sum"))
    prop_com = (gu["ac_com"] / gu["ac_tot"].replace(0, np.nan)).fillna(0.0).clip(0.0, 1.0)
    g_soc["prop_area_con_comercial_iptu_15min"] = g_soc.index.map(prop_com).fillna(0.0)

    df_grid_valid = g_soc[FEATURE_COLS_FINAL].dropna().copy()
    print(f"   Pontos válidos da grade urbana de SP: {len(df_grid_valid)} (em {time.time() - t0:.1f}s)")

    # PCA ajustado na cidade inteira vs PCA ajustado na carteira SPP
    pipe_city = Pipeline([("dom", DomainTransform(FEATURE_COLS_FINAL)), ("sc", StandardScaler())])
    X_city = pipe_city.fit_transform(df_grid_valid.values)
    pca_city = PCA(n_components=3).fit(X_city)

    congruencias = {
        f"PC{i+1}": round(tucker_congruence(pca_spp.components_[i], pca_city.components_[i]), 4)
        for i in range(3)
    }

    # Checa qual fração da cidade de SP cai "dentro do domínio" do detector OOD da carteira SPP
    ood_spp = OutOfDistributionDetector().fit(pipe_spp.transform(
        pd.read_parquet("artifacts/spatial/features_carteira_spp.parquet")
        .drop_duplicates(subset=["coord_x_utm23s", "coord_y_utm23s"])[FEATURE_COLS_FINAL].values
    ))
    X_city_in_spp = pipe_spp.transform(df_grid_valid.values)
    _, _, statuses = ood_spp.predict_status(X_city_in_spp)
    s_series = pd.Series(statuses).value_counts(normalize=True) * 100.0

    return {
        "n_pontos_grade_sp": int(len(df_grid_valid)),
        "pve3_carteira_spp_pct": round(float(pca_spp.explained_variance_ratio_[:3].sum() * 100.0), 2),
        "pve3_cidade_sp_pct": round(float(pca_city.explained_variance_ratio_[:3].sum() * 100.0), 2),
        "tucker_congruence_loadings": congruencias,
        "cobertura_ood_cidade_pct": {k: round(float(v), 1) for k, v in s_series.to_dict().items()},
    }


def executar_avaliacao_completa():
    print("=" * 80)
    print("AVALIAÇÃO ROBUSTA DE CLUSTERIZAÇÃO, BOOTSTRAP, GMM, WARD E DOMAIN SHIFT")
    print("=" * 80)

    df = pd.read_parquet("artifacts/spatial/features_carteira_spp.parquet")
    mask_fit = ~df.duplicated(subset=["coord_x_utm23s", "coord_y_utm23s"], keep="first")
    df_u = df[mask_fit].reset_index(drop=True)

    pipe = Pipeline([("dom", DomainTransform(FEATURE_COLS_FINAL)), ("sc", StandardScaler())])
    X_fit = pipe.fit_transform(df_u[FEATURE_COLS_FINAL].values)
    pca = PCA().fit(X_fit)
    Z3 = pca.transform(X_fit)[:, :3]

    # 1. Hopkins corrigido (potência d=3 no espaço PCA 3D)
    h_mean, h_std = calcular_hopkins_corrigido(Z3, n_iter=200, seed=42)
    print(f"-> [P0.4] Hopkins Corrigido (PCA 3D, potência d=3, B=200): H = {h_mean:.3f} +/- {h_std:.3f}")

    # 2. Bootstrap Stability (B=200)
    boot_res = avaliar_estabilidade_bootstrap(Z3, k_list=(3, 4, 5, 6), n_boot=200, seed=42)
    print("\n-> [P2.1] Estabilidade Bootstrap K-Means (B=200):")
    for k, m in boot_res.items():
        print(
            f"   K={k} | Sil={m['silhouette']:.3f} | DB={m['davies_bouldin']:.3f} | "
            f"CH={m['calinski_harabasz']:.1f} | Boot ARI={m['ari_mean']:.3f} "
            f"(IC90%: [{m['ari_p05']:.3f}, {m['ari_p95']:.3f}])"
        )

    # 3. GMM & Ward
    alt_res = avaliar_gmm_e_ward(Z3, k_list=(3, 4, 5, 6), seed=42)
    print(f"\n-> [P2.1] Hierárquico Ward (Correlação Cofenética = {alt_res['ward_cophenetic_r']:.3f}):")
    for k, m in alt_res["ward"].items():
        print(f"   K={k} | ARI vs K-Means={m['ari_vs_kmeans']:.3f} | Silhueta Ward={m['silhouette']:.3f}")

    print("\n-> [P2.1] Gaussian Mixture Models (GMM - Soft Clustering):")
    for k, m in alt_res["gmm"].items():
        print(
            f"   K={k} | BIC={m['bic']:.1f} | AIC={m['aic']:.1f} | "
            f"ARI vs K-Means={m['ari_vs_kmeans']:.3f} | Prob. Máx Média={m['mean_max_prob']:.3f} | "
            f"Fronteira (p<0.70)={m['pct_borderline_lt_070']:.1f}%"
        )

    # 4. Domain Shift vs Grade Regular de São Paulo
    ds_res = testar_domain_shift_grade_sp(pca, pipe, espacamento_m=2000.0)
    print("\n-> [P2.3] Resultado Domain Shift (Carteira SPP vs Grade Regular de SP):")
    print(json.dumps(ds_res, indent=2, ensure_ascii=False))

    # 5. Validação Externa Post-Hoc (P3.2) com dados contratuais reais da carteira SPP
    X_all = pipe.transform(df[FEATURE_COLS_FINAL].values)
    Z3_all = pca.transform(X_all)[:, :3]
    km4 = KMeans(n_clusters=4, init="k-means++", n_init=50, random_state=42).fit(Z3)
    df["cluster_k4"] = km4.predict(Z3_all)

    # Batismo semântico determinístico
    k4_m = df.groupby("cluster_k4")[
        ["prop_area_con_comercial_iptu_15min", "renda_media_15min", "dist_estacao_alta_cap_m"]
    ].mean()
    c_com = k4_m["prop_area_con_comercial_iptu_15min"].idxmax()
    c_ext = k4_m["dist_estacao_alta_cap_m"].idxmax()
    rem = [c for c in range(4) if c not in [c_com, c_ext]]
    c_nob = k4_m.loc[rem, "renda_media_15min"].idxmax()
    c_per = [c for c in rem if c != c_nob][0]
    nomes_k4 = {
        c_com: "Centralidade Comercial e Conectividade",
        c_nob: "Polos Consolidados de Alta Renda",
        c_per: "Periferias Urbanas Densas",
        c_ext: "Extremos Desconectados e Mananciais",
    }
    df["nome_k4"] = df["cluster_k4"].map(nomes_k4)
    df["ppp_invest_num"] = pd.to_numeric(df["ppp_invest"], errors="coerce")

    val_ext = df.groupby("nome_k4").agg(
        qtd_ativos=("id_ativo", "count"),
        renda_media=("renda_media_15min", "mean"),
        valor_m2_iptu=("valor_m2_terreno_iptu_15min", "mean"),
        prop_com_iptu_pct=("prop_area_con_comercial_iptu_15min", lambda s: s.mean() * 100),
        prop_vuln56_pct=("prop_pop_alta_vulnerabilidade_15min", lambda s: s.mean() * 100),
        area_mediana_m2=("area_declarada_m2", "median"),
        invest_mediano=("ppp_invest_num", "median"),
        pct_concessao_comum=("ppp_modali", lambda s: (s.astype(str).str.contains("Comum", case=False)).mean() * 100),
        pct_ppp_admin_patroc=("ppp_modali", lambda s: (s.astype(str).str.contains("PPP|Admin|Patroc", case=False)).mean() * 100),
    ).round(2)

    print("\n-> [P3.2] Validação Externa Post-Hoc (Cruzamento Clusters K=4 x Variáveis Externas/Contratuais):")
    print(val_ext.to_string())

    print("\n-> Cruzamento Cluster K=4 x Modalidade Contratual Real (`ppp_modali`):")
    print(pd.crosstab(df["nome_k4"], df["ppp_modali"].fillna("Não Informado"), margins=True).to_string())

    val_ext.to_csv("artifacts/validacao_externa_clusters.csv", sep=";", decimal=",", encoding="utf-8-sig")

    summary = {
        "features": FEATURE_COLS_FINAL,
        "pca_pve_pct": [round(float(x * 100), 2) for x in pca.explained_variance_ratio_],
        "pca_eigenvalues": [round(float(x), 3) for x in pca.explained_variance_],
        "hopkins_pca3_d3": {"mean": round(h_mean, 4), "std": round(h_std, 4)},
        "bootstrap_kmeans": boot_res,
        "modelos_alternativos": alt_res,
        "domain_shift_sp": ds_res,
    }
    with open("artifacts/avaliacao_clusterizacao_completa.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n[OK] Resultados salvos em artifacts/avaliacao_clusterizacao_completa.json e validacao_externa_clusters.csv")


if __name__ == "__main__":
    executar_avaliacao_completa()
