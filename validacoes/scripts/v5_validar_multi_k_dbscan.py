# -*- coding: utf-8 -*-
"""
Fase V5 — Análise K-Means Multi-K (K=2..8), Gap Statistic, Silhuetas, DBSCAN/HDBSCAN, K-Medoids e GMM.

Gera os outputs em `validacoes/v5_clusterizacao_multi_k_dbscan/`:
- tabelas/evolucao_multi_k_perfis.csv
- tabelas/ativos_por_k2_a_k8.csv
- tabelas/ativos_silhueta_baixa.csv
- tabelas/gap_statistic.csv
- tabelas/dbscan_hdbscan_grid.csv
- tabelas/dbscan_ruido_vs_mahalanobis.csv
- tabelas/kmedoids_e_gmm_covariancias.csv
- figuras/clustree_k2_a_k8.png
- figuras/silhuetas_por_amostra.png
- figuras/dbscan_kdistance_e_clusters.png
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    davies_bouldin_score,
    adjusted_rand_score,
)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.models.transformers import OutOfDistributionDetector
from validacoes.scripts.v3_validar_normalizacoes import DomainTransformV2

OUT_DIR = "validacoes/v5_clusterizacao_multi_k_dbscan"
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


def pam_kmedoids(X: np.ndarray, k: int, metric: str = "euclidean", seed: int = 42, max_iter: int = 100):
    """Implementação determinística de PAM (Partitioning Around Medoids) para n=106."""
    D = cdist(X, X, metric="cityblock" if metric == "l1" else "euclidean")
    n = len(X)
    rng = np.random.default_rng(seed)
    # Inicialização k-medoids++ gulosa
    medoids = [int(np.argmin(D.sum(axis=1)))]
    for _ in range(1, k):
        dist_min = D[:, medoids].min(axis=1)
        medoids.append(int(np.argmax(dist_min)))
    medoids = np.array(medoids, dtype=int)

    for _ in range(max_iter):
        labels = np.argmin(D[:, medoids], axis=1)
        new_medoids = medoids.copy()
        for c in range(k):
            idx = np.where(labels == c)[0]
            if len(idx) == 0:
                continue
            sub_D = D[np.ix_(idx, idx)]
            new_medoids[c] = idx[int(np.argmin(sub_D.sum(axis=1)))]
        if np.array_equal(new_medoids, medoids):
            break
        medoids = new_medoids
    labels = np.argmin(D[:, medoids], axis=1)
    total_cost = float(np.sum(D[np.arange(n), medoids[labels]]))
    return labels, medoids, total_cost


def calcular_gap_statistic(X: np.ndarray, k_max: int = 8, B: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    n, d = X.shape

    rows = []
    for k in range(1, k_max + 1):
        km = KMeans(n_clusters=k, n_init=30, random_state=42).fit(X)
        wk = float(km.inertia_)
        log_wk = np.log(wk) if wk > 0 else 0.0

        ref_log_wks = np.zeros(B)
        for b in range(B):
            U = rng.uniform(mins, maxs, size=(n, d))
            km_u = KMeans(n_clusters=k, n_init=10, random_state=42).fit(U)
            ref_log_wks[b] = np.log(km_u.inertia_) if km_u.inertia_ > 0 else 0.0

        gap = float(np.mean(ref_log_wks) - log_wk)
        sk = float(np.std(ref_log_wks, ddof=1) * np.sqrt(1.0 + 1.0 / B))
        sil = float(silhouette_score(X, km.labels_)) if k >= 2 else np.nan
        rows.append(
            {
                "K": k,
                "inertia": round(wk, 2),
                "log_Wk": round(log_wk, 4),
                "E_log_Wk_ref": round(float(np.mean(ref_log_wks)), 4),
                "gap": round(gap, 4),
                "sk_1se": round(sk, 4),
                "silhueta": round(sil, 4) if not np.isnan(sil) else np.nan,
            }
        )

    df_gap = pd.DataFrame(rows)
    # Regra 1-SE: menor K tal que Gap(K) >= Gap(K+1) - s_{K+1}
    df_gap["criterio_1se_ok"] = False
    for i in range(len(df_gap) - 1):
        if df_gap.loc[i, "gap"] >= df_gap.loc[i + 1, "gap"] - df_gap.loc[i + 1, "sk_1se"]:
            df_gap.loc[i, "criterio_1se_ok"] = True
            break
    return df_gap


def rodar_multi_k(df: pd.DataFrame, E_3: np.ndarray):
    df_ativos = df[["id_ativo", "ppp", "Parceria", "ppp_modali", "valor_m2_terreno_iptu_15min"]].copy()
    perfis_rows = []
    labels_by_k = {}

    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=50, random_state=42)
        lbl = km.fit_predict(E_3)
        labels_by_k[k] = lbl
        df_ativos[f"K{k}"] = lbl

        sil_k = float(silhouette_score(E_3, lbl))
        db_k = float(davies_bouldin_score(E_3, lbl))

        for c in range(k):
            mask = lbl == c
            sub = df.loc[mask]
            mod_str = sub["ppp_modali"].fillna("NA").str.upper()
            pct_concessao = float(mod_str.str.contains("CONCESS").mean() * 100.0)
            pct_ppp = float(mod_str.str.contains("PPP").mean() * 100.0)
            row = {
                "K": k,
                "cluster": c,
                "n_ativos": int(mask.sum()),
                "pct_carteira": round(float(mask.mean() * 100.0), 2),
                "silhueta_global_K": round(sil_k, 4),
                "davies_bouldin_K": round(db_k, 4),
                "valor_m2_iptu_media": round(float(sub["valor_m2_terreno_iptu_15min"].mean()), 2),
                "pct_concessao_comum": round(pct_concessao, 1),
                "pct_ppp": round(pct_ppp, 1),
            }
            for col in FEATURE_COLS_FINAL:
                row[f"media_{col}"] = round(float(sub[col].mean()), 3)
            perfis_rows.append(row)

    df_perfis = pd.DataFrame(perfis_rows)
    df_perfis.to_csv(os.path.join(TAB_DIR, "evolucao_multi_k_perfis.csv"), index=False)
    df_ativos.to_csv(os.path.join(TAB_DIR, "ativos_por_k2_a_k8.csv"), index=False)

    # Clustree (K=2..8)
    fig, ax = plt.subplots(figsize=(14, 8))
    ks = list(range(2, 9))
    pos = {}
    for k in ks:
        for c in range(k):
            x = (c + 0.5) / k
            y = 9 - k
            pos[(k, c)] = (x, y)

    # Arestas de transição K -> K+1
    for idx_k in range(len(ks) - 1):
        k1, k2 = ks[idx_k], ks[idx_k + 1]
        l1, l2 = labels_by_k[k1], labels_by_k[k2]
        for c1 in range(k1):
            n_c1 = int(np.sum(l1 == c1))
            for c2 in range(k2):
                overlap = int(np.sum((l1 == c1) & (l2 == c2)))
                if overlap > 0:
                    x1, y1 = pos[(k1, c1)]
                    x2, y2 = pos[(k2, c2)]
                    prop = overlap / max(1, n_c1)
                    lw = 0.6 + 5.5 * (overlap / len(df))
                    alpha = 0.25 + 0.7 * prop
                    ax.plot([x1, x2], [y1, y2], color="#4C78A8", linewidth=lw, alpha=alpha, zorder=1)
                    if overlap >= 4:
                        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                        ax.text(mx, my, str(overlap), fontsize=7, color="#222222", ha="center", va="center",
                                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75), zorder=2)

    # Nós
    cmap = plt.get_cmap("tab10")
    for k in ks:
        lbl = labels_by_k[k]
        for c in range(k):
            x, y = pos[(k, c)]
            cnt = int(np.sum(lbl == c))
            size = 180 + 18 * cnt
            ax.scatter(x, y, s=size, color=cmap(c % 10), edgecolors="#222222", linewidth=1.2, zorder=3)
            ax.text(x, y, f"C{c}\n({cnt})", ha="center", va="center", fontsize=8, fontweight="bold", color="white", zorder=4)

    ax.set_yticks([9 - k for k in ks])
    ax.set_yticklabels([f"K = {k}" for k in ks], fontsize=10, fontweight="bold")
    ax.set_xticks([])
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(0.4, 7.6)
    ax.set_title("Clustree — Ramificação e Migração de Ativos de K=2 até K=8 (Carteira SPP, n=106)", fontsize=13, fontweight="bold")
    for spine in ["top", "right", "bottom"]:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "clustree_k2_a_k8.png"), dpi=160)
    plt.close(fig)

    return labels_by_k


def rodar_silhuetas_detalhadas(df: pd.DataFrame, E_3: np.ndarray, labels_by_k: dict):
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    axes = axes.flatten()
    low_rows = []

    for idx, k in enumerate([3, 4, 5, 6]):
        ax = axes[idx]
        lbl = labels_by_k[k]
        sil_avg = float(silhouette_score(E_3, lbl))
        sample_sils = silhouette_samples(E_3, lbl)

        for i in range(len(df)):
            if sample_sils[i] < 0.10:
                low_rows.append(
                    {
                        "K": k,
                        "id_ativo": int(df.iloc[i]["id_ativo"]),
                        "ppp": df.iloc[i]["ppp"],
                        "Parceria": df.iloc[i]["Parceria"],
                        "cluster": int(lbl[i]),
                        "silhueta_amostra": round(float(sample_sils[i]), 4),
                        "negativa": bool(sample_sils[i] < 0.0),
                    }
                )

        y_lower = 5
        for c in range(k):
            ith_sils = np.sort(sample_sils[lbl == c])
            size_c = len(ith_sils)
            y_upper = y_lower + size_c
            color = cm.tab10(c % 10)
            ax.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_sils, facecolor=color, edgecolor=color, alpha=0.8)
            ax.text(-0.08, y_lower + 0.5 * size_c, f"C{c} ({size_c})", fontsize=9, fontweight="bold")
            y_lower = y_upper + 5

        ax.axvline(sil_avg, color="red", linestyle="--", linewidth=1.5, label=f"Média = {sil_avg:.3f}")
        ax.axvline(0.0, color="black", linestyle="-", linewidth=0.8)
        ax.set_xlim(-0.25, 0.85)
        ax.set_ylim(0, y_lower)
        ax.set_title(f"K = {k} (Silhueta Média = {sil_avg:.4f} | <0,10: {sum(sample_sils < 0.10)})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Coeficiente de Silhueta")
        ax.set_ylabel("Amostras Ordenadas por Cluster")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="x", alpha=0.3, linestyle="--")

    plt.suptitle("Diagnóstico de Silhueta por Amostra (K=3, 4, 5, 6)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(FIG_DIR, "silhuetas_por_amostra.png"), dpi=160)
    plt.close(fig)

    df_low = pd.DataFrame(low_rows).sort_values(["K", "silhueta_amostra"])
    df_low.to_csv(os.path.join(TAB_DIR, "ativos_silhueta_baixa.csv"), index=False)
    return df_low


def rodar_dbscan_hdbscan(df: pd.DataFrame, Z_full: np.ndarray, E_2: np.ndarray, E_3: np.ndarray, lbl_km4: np.ndarray):
    spaces = {
        "PCA_2D": E_2,
        "PCA_3D": E_3,
        "7D_Padronizado": Z_full,
    }
    min_samples_list = [3, 4, 5, 6, 8]
    grid_rows = []

    best_dbscan = None
    best_dbscan_score = -999.0
    best_dbscan_labels = None

    for sp_name, X_sp in spaces.items():
        # Faixa adaptativa de eps baseada na distribuição de 4-distâncias
        nbrs = NearestNeighbors(n_neighbors=4).fit(X_sp)
        dists, _ = nbrs.kneighbors(X_sp)
        k4 = np.sort(dists[:, 3])
        eps_min = max(0.2, float(np.percentile(k4, 15)))
        eps_max = float(np.percentile(k4, 98)) * 1.15
        eps_vals = np.round(np.linspace(eps_min, eps_max, 15), 3)

        for ms in min_samples_list:
            for eps in eps_vals:
                lbl = DBSCAN(eps=float(eps), min_samples=ms).fit_predict(X_sp)
                n_clusters = len(set(lbl) - {-1})
                n_noise = int(np.sum(lbl == -1))
                pct_noise = round(100.0 * n_noise / len(lbl), 2)
                counts = [int(np.sum(lbl == c)) for c in set(lbl) if c != -1]
                max_c = max(counts) if counts else 0
                min_c = min(counts) if counts else 0

                mask_ok = lbl != -1
                if n_clusters >= 2 and np.sum(mask_ok) > n_clusters:
                    sil = round(float(silhouette_score(X_sp[mask_ok], lbl[mask_ok])), 4)
                    db = round(float(davies_bouldin_score(X_sp[mask_ok], lbl[mask_ok])), 4)
                else:
                    sil, db = np.nan, np.nan
                ari_km = round(float(adjusted_rand_score(lbl_km4, lbl)), 4)

                grid_rows.append(
                    {
                        "algoritmo": "DBSCAN",
                        "espaco": sp_name,
                        "eps": float(eps),
                        "min_samples_ou_cluster_size": ms,
                        "n_clusters": n_clusters,
                        "n_ruido": n_noise,
                        "pct_ruido": pct_noise,
                        "maior_cluster": max_c,
                        "menor_cluster": min_c,
                        "silhueta_nao_ruido": sil,
                        "davies_bouldin_nao_ruido": db,
                        "ari_vs_kmeans_k4": ari_km,
                    }
                )

                if sp_name == "PCA_3D" and n_clusters >= 2 and not np.isnan(sil):
                    score = sil - 0.005 * pct_noise
                    if score > best_dbscan_score:
                        best_dbscan_score = score
                        best_dbscan = (eps, ms, n_clusters, pct_noise, sil)
                        best_dbscan_labels = lbl

        # HDBSCAN
        for mcs in [4, 5, 6, 8, 10]:
            hdb = HDBSCAN(min_cluster_size=mcs)
            lbl_h = hdb.fit_predict(X_sp)
            n_clusters = len(set(lbl_h) - {-1})
            n_noise = int(np.sum(lbl_h == -1))
            pct_noise = round(100.0 * n_noise / len(lbl_h), 2)
            counts = [int(np.sum(lbl_h == c)) for c in set(lbl_h) if c != -1]
            mask_ok = lbl_h != -1
            if n_clusters >= 2 and np.sum(mask_ok) > n_clusters:
                sil = round(float(silhouette_score(X_sp[mask_ok], lbl_h[mask_ok])), 4)
                db = round(float(davies_bouldin_score(X_sp[mask_ok], lbl_h[mask_ok])), 4)
            else:
                sil, db = np.nan, np.nan
            ari_km = round(float(adjusted_rand_score(lbl_km4, lbl_h)), 4)
            grid_rows.append(
                {
                    "algoritmo": "HDBSCAN",
                    "espaco": sp_name,
                    "eps": np.nan,
                    "min_samples_ou_cluster_size": mcs,
                    "n_clusters": n_clusters,
                    "n_ruido": n_noise,
                    "pct_ruido": pct_noise,
                    "maior_cluster": max(counts) if counts else 0,
                    "menor_cluster": min(counts) if counts else 0,
                    "silhueta_nao_ruido": sil,
                    "davies_bouldin_nao_ruido": db,
                    "ari_vs_kmeans_k4": ari_km,
                }
            )

    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(os.path.join(TAB_DIR, "dbscan_hdbscan_grid.csv"), index=False)

    # Cruzamento de ruído (-1) com Mahalanobis OOD (7D)
    ood = OutOfDistributionDetector(alpha_warn=0.01, alpha_alert=0.001).fit(Z_full)
    d2, p_vals, statuses = ood.predict_status(Z_full)
    hdb_3d_5 = HDBSCAN(min_cluster_size=5).fit_predict(E_3)
    if best_dbscan_labels is None:
        best_dbscan_labels = DBSCAN(eps=1.0, min_samples=4).fit_predict(E_3)
        best_dbscan = (1.0, 4, len(set(best_dbscan_labels) - {-1}), round(100 * np.mean(best_dbscan_labels == -1), 2), np.nan)

    ruido_rows = []
    for i in range(len(df)):
        is_db_noise = best_dbscan_labels[i] == -1
        is_hdb_noise = hdb_3d_5[i] == -1
        is_ood = statuses[i] != "DENTRO_DO_DOMINIO"
        if is_db_noise or is_hdb_noise or is_ood:
            ruido_rows.append(
                {
                    "id_ativo": int(df.iloc[i]["id_ativo"]),
                    "ppp": df.iloc[i]["ppp"],
                    "Parceria": df.iloc[i]["Parceria"],
                    "cluster_kmeans_k4": int(lbl_km4[i]),
                    "dbscan_best_pca3d_label": int(best_dbscan_labels[i]),
                    "hdbscan_mcs5_pca3d_label": int(hdb_3d_5[i]),
                    "mahalanobis_d2": round(float(d2[i]), 3),
                    "mahalanobis_p_val": round(float(p_vals[i]), 5),
                    "status_ood": statuses[i],
                }
            )
    pd.DataFrame(ruido_rows).sort_values("mahalanobis_d2", ascending=False).to_csv(
        os.path.join(TAB_DIR, "dbscan_ruido_vs_mahalanobis.csv"), index=False
    )

    # Figura DBSCAN: k-distance + heatmap PCA_3D + comparação PC1xPC2
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0])

    # (0,0) k-distance plot PCA 3D
    ax_kd = fig.add_subplot(gs[0, 0])
    for ms in min_samples_list:
        nbrs = NearestNeighbors(n_neighbors=ms).fit(E_3)
        dists, _ = nbrs.kneighbors(E_3)
        ax_kd.plot(np.sort(dists[:, ms - 1]), label=f"k = {ms}")
    ax_kd.set_title("k-Distance Plot (PCA 3D)", fontsize=11, fontweight="bold")
    ax_kd.set_xlabel("Pontos Ordenados (n=106)")
    ax_kd.set_ylabel("Distância ao k-ésimo Vizinho")
    ax_kd.legend(fontsize=8)
    ax_kd.grid(alpha=0.3, linestyle="--")

    # (0,1) Heatmap nº de clusters (PCA 3D)
    ax_hm1 = fig.add_subplot(gs[0, 1])
    sub_3d = df_grid[(df_grid["algoritmo"] == "DBSCAN") & (df_grid["espaco"] == "PCA_3D")]
    piv_nc = sub_3d.pivot(index="min_samples_ou_cluster_size", columns="eps", values="n_clusters")
    im1 = ax_hm1.imshow(piv_nc.values, cmap="viridis", aspect="auto")
    ax_hm1.set_xticks(range(len(piv_nc.columns)))
    ax_hm1.set_xticklabels([f"{c:.2f}" for c in piv_nc.columns], rotation=45, fontsize=7)
    ax_hm1.set_yticks(range(len(piv_nc.index)))
    ax_hm1.set_yticklabels(piv_nc.index, fontsize=8)
    for r in range(piv_nc.shape[0]):
        for c in range(piv_nc.shape[1]):
            ax_hm1.text(c, r, str(int(piv_nc.values[r, c])), ha="center", va="center", color="white", fontsize=7)
    ax_hm1.set_title("DBSCAN PCA 3D: Nº de Clusters (excluindo ruído)", fontsize=11, fontweight="bold")
    ax_hm1.set_xlabel("eps")
    ax_hm1.set_ylabel("min_samples")

    # (0,2) Heatmap % ruído (PCA 3D)
    ax_hm2 = fig.add_subplot(gs[0, 2])
    piv_ns = sub_3d.pivot(index="min_samples_ou_cluster_size", columns="eps", values="pct_ruido")
    im2 = ax_hm2.imshow(piv_ns.values, cmap="Reds", aspect="auto", vmin=0, vmax=100)
    ax_hm2.set_xticks(range(len(piv_ns.columns)))
    ax_hm2.set_xticklabels([f"{c:.2f}" for c in piv_ns.columns], rotation=45, fontsize=7)
    ax_hm2.set_yticks(range(len(piv_ns.index)))
    ax_hm2.set_yticklabels(piv_ns.index, fontsize=8)
    for r in range(piv_ns.shape[0]):
        for c in range(piv_ns.shape[1]):
            ax_hm2.text(c, r, f"{piv_ns.values[r, c]:.0f}%", ha="center", va="center", color="black" if piv_ns.values[r, c] < 55 else "white", fontsize=6.5)
    ax_hm2.set_title("DBSCAN PCA 3D: % Pontos de Ruído (-1)", fontsize=11, fontweight="bold")
    ax_hm2.set_xlabel("eps")
    ax_hm2.set_ylabel("min_samples")

    # Linha 2: Projeção PC1 x PC2 comparando K-Means K=4, Melhor DBSCAN e HDBSCAN
    configs_plot = [
        (gs[1, 0], lbl_km4, "K-Means (K=4, 0% ruído)"),
        (gs[1, 1], best_dbscan_labels, f"DBSCAN PCA 3D (eps={best_dbscan[0]}, ms={best_dbscan[1]}, ruído={best_dbscan[3]}%)"),
        (gs[1, 2], hdb_3d_5, f"HDBSCAN PCA 3D (mcs=5, ruído={100*np.mean(hdb_3d_5==-1):.1f}%)"),
    ]
    for slot, lbl_p, title_p in configs_plot:
        ax_p = fig.add_subplot(slot)
        for c in sorted(set(lbl_p)):
            m = lbl_p == c
            if c == -1:
                ax_p.scatter(E_2[m, 0], E_2[m, 1], c="black", marker="x", s=45, label=f"Ruído -1 (n={m.sum()})", zorder=5)
            else:
                ax_p.scatter(E_2[m, 0], E_2[m, 1], s=36, alpha=0.82, label=f"C{c} (n={m.sum()})")
        ax_p.set_title(title_p, fontsize=10, fontweight="bold")
        ax_p.set_xlabel("PC1")
        ax_p.set_ylabel("PC2")
        ax_p.grid(alpha=0.25, linestyle="--")
        ax_p.legend(fontsize=7.5)

    plt.suptitle("Diagnóstico de Densidade (DBSCAN & HDBSCAN) vs. Partição K-Means (K=4)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(FIG_DIR, "dbscan_kdistance_e_clusters.png"), dpi=160)
    plt.close(fig)

    return df_grid, best_dbscan


def rodar_kmedoids_e_gmm(df: pd.DataFrame, E_3: np.ndarray, labels_by_k: dict):
    rows = []

    # K-Medoids (PAM)
    for k in [3, 4, 5]:
        for metric in ["euclidean", "l1"]:
            lbl_m, med_idx, cost = pam_kmedoids(E_3, k=k, metric=metric, seed=42)
            sil = float(silhouette_score(E_3, lbl_m))
            ari_km = float(adjusted_rand_score(labels_by_k[k], lbl_m))
            med_ativos = " | ".join([f"C{c}: {df.iloc[m]['ppp']} (id={int(df.iloc[m]['id_ativo'])})" for c, m in enumerate(med_idx)])
            rows.append(
                {
                    "modelo": "K-Medoids (PAM)",
                    "variante": metric,
                    "K": k,
                    "silhueta": round(sil, 4),
                    "ari_vs_kmeans_mesmo_K": round(ari_km, 4),
                    "bic": np.nan,
                    "aic": np.nan,
                    "custo_ou_detalhe": round(cost, 2),
                    "medoides_ou_obs": med_ativos,
                }
            )

    # GMM com seleção de covariância
    for k in range(2, 7):
        for cov_type in ["spherical", "tied", "diag", "full"]:
            gmm = GaussianMixture(n_components=k, covariance_type=cov_type, n_init=10, random_state=42)
            lbl_g = gmm.fit_predict(E_3)
            sil = float(silhouette_score(E_3, lbl_g))
            ari_km = float(adjusted_rand_score(labels_by_k[k], lbl_g))
            rows.append(
                {
                    "modelo": "GMM",
                    "variante": cov_type,
                    "K": k,
                    "silhueta": round(sil, 4),
                    "ari_vs_kmeans_mesmo_K": round(ari_km, 4),
                    "bic": round(float(gmm.bic(E_3)), 2),
                    "aic": round(float(gmm.aic(E_3)), 2),
                    "custo_ou_detalhe": np.nan,
                    "medoides_ou_obs": f"converged={gmm.converged_}",
                }
            )

    df_kg = pd.DataFrame(rows)
    df_kg.to_csv(os.path.join(TAB_DIR, "kmedoids_e_gmm_covariancias.csv"), index=False)
    return df_kg


def main():
    os.makedirs(TAB_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    df = pd.read_parquet("artifacts/spatial/features_carteira_spp.parquet")
    X_raw = df[FEATURE_COLS_FINAL].values
    Z_full = StandardScaler().fit_transform(DomainTransformV2(FEATURE_COLS_FINAL).fit_transform(X_raw))

    pca_3 = PCA(n_components=3, random_state=42)
    E_3 = pca_3.fit_transform(Z_full)
    E_2 = E_3[:, :2]

    labels_by_k = rodar_multi_k(df, E_3)
    df_gap = calcular_gap_statistic(E_3, k_max=8, B=100, seed=42)
    df_gap.to_csv(os.path.join(TAB_DIR, "gap_statistic.csv"), index=False)

    df_low = rodar_silhuetas_detalhadas(df, E_3, labels_by_k)
    df_grid, best_db = rodar_dbscan_hdbscan(df, Z_full, E_2, E_3, labels_by_k[4])
    df_kg = rodar_kmedoids_e_gmm(df, E_3, labels_by_k)

    k_gap_1se = df_gap.loc[df_gap["criterio_1se_ok"], "K"].tolist()
    best_gmm = df_kg[df_kg["modelo"] == "GMM"].sort_values("bic").iloc[0]
    kmed_4 = df_kg[(df_kg["modelo"] == "K-Medoids (PAM)") & (df_kg["K"] == 4) & (df_kg["variante"] == "euclidean")].iloc[0]

    print("=== FASE V5 CONCLUIDA ===")
    print("Silhuetas K=2..8:", {k: round(float(silhouette_score(E_3, labels_by_k[k])), 4) for k in range(2, 9)})
    print(f"Gap Statistic 1-SE K={k_gap_1se} | Max Gap K={int(df_gap.loc[df_gap['gap'].idxmax(), 'K'])}")
    print("Amostras silhueta <0.10 por K:", df_low.groupby("K").size().to_dict())
    print(f"Melhor DBSCAN PCA 3D: eps={best_db[0]}, ms={best_db[1]}, clusters={best_db[2]}, ruido={best_db[3]}%, sil={best_db[4]}")
    print(f"K-Medoids K=4 (euclid): sil={kmed_4['silhueta']}, ARI_vs_KM={kmed_4['ari_vs_kmeans_mesmo_K']}")
    print(f"Melhor GMM (BIC): K={int(best_gmm['K'])}, cov={best_gmm['variante']}, BIC={best_gmm['bic']}, sil={best_gmm['silhueta']}")


if __name__ == "__main__":
    main()
