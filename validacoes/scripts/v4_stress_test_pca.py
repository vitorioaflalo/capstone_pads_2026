# -*- coding: utf-8 -*-
"""
Fase V4 — Testes de Estresse do PCA, Análise Paralela de Horn e t-SNE Diagnóstico.

Gera os outputs em `validacoes/v4_pca_estresse/`:
- tabelas/stress_remocao_top_variaveis.csv
- tabelas/ativos_migrados_por_cenario_pca.csv
- tabelas/comparativo_dimensoes_pca_e_horn.csv
- figuras/horn_e_degradacao_ari.png
- figuras/tsne_diagnostico_nao_linear.png
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2_contingency
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from validacoes.scripts.v3_validar_normalizacoes import DomainTransformV2

OUT_DIR = "validacoes/v4_pca_estresse"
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


def alinhar_rotulos_hungarian(y_ref: np.ndarray, y_new: np.ndarray, k: int = 4) -> np.ndarray:
    """Alinha os rótulos de `y_new` aos de `y_ref` via algoritmo húngaro (máxima sobreposição)."""
    cost = np.zeros((k, k), dtype=int)
    for i in range(k):
        for j in range(k):
            cost[i, j] = -int(np.sum((y_ref == i) & (y_new == j)))
    row_ind, col_ind = linear_sum_assignment(cost)
    mapping = {col_ind[i]: row_ind[i] for i in range(len(row_ind))}
    return np.array([mapping.get(int(lbl), int(lbl)) for lbl in y_new])


def cramers_v(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    tab = pd.crosstab(x, y)
    chi2, p, _, _ = chi2_contingency(tab)
    n = tab.sum().sum()
    r, k = tab.shape
    phi2 = chi2 / n
    v = np.sqrt(phi2 / max(1, min(k - 1, r - 1)))
    return float(v), float(p)


def bootstrap_ari_espaco(X_raw: np.ndarray, cols: list[str], n_pcs: int | None, whiten: bool = False, n_boot: int = 100, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(X_raw)

    def fit_pred(X_tr, X_ev):
        dt = DomainTransformV2(cols)
        sc = StandardScaler()
        Z_tr = sc.fit_transform(dt.fit_transform(X_tr))
        Z_ev = sc.transform(dt.transform(X_ev))
        if n_pcs is not None:
            pca = PCA(n_components=min(n_pcs, Z_tr.shape[1]), whiten=whiten, random_state=42)
            E_tr = pca.fit_transform(Z_tr)
            E_ev = pca.transform(Z_ev)
        else:
            E_tr, E_ev = Z_tr, Z_ev
        km = KMeans(n_clusters=4, n_init=20, random_state=42).fit(E_tr)
        return km.predict(E_ev)

    ref_lbl = fit_pred(X_raw, X_raw)
    aris = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        u_idx = np.unique(idx)
        lbl_u = fit_pred(X_raw[idx], X_raw[u_idx])
        aris.append(adjusted_rand_score(ref_lbl[u_idx], lbl_u))
    return float(np.mean(aris)), float(np.std(aris))


def horn_parallel_analysis(n_samples: int, n_features: int, n_sim: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    eig_sim = np.zeros((n_sim, n_features))
    for i in range(n_sim):
        X_rand = rng.normal(size=(n_samples, n_features))
        corr = np.corrcoef(X_rand, rowvar=False)
        vals = np.linalg.eigvalsh(corr)[::-1]
        eig_sim[i, :] = vals
    return eig_sim.mean(axis=0), np.percentile(eig_sim, 95, axis=0)


def main():
    os.makedirs(TAB_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    df = pd.read_parquet("artifacts/spatial/features_carteira_spp.parquet")
    X_full = df[FEATURE_COLS_FINAL].values

    # Baseline completo (DomainTransform v2 + StandardScaler + 3 PCs)
    dt_full = DomainTransformV2(FEATURE_COLS_FINAL)
    sc_full = StandardScaler()
    Z_full = sc_full.fit_transform(dt_full.fit_transform(X_full))
    pca_full = PCA(n_components=len(FEATURE_COLS_FINAL), random_state=42).fit(Z_full)
    eig_real = pca_full.explained_variance_

    pca_3 = PCA(n_components=3, random_state=42)
    E_3 = pca_3.fit_transform(Z_full)
    lbl_ref = KMeans(n_clusters=4, n_init=50, random_state=42).fit_predict(E_3)

    # Identifica Top-1, Top-2, Top-3 em PC1
    pc1_abs = np.abs(pca_full.components_[0])
    order_pc1 = [FEATURE_COLS_FINAL[i] for i in np.argsort(pc1_abs)[::-1]]

    cenarios = [
        ("Baseline_Completo_7vars", []),
        ("Sem_Top1_PC1", order_pc1[:1]),
        ("Sem_Top2_PC1", order_pc1[:2]),
        ("Sem_Top3_PC1", order_pc1[:3]),
        ("Sem_Pilar_Socioeconomico", ["renda_media_15min", "prop_pop_alta_vulnerabilidade_15min"]),
        ("Sem_Pilar_Comercio_Cultura", ["prop_area_con_comercial_iptu_15min", "densidade_equip_cultura_km2"]),
        ("Sem_Pilar_Mobilidade", ["dist_estacao_alta_cap_m", "densidade_pontos_onibus_km2"]),
    ]

    stress_rows = []
    migrated_rows = []

    for nome, removidas in cenarios:
        cols_keep = [c for c in FEATURE_COLS_FINAL if c not in removidas]
        X_sub = df[cols_keep].values
        Z_sub = StandardScaler().fit_transform(DomainTransformV2(cols_keep).fit_transform(X_sub))
        n_comp = min(3, len(cols_keep))
        pca_sub = PCA(n_components=n_comp, random_state=42)
        E_sub = pca_sub.fit_transform(Z_sub)
        pve = float(np.sum(pca_sub.explained_variance_ratio_) * 100.0)

        lbl_sub = KMeans(n_clusters=4, n_init=50, random_state=42).fit_predict(E_sub)
        lbl_aligned = alinhar_rotulos_hungarian(lbl_ref, lbl_sub, k=4)
        ari_vs_ref = float(adjusted_rand_score(lbl_ref, lbl_sub))
        n_trocados = int(np.sum(lbl_aligned != lbl_ref))

        sil = float(silhouette_score(E_sub, lbl_sub))
        b_mean, b_std = bootstrap_ari_espaco(X_sub, cols_keep, n_pcs=n_comp, n_boot=100, seed=42)

        # Top loading de PC1 no cenário
        top_idx = int(np.argmax(np.abs(pca_sub.components_[0])))
        top_load_str = f"{cols_keep[top_idx]} ({pca_sub.components_[0, top_idx]:+.3f})"

        stress_rows.append(
            {
                "cenario": nome,
                "vars_removidas": "; ".join(removidas) if removidas else "Nenhuma",
                "n_vars_restantes": len(cols_keep),
                "n_pcs": n_comp,
                "pve_pct": round(pve, 2),
                "silhueta_k4": round(sil, 4),
                "bootstrap_ari_mean": round(b_mean, 4),
                "bootstrap_ari_std": round(b_std, 4),
                "ari_vs_completo": round(ari_vs_ref, 4),
                "ativos_trocados_n": n_trocados,
                "top_loading_pc1": top_load_str,
            }
        )

        if removidas:
            diff_mask = lbl_aligned != lbl_ref
            for idx in np.where(diff_mask)[0]:
                migrated_rows.append(
                    {
                        "cenario": nome,
                        "id_ativo": int(df.iloc[idx]["id_ativo"]),
                        "ppp": df.iloc[idx]["ppp"],
                        "Parceria": df.iloc[idx]["Parceria"],
                        "cluster_completo": int(lbl_ref[idx]),
                        "cluster_cenario_alinhado": int(lbl_aligned[idx]),
                    }
                )

    df_stress = pd.DataFrame(stress_rows)
    df_stress.to_csv(os.path.join(TAB_DIR, "stress_remocao_top_variaveis.csv"), index=False)
    pd.DataFrame(migrated_rows).to_csv(os.path.join(TAB_DIR, "ativos_migrados_por_cenario_pca.csv"), index=False)

    # V4.2 — Horn Parallel Analysis + 2 vs 3 vs 4 vs 7D vs Whitened
    horn_mean, horn_p95 = horn_parallel_analysis(len(df), len(FEATURE_COLS_FINAL), n_sim=1000, seed=42)

    dim_configs = [
        ("PCA_2PCs", 2, False),
        ("PCA_3PCs_Baseline", 3, False),
        ("PCA_4PCs", 4, False),
        ("PCA_3PCs_Whitened", 3, True),
        ("Direto_7D_Sem_PCA", None, False),
    ]
    dim_rows = []
    for nome, n_pcs, whiten in dim_configs:
        if n_pcs is not None:
            pca_d = PCA(n_components=n_pcs, whiten=whiten, random_state=42)
            E_d = pca_d.fit_transform(Z_full)
            pve_d = float(np.sum(pca_d.explained_variance_ratio_) * 100.0)
        else:
            E_d = Z_full
            pve_d = 100.0

        lbl_d = KMeans(n_clusters=4, n_init=50, random_state=42).fit_predict(E_d)
        lbl_al = alinhar_rotulos_hungarian(lbl_ref, lbl_d, k=4)
        sil_d = float(silhouette_score(E_d, lbl_d))
        db_d = float(davies_bouldin_score(E_d, lbl_d))
        ch_d = float(calinski_harabasz_score(E_d, lbl_d))
        b_m, b_s = bootstrap_ari_espaco(X_full, FEATURE_COLS_FINAL, n_pcs=n_pcs, whiten=whiten, n_boot=100, seed=42)
        ari_ref = float(adjusted_rand_score(lbl_ref, lbl_d))
        trocados = int(np.sum(lbl_al != lbl_ref))
        cv, p_mod = cramers_v(lbl_d, df["ppp_modali"].fillna("NA").values)

        dim_rows.append(
            {
                "espaco": nome,
                "pve_pct": round(pve_d, 2),
                "silhueta_k4": round(sil_d, 4),
                "davies_bouldin_k4": round(db_d, 4),
                "calinski_harabasz_k4": round(ch_d, 2),
                "bootstrap_ari_mean": round(b_m, 4),
                "bootstrap_ari_std": round(b_s, 4),
                "ari_vs_3pcs": round(ari_ref, 4),
                "ativos_trocados_vs_3pcs": trocados,
                "cramers_v_modali": round(cv, 4),
                "p_valor_modali": round(p_mod, 4),
            }
        )

    # Adiciona tabela de Horn ao mesmo CSV (com coluna tipo_registro) ou salva colunas claras
    df_dim = pd.DataFrame(dim_rows)
    df_horn = pd.DataFrame(
        {
            "pc_idx": [f"PC{i+1}" for i in range(len(FEATURE_COLS_FINAL))],
            "autovalor_real": np.round(eig_real, 4),
            "horn_media_sim": np.round(horn_mean, 4),
            "horn_p95_sim": np.round(horn_p95, 4),
            "reter_p95": eig_real > horn_p95,
            "reter_media": eig_real > horn_mean,
            "pve_individual_pct": np.round(pca_full.explained_variance_ratio_ * 100.0, 2),
            "pve_acumulada_pct": np.round(np.cumsum(pca_full.explained_variance_ratio_) * 100.0, 2),
        }
    )
    # Concatena em comparativo_dimensoes_pca_e_horn.csv com seções claras
    df_dim_out = df_dim.copy()
    df_dim_out.insert(0, "bloco", "COMPARATIVO_DIMENSOES")
    df_horn_out = df_horn.copy()
    df_horn_out.insert(0, "bloco", "HORN_PARALLEL_ANALYSIS")
    pd.concat([df_dim_out, df_horn_out], ignore_index=True).to_csv(
        os.path.join(TAB_DIR, "comparativo_dimensoes_pca_e_horn.csv"), index=False
    )

    # Figura 1: Horn Parallel Analysis + Degradação ARI
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    pcs = np.arange(1, len(FEATURE_COLS_FINAL) + 1)
    ax1.plot(pcs, eig_real, marker="o", linewidth=2, color="#1f77b4", label="Autovalor Real (PCA)")
    ax1.plot(pcs, horn_p95, marker="s", linestyle="--", color="#d62728", label="Ruído Horn P95 (1.000 sim.)")
    ax1.plot(pcs, horn_mean, linestyle=":", color="#ff7f0e", label="Ruído Horn Média")
    ax1.axhline(1.0, color="gray", linestyle="-.", alpha=0.6, label="Critério Kaiser (λ = 1.0)")
    ax1.set_xticks(pcs)
    ax1.set_xlabel("Componente Principal")
    ax1.set_ylabel("Autovalor (λ)")
    ax1.set_title("Análise Paralela de Horn (1.000 Simulações)", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3, linestyle="--")

    sub_s = df_stress[df_stress["cenario"] != "Baseline_Completo_7vars"]
    colors = ["#4C78A8" if "Top" in c else "#E45756" for c in sub_s["cenario"]]
    bars = ax2.barh(sub_s["cenario"], sub_s["ari_vs_completo"], color=colors, edgecolor="#333333")
    ax2.set_xlim(0, 1.08)
    ax2.axvline(0.80, color="green", linestyle="--", alpha=0.6, label="Limiar Alta Concordância (0.80)")
    for bar, val, n_tr in zip(bars, sub_s["ari_vs_completo"], sub_s["ativos_trocados_n"]):
        ax2.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f} ({n_tr} troc.)", va="center", fontsize=8)
    ax2.set_xlabel("ARI vs. Modelo Completo (7 variáveis)")
    ax2.set_title("Degradação do Clustering sob Remoção em Bloco", fontsize=11, fontweight="bold")
    ax2.invert_yaxis()
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(axis="x", alpha=0.3, linestyle="--")

    plt.suptitle("Fase V4 — Dimensão Ótima do PCA e Estresse Estrutural", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(FIG_DIR, "horn_e_degradacao_ari.png"), dpi=160)
    plt.close(fig)

    # V4.3 — t-SNE Diagnóstico (perplexities 10, 20, 30)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for ax, perp in zip(axes, [10, 20, 30]):
        emb = TSNE(n_components=2, perplexity=perp, random_state=42, init="pca", learning_rate="auto").fit_transform(Z_full)
        for cl in range(4):
            m = lbl_ref == cl
            ax.scatter(emb[m, 0], emb[m, 1], c=palette[cl], label=f"Cluster {cl} (n={m.sum()})", alpha=0.82, s=36, edgecolors="white", linewidth=0.4)
        ax.set_title(f"t-SNE (perplexity = {perp})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=8)

    plt.suptitle("Diagnóstico Não-Linear (t-SNE sobre Espaço 7D Padronizado) colorido por K-Means (K=4)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(FIG_DIR, "tsne_diagnostico_nao_linear.png"), dpi=160)
    plt.close(fig)

    n_horn_p95 = int(df_horn["reter_p95"].sum())
    n_horn_mean = int(df_horn["reter_media"].sum())
    print("=== FASE V4 CONCLUIDA ===")
    print(f"Top-3 PC1: {order_pc1[:3]}")
    print(f"Horn Parallel Analysis: reter {n_horn_p95} PCs (P95) | {n_horn_mean} PCs (Media) | Autovalores: {np.round(eig_real[:4], 3)}")
    print("Stress ARI vs Completo:", dict(zip(df_stress["cenario"], df_stress["ari_vs_completo"])))
    print("Dimensoes Silhueta:", dict(zip(df_dim["espaco"], df_dim["silhueta_k4"])))


if __name__ == "__main__":
    main()
