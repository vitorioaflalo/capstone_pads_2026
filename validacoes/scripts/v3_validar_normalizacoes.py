# -*- coding: utf-8 -*-
"""
Fase V3 — Validação Sistemática de Normalizações e Teste do DomainTransform v2.

Gera os outputs em `validacoes/v3_normalizacao/`:
- tabelas/benchmark_normalizacoes.csv
- tabelas/matriz_ari_normalizacoes.csv
- tabelas/curvas_extrapolacao_normalizacoes.csv
- figuras/heatmap_ari_e_extrapolacao.png
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import skew
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler,
    MinMaxScaler,
    PowerTransformer,
    QuantileTransformer,
)
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.models.transformers import DomainTransform, OutOfDistributionDetector

OUT_DIR = "validacoes/v3_normalizacao"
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


class DomainTransformV2(BaseEstimator, TransformerMixin):
    """DomainTransform v2: remove `densidade_pontos_onibus_km2` de LOG1P_COLS."""

    LOG1P_COLS = frozenset(
        {
            "renda_media_15min",
            "densidade_equip_cultura_km2",
            "valor_m2_terreno_iptu_15min",
        }
    )
    SQRT_COLS = frozenset(
        {
            "dist_estacao_alta_cap_m",
            "prop_quadras_comerciais_15min",
            "prop_area_con_comercial_iptu_15min",
            "prop_pop_alta_vulnerabilidade_15min",
            "prop_pop_vuln_media_alta_15min",
        }
    )

    def __init__(self, feature_names):
        self.feature_names = list(feature_names)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float).copy()
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        for j, col in enumerate(self.feature_names):
            if col in self.LOG1P_COLS:
                X_arr[:, j] = np.log1p(np.clip(X_arr[:, j], 0.0, None))
            elif col in self.SQRT_COLS:
                X_arr[:, j] = np.sqrt(np.clip(X_arr[:, j], 0.0, None))
        return X_arr


class Winsorizer(BaseEstimator, TransformerMixin):
    """Winsorização por quantis ajustados no treino."""

    def __init__(self, lower_q: float = 0.02, upper_q: float = 0.98):
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.lows_ = None
        self.highs_ = None

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        self.lows_ = np.quantile(X_arr, self.lower_q, axis=0)
        self.highs_ = np.quantile(X_arr, self.upper_q, axis=0)
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float).copy()
        return np.clip(X_arr, self.lows_, self.highs_)


def build_pipelines():
    return {
        "DomainTransform_v1_Standard": Pipeline([("dt", DomainTransform(FEATURE_COLS_FINAL)), ("sc", StandardScaler())]),
        "DomainTransform_v2_Standard": Pipeline([("dt", DomainTransformV2(FEATURE_COLS_FINAL)), ("sc", StandardScaler())]),
        "DomainTransform_v2_Robust": Pipeline([("dt", DomainTransformV2(FEATURE_COLS_FINAL)), ("sc", RobustScaler())]),
        "StandardScaler_Puro": Pipeline([("sc", StandardScaler())]),
        "RobustScaler_Puro": Pipeline([("sc", RobustScaler())]),
        "MinMaxScaler": Pipeline([("sc", MinMaxScaler())]),
        "Winsor_p2_p98_Standard": Pipeline([("win", Winsorizer(0.02, 0.98)), ("sc", StandardScaler())]),
        "Winsor_p5_p95_Standard": Pipeline([("win", Winsorizer(0.05, 0.95)), ("sc", StandardScaler())]),
        "PowerTransformer_YJ": Pipeline([("pt", PowerTransformer(method="yeo-johnson"))]),
        "QuantileTransformer_Normal": Pipeline([("qt", QuantileTransformer(n_quantiles=106, output_distribution="normal", random_state=42))]),
    }


def bootstrap_ari(X_raw: np.ndarray, pipe_builder, n_boot: int = 100, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(X_raw)
    pipe_ref = pipe_builder()
    Z_ref = pipe_ref.fit_transform(X_raw)
    pca_ref = PCA(n_components=3, random_state=42).fit_transform(Z_ref)
    km_ref = KMeans(n_clusters=4, n_init=50, random_state=42).fit_predict(pca_ref)

    aris = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        unique_idx = np.unique(idx)
        pipe_b = pipe_builder()
        Z_b = pipe_b.fit_transform(X_raw[idx])
        pca_b = PCA(n_components=3, random_state=42).fit(Z_b)
        km_b = KMeans(n_clusters=4, n_init=20, random_state=42).fit(pca_b.transform(Z_b))
        # Predição nos pontos únicos presentes na amostra
        Z_u = pipe_b.transform(X_raw[unique_idx])
        lbl_u = km_b.predict(pca_b.transform(Z_u))
        aris.append(adjusted_rand_score(km_ref[unique_idx], lbl_u))
    return float(np.mean(aris)), float(np.std(aris))


def main():
    os.makedirs(TAB_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    df = pd.read_parquet("artifacts/spatial/features_carteira_spp.parquet")
    X_raw = df[FEATURE_COLS_FINAL].values
    bus_idx = FEATURE_COLS_FINAL.index("densidade_pontos_onibus_km2")
    com_idx = FEATURE_COLS_FINAL.index("prop_area_con_comercial_iptu_15min")
    cul_idx = FEATURE_COLS_FINAL.index("densidade_equip_cultura_km2")

    pipelines = build_pipelines()
    names = list(pipelines.keys())

    bench_rows = []
    labels_dict = {}
    fitted_pipes = {}

    for name in names:
        pipe = pipelines[name]
        Z = pipe.fit_transform(X_raw)
        fitted_pipes[name] = pipe

        skews = skew(Z, axis=0, bias=False)
        max_abs_skew = float(np.max(np.abs(skews)))
        mean_abs_skew = float(np.mean(np.abs(skews)))
        skew_bus = float(skews[bus_idx])

        ood = OutOfDistributionDetector(alpha_warn=0.01, alpha_alert=0.001).fit(Z)
        d2, _, statuses = ood.predict_status(Z)
        n_ood_alert = int(sum(s == "FORA_DO_DOMINIO" for s in statuses))
        n_ood_warn = int(sum(s == "LIMITE_ESTATISTICO" for s in statuses))
        ood_names = "; ".join(df.loc[np.array(statuses) == "FORA_DO_DOMINIO", "ppp"].tolist())

        pca = PCA(n_components=3, random_state=42)
        X_pca = pca.fit_transform(Z)
        pve_3 = float(np.sum(pca.explained_variance_ratio_) * 100.0)

        lbl = KMeans(n_clusters=4, n_init=50, random_state=42).fit_predict(X_pca)
        labels_dict[name] = lbl

        sil = float(silhouette_score(X_pca, lbl))
        db = float(davies_bouldin_score(X_pca, lbl))
        ch = float(calinski_harabasz_score(X_pca, lbl))

        b_mean, b_std = bootstrap_ari(X_raw, lambda n=name: build_pipelines()[n], n_boot=100, seed=42)

        # Extrapolação máxima: comércio=0.95 e cultura=20.0 (partindo da mediana)
        med = np.median(X_raw, axis=0)
        x_ext_com = med.copy()
        x_ext_com[com_idx] = 0.95
        z_ext_com = float(pipe.transform(x_ext_com.reshape(1, -1))[0, com_idx])

        x_ext_cul = med.copy()
        x_ext_cul[cul_idx] = 20.0
        z_ext_cul = float(pipe.transform(x_ext_cul.reshape(1, -1))[0, cul_idx])

        bench_rows.append(
            {
                "estrategia": name,
                "max_abs_skew": round(max_abs_skew, 4),
                "mean_abs_skew": round(mean_abs_skew, 4),
                "skew_onibus": round(skew_bus, 4),
                "ood_alert_p001": n_ood_alert,
                "ood_warn_p01": n_ood_warn,
                "ativos_ood_p001": ood_names if ood_names else "Nenhum",
                "pve_3pcs_pct": round(pve_3, 2),
                "silhueta_k4": round(sil, 4),
                "davies_bouldin_k4": round(db, 4),
                "calinski_harabasz_k4": round(ch, 2),
                "bootstrap_ari_mean": round(b_mean, 4),
                "bootstrap_ari_std": round(b_std, 4),
                "z_extrap_comercio_95pct": round(z_ext_com, 3),
                "z_extrap_cultura_20km2": round(z_ext_cul, 3),
            }
        )

    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(os.path.join(TAB_DIR, "benchmark_normalizacoes.csv"), index=False)

    # Matriz ARI
    ari_mat = pd.DataFrame(index=names, columns=names, dtype=float)
    for n1 in names:
        for n2 in names:
            ari_mat.loc[n1, n2] = round(float(adjusted_rand_score(labels_dict[n1], labels_dict[n2])), 4)
    ari_mat.to_csv(os.path.join(TAB_DIR, "matriz_ari_normalizacoes.csv"))

    # Curvas de extrapolação
    med = np.median(X_raw, axis=0)
    com_grid = np.linspace(0.05, 0.95, 19)
    cul_grid = np.linspace(0.0, 20.0, 21)
    ext_rows = []
    for name, pipe in fitted_pipes.items():
        for val in com_grid:
            x = med.copy()
            x[com_idx] = val
            z_val = float(pipe.transform(x.reshape(1, -1))[0, com_idx])
            ext_rows.append({"estrategia": name, "variavel": "prop_area_con_comercial_iptu_15min", "valor_bruto": round(float(val), 4), "valor_transformado": round(z_val, 4)})
        for val in cul_grid:
            x = med.copy()
            x[cul_idx] = val
            z_val = float(pipe.transform(x.reshape(1, -1))[0, cul_idx])
            ext_rows.append({"estrategia": name, "variavel": "densidade_equip_cultura_km2", "valor_bruto": round(float(val), 4), "valor_transformado": round(z_val, 4)})
    df_ext = pd.DataFrame(ext_rows)
    df_ext.to_csv(os.path.join(TAB_DIR, "curvas_extrapolacao_normalizacoes.csv"), index=False)

    # Figura combinada: Heatmap ARI + Curvas de Extrapolação
    fig = plt.figure(figsize=(18, 7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0])

    ax0 = fig.add_subplot(gs[0])
    im = ax0.imshow(ari_mat.values, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax0.set_xticks(range(len(names)))
    ax0.set_yticks(range(len(names)))
    short_names = [n.replace("DomainTransform_", "DT_").replace("Transformer", "").replace("_Standard", "_Std").replace("_Puro", "") for n in names]
    ax0.set_xticklabels(short_names, rotation=40, ha="right", fontsize=8)
    ax0.set_yticklabels(short_names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            v = ari_mat.values[i, j]
            ax0.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.65 else "black")
    ax0.set_title("Matriz de Concordância ARI (K=4)", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

    plot_strats = [
        "DomainTransform_v2_Standard",
        "StandardScaler_Puro",
        "Winsor_p2_p98_Standard",
        "PowerTransformer_YJ",
        "QuantileTransformer_Normal",
    ]

    ax1 = fig.add_subplot(gs[1])
    for s in plot_strats:
        sub = df_ext[(df_ext["estrategia"] == s) & (df_ext["variavel"] == "prop_area_con_comercial_iptu_15min")]
        ax1.plot(sub["valor_bruto"] * 100, sub["valor_transformado"], marker="o", markersize=3, label=s)
    ax1.set_title("Extrapolação: Comércio (10% -> 95%)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Prop. Área Constr. Comercial (%)")
    ax1.set_ylabel("Score Transformado")
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.legend(fontsize=7)

    ax2 = fig.add_subplot(gs[2])
    for s in plot_strats:
        sub = df_ext[(df_ext["estrategia"] == s) & (df_ext["variavel"] == "densidade_equip_cultura_km2")]
        ax2.plot(sub["valor_bruto"], sub["valor_transformado"], marker="o", markersize=3, label=s)
    ax2.set_title("Extrapolação: Cultura (0 -> 20 /km²)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Densidade Equip. Cultura (/km²)")
    ax2.set_ylabel("Score Transformado")
    ax2.grid(alpha=0.3, linestyle="--")
    ax2.legend(fontsize=7)

    plt.suptitle("Benchmark de Normalizações: Concordância de Clusters (ARI) e Saturação Fora da Amostra", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(FIG_DIR, "heatmap_ari_e_extrapolacao.png"), dpi=160)
    plt.close(fig)

    v1 = df_bench[df_bench["estrategia"] == "DomainTransform_v1_Standard"].iloc[0]
    v2 = df_bench[df_bench["estrategia"] == "DomainTransform_v2_Standard"].iloc[0]
    print("=== FASE V3 CONCLUIDA ===")
    print(f"DT_v1: skew_onibus={v1['skew_onibus']}, max_abs_skew={v1['max_abs_skew']}, OOD(p<0.001)={v1['ood_alert_p001']} [{v1['ativos_ood_p001']}], Sil={v1['silhueta_k4']}, BootARI={v1['bootstrap_ari_mean']}")
    print(f"DT_v2: skew_onibus={v2['skew_onibus']}, max_abs_skew={v2['max_abs_skew']}, OOD(p<0.001)={v2['ood_alert_p001']} [{v2['ativos_ood_p001']}], Sil={v2['silhueta_k4']}, BootARI={v2['bootstrap_ari_mean']}")
    print(f"ARI(DT_v1, DT_v2) = {ari_mat.loc['DomainTransform_v1_Standard', 'DomainTransform_v2_Standard']:.4f}")
    print("Top Silhueta:", df_bench.sort_values("silhueta_k4", ascending=False)[["estrategia", "silhueta_k4", "bootstrap_ari_mean", "max_abs_skew"]].head(3).to_string(index=False))


if __name__ == "__main__":
    main()
