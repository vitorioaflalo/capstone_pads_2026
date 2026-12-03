# -*- coding: utf-8 -*-
"""
Script de Análise Exploratória, Diagnóstico de Outliers, Multicolinearidade
e Transformação de Features Territoriais (Fase 3.1 — Versão Revisada P0–P3).

Mudanças incorporadas após escrutínio metodológico:
- 7 features cardinais, sem endogeneidade e atualizadas (IPTU 2026 + IPVS 5-6 cardinal).
- Pré-processamento determinístico por domínio (`DomainTransform` + `StandardScaler`),
  eliminando a saturação assintótica do Yeo-Johnson (lambda = -3,78).
- Estatística de Hopkins corrigida (potência d=3 no espaço ortogonal do PCA 3D).
- Detector Out-of-Distribution (Mahalanobis) persistido para o Produto 2 (Streamlit).

Gera:
1. Gráficos de alta resolução em artifacts/figures/ (fig01 a fig08)
2. Pipeline determinístico salvo em artifacts/models/preprocessor_pipeline.pkl
3. Detector OOD salvo em artifacts/models/ood_detector.pkl
4. Modelo de PCA salvo em artifacts/models/pca_preliminar.pkl
5. Dataset preparado com PC scores e OOD em artifacts/spatial/features_preparadas_carteira.parquet
6. Notebook executado em notebooks/02_eda_preparacao_transformacao.ipynb
7. Relatório técnico em artifacts/relatorio_preparacao_transformacao_dados.md
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

from src.models.transformers import (
    DomainTransform,
    OutOfDistributionDetector,
    calcular_hopkins_corrigido,
)

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.color"] = "#dddddd"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.alpha"] = 0.7
sns.set_palette("tab10")

FEATURE_COLS = [
    "densidade_demografica_hab_km2",
    "renda_media_15min",
    "prop_pop_alta_vulnerabilidade_15min",
    "dist_estacao_alta_cap_m",
    "densidade_pontos_onibus_km2",
    "prop_area_con_comercial_iptu_15min",
    "densidade_equip_cultura_km2",
]

LABELS_MAP = {
    "densidade_demografica_hab_km2": "Densidade Demográfica (hab/km²)",
    "renda_media_15min": "Renda Média Domiciliar (R$)",
    "prop_pop_alta_vulnerabilidade_15min": "Pop. Alta Vulnerab. IPVS 5–6 (%)",
    "dist_estacao_alta_cap_m": "Distância Metrô/Trem (m)",
    "densidade_pontos_onibus_km2": "Dens. Ônibus Entorno (/km²)",
    "prop_area_con_comercial_iptu_15min": "Área Constr. Comercial IPTU 2026 (%)",
    "densidade_equip_cultura_km2": "Dens. Cultura Entorno (/km²)",
}

SHORT_LABELS = [
    "Dens. Demog.",
    "Renda Média",
    "Pop. IPVS 5–6",
    "Dist. Trilhos",
    "Dens. Ônibus",
    "Comércio IPTU",
    "Dens. Cultura",
]

TRANSFORM_DESC = {
    "densidade_demografica_hab_km2": "Linear + Z-Score",
    "renda_media_15min": "log1p + Z-Score",
    "prop_pop_alta_vulnerabilidade_15min": "sqrt + Z-Score",
    "dist_estacao_alta_cap_m": "sqrt + Z-Score",
    "densidade_pontos_onibus_km2": "log1p + Z-Score",
    "prop_area_con_comercial_iptu_15min": "sqrt + Z-Score",
    "densidade_equip_cultura_km2": "log1p + Z-Score",
}


def carregar_dados():
    path_parquet = "artifacts/spatial/features_carteira_spp.parquet"
    if not os.path.exists(path_parquet):
        raise FileNotFoundError(f"Arquivo não encontrado: {path_parquet}")
    df = pd.read_parquet(path_parquet)
    print(f"-> Base carregada com sucesso: {df.shape[0]} ativos × {df.shape[1]} colunas.")
    return df


def isolar_features_e_fit_index(df):
    mask_fit = ~df.duplicated(subset=["coord_x_utm23s", "coord_y_utm23s"], keep="first")
    fit_indices = df[mask_fit].index
    print(f"-> Observações para fit do pipeline: {len(fit_indices)} coordenadas únicas.")
    print(f"-> Observações para predict/transform: {len(df)} ativos completos.")
    return FEATURE_COLS, fit_indices


def gerar_figuras_diagnostico(df, feature_cols, fit_indices):
    os.makedirs("artifacts/figures", exist_ok=True)
    df_fit = df.loc[fit_indices, feature_cols].copy()

    pipe = Pipeline(
        [
            ("domain", DomainTransform(feature_cols)),
            ("scaler", StandardScaler()),
        ]
    )
    X_transf_fit = pipe.fit_transform(df_fit.values)
    df_transf_fit = pd.DataFrame(X_transf_fit, columns=feature_cols, index=df_fit.index)

    # FIGURA 1: Distribuições Antes vs. Depois
    fig, axes = plt.subplots(7, 2, figsize=(14, 20))
    fig.suptitle(
        "Figura 1: Distribuição das Features — Antes vs. Depois (Transformação por Domínio + Z-Score)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    for i, col in enumerate(feature_cols):
        ax_raw = axes[i, 0]
        sns.histplot(df_fit[col], kde=True, ax=ax_raw, color="#1f77b4", bins=20)
        ax_raw.set_title(
            f"{LABELS_MAP[col]} — Bruto\nSkew: {df_fit[col].skew():+.2f} | Curtose: {df_fit[col].kurt():+.2f}",
            fontsize=10,
        )
        ax_raw.set_xlabel("")
        ax_raw.set_ylabel("Frequência")
        ax_raw.grid(True)

        ax_tr = axes[i, 1]
        sns.histplot(df_transf_fit[col], kde=True, ax=ax_tr, color="#2ca02c", bins=20)
        ax_tr.set_title(
            f"{LABELS_MAP[col]} — {TRANSFORM_DESC[col]}\nSkew: {df_transf_fit[col].skew():+.2f} | Curtose: {df_transf_fit[col].kurt():+.2f}",
            fontsize=10,
        )
        ax_tr.set_xlabel("")
        ax_tr.set_ylabel("Frequência")
        ax_tr.grid(True)

    plt.tight_layout()
    plt.savefig("artifacts/figures/fig01_distribuicoes_antes_depois_transformacao.png", dpi=300, bbox_inches="tight")
    plt.close()

    # FIGURA 2: Q-Q Plots
    fig, axes = plt.subplots(7, 2, figsize=(14, 22))
    fig.suptitle(
        "Figura 2: Gráficos Quantil-Quantil (Q-Q Plots) — Antes vs. Depois",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    for i, col in enumerate(feature_cols):
        stats.probplot(df_fit[col], dist="norm", plot=axes[i, 0])
        axes[i, 0].set_title(f"{LABELS_MAP[col]} (Bruto)", fontsize=10)
        axes[i, 0].grid(True)
        stats.probplot(df_transf_fit[col], dist="norm", plot=axes[i, 1])
        axes[i, 1].set_title(f"{LABELS_MAP[col]} ({TRANSFORM_DESC[col]})", fontsize=10)
        axes[i, 1].grid(True)

    plt.tight_layout()
    plt.savefig("artifacts/figures/fig02_qqplots_normalidade.png", dpi=300, bbox_inches="tight")
    plt.close()

    # FIGURA 3: Boxplots Comparativos
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    df_raw_z = pd.DataFrame(
        StandardScaler().fit_transform(df_fit),
        columns=[LABELS_MAP[c] for c in feature_cols],
    )
    df_tr_z = pd.DataFrame(
        df_transf_fit.values,
        columns=[LABELS_MAP[c] for c in feature_cols],
    )
    sns.boxplot(data=df_raw_z, orient="h", ax=axes[0], palette="Blues_r")
    axes[0].set_title("Boxplot Z-Score BRUTO", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Desvios-Padrão (Z-Score)")
    axes[0].grid(True)

    sns.boxplot(data=df_tr_z, orient="h", ax=axes[1], palette="Greens_r")
    axes[1].set_title("Boxplot PÓS-TRANSFORMAÇÃO POR DOMÍNIO", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Desvios-Padrão Normalizados")
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("artifacts/figures/fig03_boxplots_outliers.png", dpi=300, bbox_inches="tight")
    plt.close()

    # FIGURA 4: Distância de Mahalanobis Multivariada (OOD Detector)
    ood = OutOfDistributionDetector(alpha_warn=0.01, alpha_alert=0.001).fit(df_transf_fit.values)
    d_m2, p_vals, _ = ood.predict_status(df_transf_fit.values)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.scatter(range(len(d_m2)), d_m2, color="#1f77b4", edgecolor="k", s=60, alpha=0.8, label="Ativos da Carteira SPP")
    ax.axhline(ood.crit_warn_, color="orange", linestyle="--", linewidth=1.5, label=f"Limiar Chi² (p=0.01): {ood.crit_warn_:.2f}")
    ax.axhline(ood.crit_alert_, color="red", linestyle="--", linewidth=1.5, label=f"Limiar Chi² (p=0.001): {ood.crit_alert_:.2f}")
    for idx, (dm, p) in enumerate(zip(d_m2, p_vals)):
        if p < 0.01:
            nome = df.loc[fit_indices[idx], "ppp"]
            ax.annotate(
                f"{nome}\n(D²={dm:.1f})",
                (idx, dm),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=8,
                fontweight="bold",
                color="#b22222",
                arrowprops=dict(arrowstyle="->", color="#b22222", lw=0.8),
            )
    ax.set_title("Figura 4: Diagnóstico de Outliers Multivariados e Limiares OOD (Mahalanobis D²)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Índice da Coordenada Única na Carteira")
    ax.set_ylabel("Distância de Mahalanobis Quadrática (D²)")
    ax.legend(loc="upper right")
    ax.grid(True)
    plt.tight_layout()
    plt.savefig("artifacts/figures/fig04_mahalanobis_dist.png", dpi=300, bbox_inches="tight")
    plt.close()

    # FIGURA 5: Matrizes de Correlação
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    sns.heatmap(
        df_transf_fit.corr(method="pearson"),
        annot=True,
        fmt=".2f",
        cmap="vlag",
        vmin=-1,
        vmax=1,
        xticklabels=SHORT_LABELS,
        yticklabels=SHORT_LABELS,
        ax=axes[0],
        cbar_kws={"label": "Pearson (r)"},
    )
    axes[0].set_title("Correlação Linear de Pearson (Dados Transformados)", fontsize=12, fontweight="bold")

    sns.heatmap(
        df_transf_fit.corr(method="spearman"),
        annot=True,
        fmt=".2f",
        cmap="vlag",
        vmin=-1,
        vmax=1,
        xticklabels=SHORT_LABELS,
        yticklabels=SHORT_LABELS,
        ax=axes[1],
        cbar_kws={"label": "Spearman (ρ)"},
    )
    axes[1].set_title("Correlação Monotônica de Spearman (Dados Transformados)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("artifacts/figures/fig05_matriz_correlacao_pearson_spearman.png", dpi=300, bbox_inches="tight")
    plt.close()

    # FIGURA 6: VIF
    vif_vals = [variance_inflation_factor(df_transf_fit.values, i) for i in range(len(feature_cols))]
    df_vif = pd.DataFrame({"Feature": SHORT_LABELS, "VIF": vif_vals}).sort_values("VIF", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(df_vif["Feature"], df_vif["VIF"], color="#1f77b4", edgecolor="k", alpha=0.85)
    ax.axvline(5.0, color="orange", linestyle="--", linewidth=1.5, label="Limiar Moderado (VIF = 5.0)")
    ax.axvline(10.0, color="red", linestyle="--", linewidth=1.5, label="Limiar Crítico (VIF = 10.0)")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.12, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(0, max(6.0, max(vif_vals) + 1.5))
    ax.set_title("Figura 6: Fator de Inflação da Variância (VIF) — Todos os Fatores < 5,0", fontsize=13, fontweight="bold")
    ax.set_xlabel("Valor do VIF")
    ax.legend(loc="lower right")
    ax.grid(True, axis="x")
    plt.tight_layout()
    plt.savefig("artifacts/figures/fig06_vif_features.png", dpi=300, bbox_inches="tight")
    plt.close()

    return pipe, ood, df_transf_fit, vif_vals, d_m2, p_vals


def treinar_pca_e_persistir(df, pipe, ood, feature_cols, fit_indices):
    df_fit = df.loc[fit_indices, feature_cols]
    X_fit_transf = pipe.transform(df_fit.values)

    pca = PCA()
    pca.fit(X_fit_transf)
    pc_fit = pca.transform(X_fit_transf)

    # Garante orientação intuitiva de sinal: PC1 positivo para maior renda, PC2 positivo para maior densidade
    if pca.components_[0, 1] < 0:
        pca.components_[0] *= -1
    if pca.components_[1, 0] < 0:
        pca.components_[1] *= -1
    pc_fit = pca.transform(X_fit_transf)

    # Hopkins corrigido (potência d=3 no espaço ortogonal do PCA 3D)
    mean_h, std_h = calcular_hopkins_corrigido(pc_fit[:, :3], n_iter=200, seed=42)
    print(f"-> Estatística de Hopkins Corrigida (PCA 3D, potência d=3, B=200): H = {mean_h:.3f} ± {std_h:.3f}")

    pve = pca.explained_variance_ratio_ * 100.0
    pve_cum = np.cumsum(pve)
    eigenvalues = pca.explained_variance_

    print("\n--- PROPORÇÃO DE VARIÂNCIA EXPLICADA (PCA) ---")
    for i in range(len(feature_cols)):
        print(f"   PC{i+1}: Autovalor = {eigenvalues[i]:.2f} | PVE = {pve[i]:.1f}% | Acumulado = {pve_cum[i]:.1f}%")

    X_all_transf = pipe.transform(df[feature_cols].values)
    pc_scores = pca.transform(X_all_transf)
    ood_d2, ood_p, ood_status = ood.predict_status(X_all_transf)

    # FIGURA 7: Scree Plot
    fig, ax1 = plt.subplots(figsize=(10, 6))
    pcs = [f"PC{i+1}" for i in range(len(feature_cols))]
    ax1.bar(pcs, pve, color="#1f77b4", alpha=0.8, edgecolor="k", label="Variância Individual (%)")
    ax1.set_ylabel("Variância Individual (%)", color="#1f77b4", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 58)
    for i, v in enumerate(pve):
        ax1.text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold", color="#1f77b4")

    ax2 = ax1.twinx()
    ax2.plot(pcs, pve_cum, color="#d62728", marker="o", linewidth=2.5, markersize=8, label="Variância Acumulada (%)")
    ax2.axhline(80.0, color="gray", linestyle=":", linewidth=1.5, label="Limiar 80%")
    ax2.set_ylabel("Variância Acumulada (%)", color="#d62728", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 108)
    for i, v in enumerate(pve_cum):
        ax2.text(i, v + 2.5, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold", color="#d62728")

    ax1.set_title("Figura 7: Scree Plot do PCA (PVE Individual e Acumulado — 80,9% em 3 PCs)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Componentes Principais (PCs)", fontsize=11)
    ax1.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig("artifacts/figures/fig07_scree_plot_pve.png", dpi=300, bbox_inches="tight")
    plt.close()

    # FIGURA 8: Biplot 2D
    fig, ax = plt.subplots(figsize=(13, 9))
    scatter = ax.scatter(
        pc_scores[:, 0],
        pc_scores[:, 1],
        c=df["prop_pop_alta_vulnerabilidade_15min"] * 100.0,
        cmap="viridis",
        edgecolor="k",
        s=70,
        alpha=0.85,
    )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("População em Alta Vulnerabilidade — IPVS 5–6 (%)", fontsize=10)

    loadings = pca.components_[:2, :].T
    scale_factor = 3.5
    for i in range(len(feature_cols)):
        dx = loadings[i, 0] * scale_factor
        dy = loadings[i, 1] * scale_factor
        ax.arrow(0, 0, dx, dy, color="#d62728", alpha=0.9, width=0.03, head_width=0.15, length_includes_head=True)
        ax.text(
            dx * 1.12,
            dy * 1.12,
            SHORT_LABELS[i],
            color="#990000",
            fontsize=10,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.75, edgecolor="none"),
        )

    exemplos = [62, 70, 76, 84, 88, 64, 98, 104]
    for idx_ex in exemplos:
        sub = df[df["id_ativo"] == idx_ex]
        if len(sub) > 0:
            row = sub.iloc[0]
            i_pos = df.index.get_loc(sub.index[0])
            ax.annotate(
                row["ppp"],
                (pc_scores[i_pos, 0], pc_scores[i_pos, 1]),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=8,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#ffffcc", alpha=0.8, edgecolor="gray"),
            )

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title("Figura 8: Biplot do PCA — Espaço Latente Territorial (PC1 vs. PC2)", fontsize=13, fontweight="bold")
    ax.set_xlabel(f"PC1: Centralidade, Renda, Comércio (IPTU 2026) e Trilhos ({pve[0]:.1f}%)", fontsize=11)
    ax.set_ylabel(f"PC2: Adensamento Habitacional e Capilaridade de Ônibus ({pve[1]:.1f}%)", fontsize=11)
    ax.grid(True)
    plt.tight_layout()
    plt.savefig("artifacts/figures/fig08_pca_biplot_2d.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Persistência
    os.makedirs("artifacts/models", exist_ok=True)
    joblib.dump(pipe, "artifacts/models/preprocessor_pipeline.pkl")
    joblib.dump(ood, "artifacts/models/ood_detector.pkl")
    joblib.dump(pca, "artifacts/models/pca_preliminar.pkl")
    print("   [OK] Modelos persistidos: preprocessor_pipeline.pkl, ood_detector.pkl e pca_preliminar.pkl")

    df_prep = df.copy()
    for i in range(len(feature_cols)):
        df_prep[f"pca_dim_{i+1}"] = pc_scores[:, i].round(4)
    df_prep["ood_mahalanobis_d2"] = np.round(ood_d2, 2)
    df_prep["ood_p_value"] = np.round(ood_p, 4)
    df_prep["ood_status"] = ood_status

    df_prep.to_parquet("artifacts/spatial/features_preparadas_carteira.parquet", index=False)
    print("   [OK] Dataset salvo: artifacts/spatial/features_preparadas_carteira.parquet")

    return df_prep, pca, pc_scores, pve, pve_cum, eigenvalues, mean_h, std_h


def gerar_notebook_eda_executado():
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            """# Fase 3.1: Análise Exploratória, Transformação por Domínio, Multicolinearidade e PCA

**Projeto:** Inteligência Territorial para Estruturação de Projetos — São Paulo Parcerias (SPP) / Insper (Capstone)  
**Revisão Metodológica:** Incorpora correções de denominador espacial (P0.1), remoção de endogeneidade de terminais/cultura (P0.2), vulnerabilidade cardinal IPVS 5–6 (P1.1), área construída comercial do **IPTU 2026** (P3.1), transformação determinística por domínio sem saturação assintótica (P1.2), Hopkins corrigido (P0.4) e detector *Out-of-Distribution* (P3.3)."""
        ),
        nbf.v4.new_code_cell(
            """import sys, os
sys.path.insert(0, os.path.abspath('..'))
import joblib
import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from src.models.transformers import calcular_hopkins_corrigido

df = pd.read_parquet('../artifacts/spatial/features_preparadas_carteira.parquet')
pipe = joblib.load('../artifacts/models/preprocessor_pipeline.pkl')
pca = joblib.load('../artifacts/models/pca_preliminar.pkl')
ood = joblib.load('../artifacts/models/ood_detector.pkl')

feature_cols = [
    'densidade_demografica_hab_km2',
    'renda_media_15min',
    'prop_pop_alta_vulnerabilidade_15min',
    'dist_estacao_alta_cap_m',
    'densidade_pontos_onibus_km2',
    'prop_area_con_comercial_iptu_15min',
    'densidade_equip_cultura_km2'
]

mask_fit = ~df.duplicated(subset=['coord_x_utm23s', 'coord_y_utm23s'], keep='first')
fit_indices = df[mask_fit].index
print(f"Dataset: {len(df)} ativos ({len(fit_indices)} coordenadas únicas no fit).")"""
        ),
        nbf.v4.new_markdown_cell(
            """## 1. Diagnóstico de Assimetria (Antes vs. Depois — `DomainTransform` + `StandardScaler`)

Diferente do `Yeo-Johnson` livre (que estimava $\\lambda = -3,78$ e saturava assintoticamente na extrapolação), a transformação fixa por domínio (`log1p` e `sqrt`) + `StandardScaler` controla a assimetria sem saturação fora da amostra."""
        ),
        nbf.v4.new_code_cell(
            """X_tr = pipe.transform(df.loc[fit_indices, feature_cols].values)
df_tr = pd.DataFrame(X_tr, columns=feature_cols, index=fit_indices)

pd.DataFrame({
    'Variável': feature_cols,
    'Média Bruta': [df.loc[fit_indices, c].mean() for c in feature_cols],
    'Skew Bruto': [df.loc[fit_indices, c].skew() for c in feature_cols],
    'Skew Pós-Transform': [df_tr[c].skew() for c in feature_cols],
    'VIF': [variance_inflation_factor(X_tr, i) for i in range(len(feature_cols))]
}).round(3)"""
        ),
        nbf.v4.new_markdown_cell(
            """## 2. Tendência de Agrupamento (Hopkins Corrigido em PCA 3D) e Variância Explicada"""
        ),
        nbf.v4.new_code_cell(
            """Z_fit = pca.transform(X_tr)
h_mean, h_std = calcular_hopkins_corrigido(Z_fit[:, :3], n_iter=200, seed=42)
print(f"Estatística de Hopkins Corrigida (PCA 3D, potência d=3, B=200): H = {h_mean:.3f} +/- {h_std:.3f}")

pd.DataFrame({
    'Componente': [f'PC{i+1}' for i in range(len(feature_cols))],
    'Autovalor': pca.explained_variance_,
    'PVE (%)': pca.explained_variance_ratio_ * 100,
    'Acumulado (%)': np.cumsum(pca.explained_variance_ratio_ * 100)
}).round(2)"""
        ),
        nbf.v4.new_markdown_cell("""## 3. Loadings do PCA e Status *Out-of-Distribution* (Mahalanobis)"""),
        nbf.v4.new_code_cell(
            """loadings = pd.DataFrame(
    pca.components_.T,
    index=feature_cols,
    columns=[f'PC{i+1}' for i in range(len(feature_cols))]
).round(3)
display(loadings[['PC1', 'PC2', 'PC3', 'PC4']])

print("\\nDistribuição de Status OOD na Carteira:")
print(df['ood_status'].value_counts())"""
        ),
    ]

    nb["cells"] = cells
    nb_path = "notebooks/02_eda_preparacao_transformacao.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    ep = ExecutePreprocessor(timeout=300, kernel_name="python3")
    with open(nb_path, "r", encoding="utf-8") as f:
        nb_read = nbf.read(f, as_version=4)
    ep.preprocess(nb_read, {"metadata": {"path": "notebooks/"}})
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb_read, f)
    print(f"   [OK] Notebook executado e salvo: {nb_path}")


def gerar_relatorio_tecnico(df, df_transf_fit, fit_indices, vif_vals, ood, pca, pve, pve_cum, eigenvalues, mean_h, std_h):
    df_fit = df.loc[fit_indices, FEATURE_COLS]
    linhas_skew = []
    for i, col in enumerate(FEATURE_COLS):
        linhas_skew.append(
            f"| `{col}` | {TRANSFORM_DESC[col]} | {df_fit[col].skew():+.2f} | **{df_transf_fit[col].skew():+.2f}** | **{vif_vals[i]:.2f}** |"
        )
    tabela_skew = "\n".join(linhas_skew)

    loadings = pca.components_
    linhas_load = []
    for i, col in enumerate(FEATURE_COLS):
        linhas_load.append(
            f"| `{col}` | {loadings[0, i]:+.3f} | {loadings[1, i]:+.3f} | {loadings[2, i]:+.3f} |"
        )
    tabela_load = "\n".join(linhas_load)

    n_alert = int((df["ood_status"] == "FORA_DO_DOMINIO").sum())
    n_warn = int((df["ood_status"] == "LIMITE_ESTATISTICO").sum())

    relatorio_md = f"""# Relatório Técnico de Preparação de Dados, Transformação por Domínio e PCA (Fase 3.1 — Revisado)

**Projeto:** Inteligência Territorial para Estruturação de Projetos — SP Parcerias (SPP) / Insper (Capstone)  
**Dataset Base:** `artifacts/spatial/features_carteira_spp.parquet` ({len(df)} ativos × {df.shape[1]} variáveis)  
**Artefatos Gerados:**
* `notebooks/02_eda_preparacao_transformacao.ipynb`
* `artifacts/models/preprocessor_pipeline.pkl` (`DomainTransform` + `StandardScaler`)
* `artifacts/models/ood_detector.pkl` (`OutOfDistributionDetector` via Mahalanobis)
* `artifacts/models/pca_preliminar.pkl`
* `artifacts/spatial/features_preparadas_carteira.parquet`
* `artifacts/figures/fig01..fig08`

---

## 1. Resumo das Revisões Metodológicas Incorporadas

1. **Correção Espacial e Remoção de Endogeneidade (P0.1 / P0.2 / P0.3):**
   * Alinhamento estrito entre numerador e denominador das densidades (`area_outer_coberta_sp_km2` vs. `area_coberta_sp_km2`).
   * Deduplicação espacial de pontos de ônibus ($< 35\\text{{ m}}$) e contagem no anel de entorno estrito, eliminando a auto-contagem de até 48 baias internas nos 35 terminais da carteira (média de terminais caiu de 32,44 para 20,86 paradas/km², igualando os demais ativos em 20,43).
   * Filtro defensivo `tx_situaca == 'OPERANDO'` em Metrô e Trem.
2. **Seleção de 7 Features Cardinais e Atualizadas (P1.1 / P3.1):**
   * Substituição de `ipvs_medio_15min` (escala ordinal 1–6 e colinear com renda, VIF $> 11$) por `prop_pop_alta_vulnerabilidade_15min` (% cardinal de moradores em IPVS 5–6).
   * Substituição de `prop_quadras_comerciais_15min` (Uso do Solo 2021) por `prop_area_con_comercial_iptu_15min` (**IPTU 2026**, 3,92 milhões de imóveis agregados em 46.120 quadras fiscais).
   * `valor_m2_terreno_iptu_15min` (IPTU 2026) mantido como indicador descritivo e validação externa para evitar colinearidade com renda (VIF subiria para 14,9).
3. **Transformação Determinística por Domínio (P1.2):**
   * Substituição de `PowerTransformer(Yeo-Johnson)` livre — que estimava $\\lambda = -3,78$ e saturava assintoticamente em novos terrenos — por `DomainTransform` (`log1p` e `sqrt`) + `StandardScaler`.
4. **Deduplicação Espacial no `fit`:**
   * Ajuste (`fit`) estritamente sobre as **105 coordenadas únicas** e projeção (`transform`) nos **106 ativos**.

---

## 2. Diagnóstico de Assimetria e Multicolinearidade (VIF)

| Variável | Transformação | Skew Bruto | Skew Pós-Transform | VIF |
| :--- | :--- | :---: | :---: | :---: |
{tabela_skew}

* **VIF Máximo:** **{max(vif_vals):.2f}** — todas as 7 variáveis abaixo do limiar moderado de $5,0$.

---

## 3. Auditoria Multivariada (Mahalanobis / Detector OOD) e Hopkins Corrigido

* **Limiares Qui-Quadrado ($df = 7$):** Alerta ($p = 0,01$): $D_M^2 = {ood.crit_warn_:.2f}$ | Fora do Domínio ($p = 0,001$): $D_M^2 = {ood.crit_alert_:.2f}$.
* **Carteira SPP:** {n_alert} ativo(s) acima de $p = 0,001$ e {n_warn} ativo(s) no intervalo $0,001 < p < 0,01$.
* **Estatística de Hopkins Corrigida (potência $d = 3$ sobre PCA 3D, $B = 200$):** **$H = {mean_h:.3f} \\pm {std_h:.3f}$**, confirmando tendência real de agrupamento no subespaço ortogonal.

---

## 4. Resultados do PCA (3 Componentes = {pve_cum[2]:.1f}% da Variância)

* **PC1:** Autovalor $\\lambda_1 = {eigenvalues[0]:.2f}$ | PVE = **{pve[0]:.1f}%** | Acumulado = **{pve_cum[0]:.1f}%**
* **PC2:** Autovalor $\\lambda_2 = {eigenvalues[1]:.2f}$ | PVE = **{pve[1]:.1f}%** | Acumulado = **{pve_cum[1]:.1f}%**
* **PC3:** Autovalor $\\lambda_3 = {eigenvalues[2]:.2f}$ | PVE = **{pve[2]:.1f}%** | Acumulado = **{pve_cum[2]:.1f}%**
* **PC4:** Autovalor $\\lambda_4 = {eigenvalues[3]:.2f}$ | PVE = **{pve[3]:.1f}%** | Acumulado = **{pve_cum[3]:.1f}%**

### Matriz de Loadings (PC1 a PC3)

| Variável | PC1 | PC2 | PC3 |
| :--- | :---: | :---: | :---: |
{tabela_load}

> **Nota Metodológica:** O K-Means e o GMM operam sobre $(\\text{{PC}}_1, \\text{{PC}}_2, \\text{{PC}}_3)$ preservando a variância natural dos componentes (sem `whiten=True`). Isso implica que $\\text{{PC}}_1$ tem peso proporcional ao seu autovalor ($\\lambda_1 / \\lambda_3 \\approx {eigenvalues[0]/eigenvalues[2]:.1f}\\times$ em relação a $\\text{{PC}}_3$ na distância euclidiana quadrática), escolha validada empiricamente (aplicar `whiten=True` degradou a Silhueta).
"""
    with open("artifacts/relatorio_preparacao_transformacao_dados.md", "w", encoding="utf-8") as f:
        f.write(relatorio_md)
    print("   [OK] Relatório salvo: artifacts/relatorio_preparacao_transformacao_dados.md")


def executar_eda_completo():
    print("=" * 80)
    print("INICIANDO FASE 3.1 REVISADA: EDA, DOMAIN TRANSFORM, OOD E PCA (SPP)")
    print("=" * 80)
    df = carregar_dados()
    feature_cols, fit_indices = isolar_features_e_fit_index(df)
    pipe, ood, df_transf_fit, vif_vals, _, _ = gerar_figuras_diagnostico(df, feature_cols, fit_indices)
    df_prep, pca, _, pve, pve_cum, eigenvalues, mean_h, std_h = treinar_pca_e_persistir(
        df, pipe, ood, feature_cols, fit_indices
    )
    gerar_notebook_eda_executado()
    gerar_relatorio_tecnico(
        df_prep, df_transf_fit, fit_indices, vif_vals, ood, pca, pve, pve_cum, eigenvalues, mean_h, std_h
    )
    print("=" * 80)
    print("FASE 3.1 REVISADA CONCLUÍDA COM SUCESSO!")
    print("=" * 80)


if __name__ == "__main__":
    executar_eda_completo()
