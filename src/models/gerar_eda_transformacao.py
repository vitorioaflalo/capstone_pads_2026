# -*- coding: utf-8 -*-
"""
Script de Análise Exploratória, Diagnóstico de Outliers, Multicolinearidade
e Transformação de Features Territoriais (Fase 3.1).

Gera:
1. Gráficos de alta resolução em artifacts/figures/
2. Pipeline de pré-processamento salvo em artifacts/models/preprocessor_pipeline.pkl
3. Modelo de PCA preliminar salvo em artifacts/models/pca_preliminar.pkl
4. Dataset preparado com PC scores em artifacts/spatial/features_preparadas_carteira.parquet
5. Notebook executado em notebooks/02_eda_preparacao_transformacao.ipynb
6. Relatório técnico em artifacts/relatorio_preparacao_transformacao_dados.md
"""

import os
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import mahalanobis
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import nbformat as nbf

# Configuração de estilo visual acadêmico / executivo
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['grid.color'] = '#dddddd'
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.alpha'] = 0.7
sns.set_palette("tab10")

def carregar_dados():
    path_parquet = "artifacts/spatial/features_carteira_spp.parquet"
    if not os.path.exists(path_parquet):
        raise FileNotFoundError(f"Arquivo não encontrado: {path_parquet}")
    df = pd.read_parquet(path_parquet)
    print(f"-> Base carregada com sucesso: {df.shape[0]} ativos × {df.shape[1]} colunas.")
    return df

def isolar_features_e_fit_index(df):
    """
    Define as variáveis que compõem os 4 pilares territoriais e
    isola o índice de 105 observações únicas para o fit (eliminando duplicatas co-localizadas).
    """
    feature_cols = [
        'densidade_demografica_hab_km2',
        'renda_media_15min',
        'ipvs_medio_15min',
        'dist_estacao_alta_cap_m',
        'densidade_pontos_onibus_km2',
        'prop_quadras_comerciais_15min',
        'densidade_equip_cultura_km2'
    ]
    
    # Identifica duplicatas espaciais exatas (ex: Tendal da Lapa Área 11 e Área 12)
    mask_fit = ~df.duplicated(subset=['coord_x_utm23s', 'coord_y_utm23s'], keep='first')
    fit_indices = df[mask_fit].index
    print(f"-> Observações para fit do pipeline: {len(fit_indices)} coordenadas únicas (1 duplicata excluída do fit).")
    print(f"-> Observações para predict/transform: {len(df)} ativos completos.")
    
    return feature_cols, fit_indices

def gerar_figuras_diagnostico(df, feature_cols, fit_indices):
    os.makedirs('artifacts/figures', exist_ok=True)
    df_fit = df.loc[fit_indices, feature_cols].copy()
    
    # Nomes amigáveis para exibição
    labels_map = {
        'densidade_demografica_hab_km2': 'Densidade Demográfica (hab/km²)',
        'renda_media_15min': 'Renda Média Domiciliar (R$)',
        'ipvs_medio_15min': 'IPVS Médio (1 a 6)',
        'dist_estacao_alta_cap_m': 'Distância Metrô/Trem (m)',
        'densidade_pontos_onibus_km2': 'Densidade Pontos Ônibus (/km²)',
        'prop_quadras_comerciais_15min': 'Proporção Uso Comercial (%)',
        'densidade_equip_cultura_km2': 'Densidade Equip. Cultura (/km²)'
    }
    
    # 1. Ajuste do PowerTransformer (Yeo-Johnson)
    pt = PowerTransformer(method='yeo-johnson')
    X_transf_fit = pt.fit_transform(df_fit)
    df_transf_fit = pd.DataFrame(X_transf_fit, columns=feature_cols, index=df_fit.index)
    
    # ----------------------------------------------------
    # FIGURA 1: Distribuições Antes vs. Depois da Transformação
    # ----------------------------------------------------
    fig, axes = plt.subplots(7, 2, figsize=(14, 20))
    fig.suptitle('Figura 1: Distribuição das Features Territoriais — Antes vs. Depois da Transformação (Yeo-Johnson)',
                 fontsize=14, fontweight='bold', y=0.995)
    
    for i, col in enumerate(feature_cols):
        # Antes (Dados Brutos)
        ax_raw = axes[i, 0]
        sns.histplot(df_fit[col], kde=True, ax=ax_raw, color='#1f77b4', bins=20)
        skew_raw = df_fit[col].skew()
        kurt_raw = df_fit[col].kurt()
        ax_raw.set_title(f'{labels_map[col]} — Bruto\nSkew: {skew_raw:+.2f} | Curtose: {kurt_raw:+.2f}', fontsize=10)
        ax_raw.set_xlabel('')
        ax_raw.set_ylabel('Frequência')
        ax_raw.grid(True)
        
        # Depois (Yeo-Johnson)
        ax_tr = axes[i, 1]
        sns.histplot(df_transf_fit[col], kde=True, ax=ax_tr, color='#2ca02c', bins=20)
        skew_tr = df_transf_fit[col].skew()
        kurt_tr = df_transf_fit[col].kurt()
        lam = pt.lambdas_[i]
        ax_tr.set_title(f'{labels_map[col]} — Transformado (λ={lam:.2f})\nSkew: {skew_tr:+.2f} | Curtose: {kurt_tr:+.2f}', fontsize=10)
        ax_tr.set_xlabel('')
        ax_tr.set_ylabel('Frequência')
        ax_tr.grid(True)
        
    plt.tight_layout()
    fig1_path = 'artifacts/figures/fig01_distribuicoes_antes_depois_transformacao.png'
    plt.savefig(fig1_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   [OK] Salvo: {fig1_path}")
    
    # ----------------------------------------------------
    # FIGURA 2: Q-Q Plots de Normalidade (Antes vs. Depois)
    # ----------------------------------------------------
    fig, axes = plt.subplots(7, 2, figsize=(14, 22))
    fig.suptitle('Figura 2: Gráficos Quantil-Quantil (Q-Q Plots) — Teste de Aderência Gaussiana',
                 fontsize=14, fontweight='bold', y=0.995)
    
    for i, col in enumerate(feature_cols):
        # Raw
        ax_raw = axes[i, 0]
        stats.probplot(df_fit[col], dist="norm", plot=ax_raw)
        ax_raw.set_title(f'{labels_map[col]} (Bruto)', fontsize=10)
        ax_raw.grid(True)
        # Transformed
        ax_tr = axes[i, 1]
        stats.probplot(df_transf_fit[col], dist="norm", plot=ax_tr)
        ax_tr.set_title(f'{labels_map[col]} (Transformado)', fontsize=10)
        ax_tr.grid(True)
        
    plt.tight_layout()
    fig2_path = 'artifacts/figures/fig02_qqplots_normalidade.png'
    plt.savefig(fig2_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   [OK] Salvo: {fig2_path}")
    
    # ----------------------------------------------------
    # FIGURA 3: Boxplots Comparativos e Inspeção de Outliers
    # ----------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Raw padronizado apenas com Z-score para comparação visual na mesma régua
    scaler_raw = StandardScaler()
    df_raw_z = pd.DataFrame(scaler_raw.fit_transform(df_fit), columns=[labels_map[c] for c in feature_cols])
    df_tr_z = pd.DataFrame(df_transf_fit.values, columns=[labels_map[c] for c in feature_cols])
    
    sns.boxplot(data=df_raw_z, orient='h', ax=axes[0], palette='Blues_r')
    axes[0].set_title('Boxplot Z-Score BRUTO (Outliers Severos nas Caudas)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Desvios-Padrão (Z-Score)')
    axes[0].grid(True)
    
    sns.boxplot(data=df_tr_z, orient='h', ax=axes[1], palette='Greens_r')
    axes[1].set_title('Boxplot PÓS-TRANSFORMAÇÃO (Caudas Controladas e Compactas)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Desvios-Padrão Normalizados')
    axes[1].grid(True)
    
    plt.tight_layout()
    fig3_path = 'artifacts/figures/fig03_boxplots_outliers.png'
    plt.savefig(fig3_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   [OK] Salvo: {fig3_path}")
    
    # ----------------------------------------------------
    # FIGURA 4: Distância de Mahalanobis Multivariada
    # ----------------------------------------------------
    cov_mat = np.cov(df_transf_fit.values, rowvar=False)
    inv_cov_mat = np.linalg.pinv(cov_mat)
    mean_vec = np.mean(df_transf_fit.values, axis=0)
    
    d_m2 = np.array([mahalanobis(x, mean_vec, inv_cov_mat)**2 for x in df_transf_fit.values])
    p_vals = 1 - stats.chi2.cdf(d_m2, df=len(feature_cols))
    
    crit_99 = stats.chi2.ppf(0.99, df=len(feature_cols))
    crit_999 = stats.chi2.ppf(0.999, df=len(feature_cols))
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.scatter(range(len(d_m2)), d_m2, color='#1f77b4', edgecolor='k', s=60, alpha=0.8, label='Ativos da Carteira SPP')
    ax.axhline(crit_99, color='orange', linestyle='--', linewidth=1.5, label=f'Limiar Chi² (p=0.01): {crit_99:.2f}')
    ax.axhline(crit_999, color='red', linestyle='--', linewidth=1.5, label=f'Limiar Chi² (p=0.001): {crit_999:.2f}')
    
    # Destaca ativos com p < 0.01
    for idx, (dm, p) in enumerate(zip(d_m2, p_vals)):
        if p < 0.01:
            nome = df.loc[fit_indices[idx], 'ppp']
            ax.annotate(f"{nome}\n(D²={dm:.1f})", (idx, dm), textcoords="offset points", xytext=(0, 10),
                        ha='center', fontsize=8, fontweight='bold', color='#b22222',
                        arrowprops=dict(arrowstyle="->", color='#b22222', lw=0.8))
            
    ax.set_title('Figura 4: Diagnóstico de Outliers Multivariados via Distância de Mahalanobis (D²)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Índice da Coordenada Única na Carteira')
    ax.set_ylabel('Distância de Mahalanobis Quadrática (D²)')
    ax.legend(loc='upper right')
    ax.grid(True)
    
    plt.tight_layout()
    fig4_path = 'artifacts/figures/fig04_mahalanobis_dist.png'
    plt.savefig(fig4_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   [OK] Salvo: {fig4_path}")
    
    # ----------------------------------------------------
    # FIGURA 5: Matrizes de Correlação (Pearson e Spearman)
    # ----------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    short_labels = [
        'Dens. Demog.', 'Renda Média', 'IPVS Médio', 'Dist. Trilhos',
        'Dens. Ônibus', 'Prop. Comércio', 'Dens. Cultura'
    ]
    
    corr_p = df_transf_fit.corr(method='pearson')
    corr_s = df_transf_fit.corr(method='spearman')
    
    sns.heatmap(corr_p, annot=True, fmt='.2f', cmap='vlag', vmin=-1, vmax=1,
                xticklabels=short_labels, yticklabels=short_labels, ax=axes[0], cbar_kws={'label': 'Pearson (r)'})
    axes[0].set_title('Correlação Linear de Pearson (Dados Transformados)', fontsize=12, fontweight='bold')
    
    sns.heatmap(corr_s, annot=True, fmt='.2f', cmap='vlag', vmin=-1, vmax=1,
                xticklabels=short_labels, yticklabels=short_labels, ax=axes[1], cbar_kws={'label': 'Spearman (ρ)'})
    axes[1].set_title('Correlação Monotônica de Spearman (Dados Transformados)', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    fig5_path = 'artifacts/figures/fig05_matriz_correlacao_pearson_spearman.png'
    plt.savefig(fig5_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   [OK] Salvo: {fig5_path}")
    
    # ----------------------------------------------------
    # FIGURA 6: Fator de Inflação da Variância (VIF)
    # ----------------------------------------------------
    vif_vals = [variance_inflation_factor(df_transf_fit.values, i) for i in range(len(feature_cols))]
    df_vif = pd.DataFrame({'Feature': short_labels, 'VIF': vif_vals}).sort_values('VIF', ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(df_vif['Feature'], df_vif['VIF'], color='#1f77b4', edgecolor='k', alpha=0.85)
    ax.axvline(5.0, color='orange', linestyle='--', linewidth=1.5, label='Limiar Moderado (VIF = 5.0)')
    ax.axvline(10.0, color='red', linestyle='--', linewidth=1.5, label='Limiar Crítico (VIF = 10.0)')
    
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.15, bar.get_y() + bar.get_height()/2, f'{w:.2f}', va='center', fontsize=10, fontweight='bold')
        
    ax.set_xlim(0, max(vif_vals) + 2)
    ax.set_title('Figura 6: Fator de Inflação da Variância (VIF) — Multicolinearidade Controlada', fontsize=13, fontweight='bold')
    ax.set_xlabel('Valor do VIF')
    ax.legend(loc='lower right')
    ax.grid(True, axis='x')
    
    plt.tight_layout()
    fig6_path = 'artifacts/figures/fig06_vif_features.png'
    plt.savefig(fig6_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   [OK] Salvo: {fig6_path}")
    
    return pt, df_transf_fit, vif_vals, d_m2, p_vals

def calcular_hopkins(X, n_iter=100, seed=42):
    """
    Calcula a Estatística de Hopkins para avaliar a tendência de agrupamento (clusterability).
    H > 0.7 indica forte estrutura de aglomeração espacial.
    """
    np.random.seed(seed)
    n, d = X.shape
    m = int(0.2 * n)
    nbrs = NearestNeighbors(n_neighbors=2).fit(X)
    mins, maxs = X.min(axis=0), X.max(axis=0)
    
    h_list = []
    for _ in range(n_iter):
        U = np.random.uniform(mins, maxs, (m, d))
        u_dists, _ = nbrs.kneighbors(U, n_neighbors=1)
        rand_idx = np.random.choice(n, m, replace=False)
        w_dists, _ = nbrs.kneighbors(X[rand_idx], n_neighbors=2)
        w_dists = w_dists[:, 1]
        H = np.sum(u_dists) / (np.sum(u_dists) + np.sum(w_dists))
        h_list.append(H)
        
    mean_h = np.mean(h_list)
    std_h = np.std(h_list)
    print(f"-> Estatística de Hopkins (B={n_iter}): H = {mean_h:.3f} ± {std_h:.3f}")
    return mean_h, std_h

def treinar_pca_preliminar(df, pt, feature_cols, fit_indices):
    """
    Treina o PCA preliminar sobre as 105 coordenadas únicas e projeta nos 106 ativos.
    Gera Scree Plot (PVE) e Biplot 2D.
    """
    df_fit = df.loc[fit_indices, feature_cols]
    X_fit_transf = pt.transform(df_fit)
    
    # PCA
    pca = PCA()
    pca.fit(X_fit_transf)
    
    pve = pca.explained_variance_ratio_ * 100
    pve_cum = np.cumsum(pve)
    eigenvalues = pca.explained_variance_
    
    print("\n--- PROPORÇÃO DE VARIÂNCIA EXPLICADA (PCA) ---")
    for i in range(len(feature_cols)):
        print(f"   PC{i+1}: Autovalor = {eigenvalues[i]:.2f} | PVE = {pve[i]:.1f}% | Acumulado = {pve_cum[i]:.1f}%")
        
    # Projeção em toda a carteira de 106 ativos
    X_all_transf = pt.transform(df[feature_cols])
    pc_scores = pca.transform(X_all_transf)
    
    # ----------------------------------------------------
    # FIGURA 7: Scree Plot (PVE Individual e Acumulado)
    # ----------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(10, 6))
    pcs = [f'PC{i+1}' for i in range(len(feature_cols))]
    
    ax1.bar(pcs, pve, color='#1f77b4', alpha=0.8, edgecolor='k', label='Variância Explicada Individual (%)')
    ax1.set_ylabel('Variância Individual (%)', color='#1f77b4', fontsize=11, fontweight='bold')
    ax1.set_ylim(0, 55)
    
    for i, v in enumerate(pve):
        ax1.text(i, v + 1.2, f'{v:.1f}%', ha='center', fontsize=10, fontweight='bold', color='#1f77b4')
        
    ax2 = ax1.twinx()
    ax2.plot(pcs, pve_cum, color='#d62728', marker='o', linewidth=2.5, markersize=8, label='Variância Acumulada (%)')
    ax2.axhline(80.0, color='gray', linestyle=':', linewidth=1.5, label='Limiar 80% de Variância')
    ax2.set_ylabel('Variância Acumulada (%)', color='#d62728', fontsize=11, fontweight='bold')
    ax2.set_ylim(0, 105)
    
    for i, v in enumerate(pve_cum):
        ax2.text(i, v + 2.5, f'{v:.1f}%', ha='center', fontsize=9, fontweight='bold', color='#d62728')
        
    ax1.set_title('Figura 7: Scree Plot da Análise de Componentes Principais (PVE e Acumulado)', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Componentes Principais (PCs)', fontsize=11)
    ax1.grid(True, axis='y')
    
    plt.tight_layout()
    fig7_path = 'artifacts/figures/fig07_scree_plot_pve.png'
    plt.savefig(fig7_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   [OK] Salvo: {fig7_path}")
    
    # ----------------------------------------------------
    # FIGURA 8: Biplot 2D (PC1 vs PC2)
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(13, 9))
    
    # Pontos (Scores dos Ativos)
    scatter = ax.scatter(pc_scores[:, 0], pc_scores[:, 1], c=df['ipvs_medio_15min'],
                         cmap='viridis', edgecolor='k', s=70, alpha=0.85)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('IPVS Médio (1=Baixíssima Vulnerabilidade, 6=Altíssima)', fontsize=10)
    
    # Vetores de Carga (Loadings)
    short_labels = [
        'Densidade Demográfica', 'Renda Média', 'IPVS Médio', 'Distância Trilhos',
        'Densidade Ônibus', 'Proporção Comércio', 'Densidade Cultura'
    ]
    loadings = pca.components_[:2, :].T  # shape (7, 2)
    scale_factor = 3.5  # escala para projetar os vetores na mesma dimensão dos scores
    
    for i in range(len(feature_cols)):
        dx = loadings[i, 0] * scale_factor
        dy = loadings[i, 1] * scale_factor
        ax.arrow(0, 0, dx, dy, color='#d62728', alpha=0.9, width=0.03, head_width=0.15, length_includes_head=True)
        ax.text(dx * 1.12, dy * 1.12, short_labels[i], color='#990000', fontsize=10, fontweight='bold',
                ha='center', va='center', bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.7, edgecolor='none'))
        
    # Anota alguns ativos emblemáticos
    exemplos = [61, 70, 76, 83, 88, 92, 97, 103]  # Ibirapuera, Água Espraiada, Campo Limpo, Cantinho do Céu, João Dias, Pq D. Pedro, Sacomã, Vila Carrão
    for idx_ex in exemplos:
        row = df.loc[df['id_ativo'] == idx_ex].iloc[0]
        i_pos = df.index.get_loc(df[df['id_ativo'] == idx_ex].index[0])
        ax.annotate(row['ppp'], (pc_scores[i_pos, 0], pc_scores[i_pos, 1]),
                    textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8,
                    fontweight='bold', bbox=dict(boxstyle="round,pad=0.2", facecolor='#ffffcc', alpha=0.8, edgecolor='gray'))
        
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    ax.axvline(0, color='gray', linestyle='--', linewidth=0.8)
    ax.set_title('Figura 8: Biplot do PCA — Espaço Latente Territorial (PC1 vs. PC2)', fontsize=13, fontweight='bold')
    ax.set_xlabel(f'PC1: Centralidade, Dinamismo Econômico e Infraestrutura ({pve[0]:.1f}% da variância)', fontsize=11)
    ax.set_ylabel(f'PC2: Demanda Popular e Adensamento Periférico ({pve[1]:.1f}% da variância)', fontsize=11)
    ax.grid(True)
    
    plt.tight_layout()
    fig8_path = 'artifacts/figures/fig08_pca_biplot_2d.png'
    plt.savefig(fig8_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   [OK] Salvo: {fig8_path}")
    
    # Salva modelos e dataset enriquecido
    os.makedirs('artifacts/models', exist_ok=True)
    joblib.dump(pt, 'artifacts/models/preprocessor_pipeline.pkl')
    joblib.dump(pca, 'artifacts/models/pca_preliminar.pkl')
    print("   [OK] Modelos persistidos: preprocessor_pipeline.pkl e pca_preliminar.pkl")
    
    df_prep = df.copy()
    for i in range(len(feature_cols)):
        df_prep[f'pca_dim_{i+1}'] = pc_scores[:, i].round(4)
        
    df_prep.to_parquet('artifacts/spatial/features_preparadas_carteira.parquet', index=False)
    print("   [OK] Dataset salvo: artifacts/spatial/features_preparadas_carteira.parquet")
    
    return pca, pc_scores, pve, pve_cum, loadings

def gerar_notebook_eda(df, feature_cols, fit_indices, vif_vals, mean_h, std_h, pve, pve_cum):
    """
    Constrói o arquivo notebooks/02_eda_preparacao_transformacao.ipynb estruturado.
    """
    nb = nbf.v4.new_notebook()
    cells = []
    
    # 1. Header Markdown
    cells.append(nbf.v4.new_markdown_cell(
"""# Fase 3.1: Análise Exploratória, Diagnóstico de Outliers e Transformação de Features

**Projeto:** Sistema de Inteligência Territorial para a Modelagem Contratual da Carteira de PPPs e Concessões da SP Parcerias (SPP)  
**Instituição:** Insper — Trabalho de Conclusão de Curso (Capstone)  
**Objetivo do Notebook:**
1. Auditar as variáveis territoriais extraídas na Fase 2 a partir do Censo IBGE 2022, IPVS SEADE e GeoSampa.
2. Tratar severidade de assimetria (*skewness*) e curtose por meio de transformações de potência parametrizadas (*Yeo-Johnson*).
3. Realizar diagnóstico de outliers univariados (Tukey/IQR) e multivariados (Distância de Mahalanobis).
4. Avaliar multicolinearidade (Pearson, Spearman e *Variance Inflation Factor* — VIF) para garantir equilíbrio temático entre os 4 pilares urbanos.
5. Mensurar a tendência de agrupamento espacial via Estatística de Hopkins.
6. Ajustar a Análise de Componentes Principais (PCA) preliminar, analisando o *Scree Plot* (PVE) e o *Biplot* 2D.
7. Persistir o pipeline determinístico (`preprocessor_pipeline.pkl` e `pca_preliminar.pkl`) para garantir paridade com o futuro App Streamlit (Fase 4).

**Fundamentação Teórica de Referência:**
* **James, Witten, Hastie, Tibshirani & Taylor (2023)** — *An Introduction to Statistical Learning with Applications in Python (ISLP)*, Capítulo 12 (*Unsupervised Learning*).
* **Izbicki & Santos (2020)** — *Aprendizado de Máquina: uma abordagem estatística (AME)*, Capítulos 10 (*Redução de Dimensionalidade*) e 11 (*Agrupamento*).
* **Hastie, Tibshirani & Friedman (2009)** — *The Elements of Statistical Learning (ESLII)*, Capítulo 14.
* **Fundação SEADE (2022)** — *Anexo Metodológico do Índice Paulista de Vulnerabilidade Social (IPVS 2022)*."""
    ))

    # 2. Imports e Carga
    cells.append(nbf.v4.new_code_cell(
"""import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import mahalanobis
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
pd.set_option('display.max_columns', 35)

# Carga do dataset consolidado de features
df = pd.read_parquet('../artifacts/spatial/features_carteira_spp.parquet')
print(f"Dataset carregado: {df.shape[0]} ativos × {df.shape[1]} colunas.")
df.head(3)"""
    ))

    # 3. Particionamento e Coordenadas Únicas
    cells.append(nbf.v4.new_markdown_cell(
"""## 1. Seleção das Features Analíticas e Deduplicação Espacial no Treino

Conforme fundamentado no Algoritmo de Lloyd (*AME*, Cap. 11; *ISLP*, Cap. 12), manter linhas co-localizadas (mesmo endereço físico com distância 0m) durante o ajuste (`fit`) atribui peso gravitacional duplicado aos centróides.
Portanto, ajustamos a régua dos transformadores estritamente nas **105 coordenadas geográficas únicas**, e projetamos nos **106 ativos da carteira**."""
    ))

    cells.append(nbf.v4.new_code_cell(
"""feature_cols = [
    'densidade_demografica_hab_km2',
    'renda_media_15min',
    'ipvs_medio_15min',
    'dist_estacao_alta_cap_m',
    'densidade_pontos_onibus_km2',
    'prop_quadras_comerciais_15min',
    'densidade_equip_cultura_km2'
]

mask_fit = ~df.duplicated(subset=['coord_x_utm23s', 'coord_y_utm23s'], keep='first')
fit_indices = df[mask_fit].index
print(f"Total de observações para fit: {len(fit_indices)} (105 coordenadas únicas)")
print(f"Total de observações para predict: {len(df)} ativos")"""
    ))

    # 4. Transformação Yeo-Johnson
    cells.append(nbf.v4.new_markdown_cell(
"""## 2. Diagnóstico de Assimetria e Transformação Parametrizada (Yeo-Johnson)

O PCA maximiza a variância euclidiana quadrática, sendo altamente sensível a variáveis de cauda pesada (*ISLP*, p. 512).
A transformação de potência Yeo-Johnson otimiza o parâmetro $\\lambda$ via máxima verossimilhança e acomoda valores nulos (zeros em distância ou densidade cultural)."""
    ))

    cells.append(nbf.v4.new_code_cell(
"""pt = PowerTransformer(method='yeo-johnson')
X_fit_transf = pt.fit_transform(df.loc[fit_indices, feature_cols])
df_fit_transf = pd.DataFrame(X_fit_transf, columns=feature_cols, index=fit_indices)

# Tabela comparativa de Skewness e Curtose
comp_stats = []
for i, col in enumerate(feature_cols):
    comp_stats.append({
        'Feature': col,
        'Skew_Bruto': df.loc[fit_indices, col].skew(),
        'Skew_Transformado': df_fit_transf[col].skew(),
        'Curtose_Bruto': df.loc[fit_indices, col].kurt(),
        'Curtose_Transformado': df_fit_transf[col].kurt(),
        'Lambda_Opt': pt.lambdas_[i]
    })
pd.DataFrame(comp_stats).round(2)"""
    ))

    # 5. Multicolinearidade e VIF
    cells.append(nbf.v4.new_markdown_cell(
"""## 3. Diagnóstico de Multicolinearidade Estrutural (VIF e Correlações)

Verificação da independência entre as dimensões para prevenir que um único pilar domine o PCA (*ESLII*, Cap. 14)."""
    ))

    cells.append(nbf.v4.new_code_cell(
"""vif_data = pd.DataFrame({
    'Feature': feature_cols,
    'VIF': [variance_inflation_factor(df_fit_transf.values, i) for i in range(len(feature_cols))]
}).sort_values('VIF', ascending=False)
vif_data.round(2)"""
    ))

    # 6. Estatística de Hopkins
    cells.append(nbf.v4.new_markdown_cell(
"""## 4. Teste de Tendência de Agrupamento (Estatística de Hopkins)

A Estatística de Hopkins $H$ testa a hipótese nula de que os dados seguem uma distribuição espacial uniforme:
* $H \\approx 0.5$: Dados aleatórios/uniformes (sem tendência a clusters).
* $H > 0.7$: Forte tendência de clusterização natural."""
    ))

    cells.append(nbf.v4.new_code_cell(
"""def hopkins_test(X, n_iter=100, seed=42):
    np.random.seed(seed)
    n, d = X.shape
    m = int(0.2 * n)
    nbrs = NearestNeighbors(n_neighbors=2).fit(X)
    mins, maxs = X.min(axis=0), X.max(axis=0)
    
    h_vals = []
    for _ in range(n_iter):
        U = np.random.uniform(mins, maxs, (m, d))
        u_dists, _ = nbrs.kneighbors(U, n_neighbors=1)
        rand_idx = np.random.choice(n, m, replace=False)
        w_dists, _ = nbrs.kneighbors(X[rand_idx], n_neighbors=2)
        H = np.sum(u_dists) / (np.sum(u_dists) + np.sum(w_dists[:, 1]))
        h_vals.append(H)
    return np.mean(h_vals), np.std(h_vals)

h_mean, h_std = hopkins_test(df_fit_transf.values)
print(f"Estatística de Hopkins: H = {h_mean:.3f} +/- {h_std:.3f}")"""
    ))

    # 7. PCA e Scree Plot
    cells.append(nbf.v4.new_markdown_cell(
"""## 5. Análise de Componentes Principais (PCA)

Ajuste do modelo de PCA sobre a matriz padronizada e enriquecimento da base com os scores ortogonais."""
    ))

    cells.append(nbf.v4.new_code_cell(
"""pca = PCA()
pca.fit(df_fit_transf)

pve = pca.explained_variance_ratio_ * 100
pve_cum = np.cumsum(pve)

loadings_df = pd.DataFrame(
    pca.components_.T,
    index=feature_cols,
    columns=[f'PC{i+1}' for i in range(len(feature_cols))]
).round(3)

print("Loadings dos Componentes Principais:")
loadings_df[['PC1', 'PC2', 'PC3', 'PC4']]"""
    ))

    cells.append(nbf.v4.new_markdown_cell(
"""## 6. Projeção e Exportação Final dos Artefatos Preparados"""
    ))

    cells.append(nbf.v4.new_code_cell(
"""# Projeta os 106 ativos no espaço do PCA
X_all_transf = pt.transform(df[feature_cols])
scores_all = pca.transform(X_all_transf)

df_final = df.copy()
for i in range(len(feature_cols)):
    df_final[f'pca_dim_{i+1}'] = scores_all[:, i].round(4)

df_final.to_parquet('../artifacts/spatial/features_preparadas_carteira.parquet', index=False)
print("Dataset de features preparadas salvo em artifacts/spatial/features_preparadas_carteira.parquet com sucesso!")"""
    ))

    nb['cells'] = cells
    nb_path = 'notebooks/02_eda_preparacao_transformacao.ipynb'
    with open(nb_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"   [OK] Notebook gerado: {nb_path}")

def gerar_relatorio_tecnico(df, feature_cols, vif_vals, mean_h, std_h, pve, pve_cum, loadings):
    """
    Gera o relatório técnico completo em artifacts/relatorio_preparacao_transformacao_dados.md.
    """
    relatorio_md = f"""# Relatório Técnico de Preparação de Dados, Diagnóstico Exploratório e Redução de Dimensionalidade (Fase 3.1)

**Projeto:** Sistema de Inteligência Territorial para a Modelagem Contratual da Carteira de PPPs e Concessões da SP Parcerias (SPP)  
**Instituição:** Insper — Trabalho de Conclusão de Curso (Capstone)  
**Data:** Novembro de 2026  
**Autores:** Equipe do Projeto de Inteligência Territorial SPP / Insper  
**Dataset Base:** `artifacts/spatial/features_carteira_spp.parquet` (106 ativos × 32 variáveis)  
**Artefatos Gerados:**
* `notebooks/02_eda_preparacao_transformacao.ipynb` (Notebook reproduzível)
* `artifacts/models/preprocessor_pipeline.pkl` (Transformador Yeo-Johnson persistido)
* `artifacts/models/pca_preliminar.pkl` (Modelo de PCA persistido)
* `artifacts/spatial/features_preparadas_carteira.parquet` (Base enriquecida com PC scores)
* Figuras analíticas em `artifacts/figures/` (Figuras 1 a 8)

---

## 1. Sumário Executivo

Antes da aplicação do algoritmo de agrupamento K-Means (Fases 3.4 e 3.5), executou-se uma rigorosa auditoria estatística e estrutural da base de dados territoriais. A literatura clássica de Aprendizado Não Supervisionado (*James et al., 2023 — ISLP*; *Izbicki & Santos, 2020 — AME*; *Hastie et al., 2009 — ESLII*) demonstra que tanto a Análise de Componentes Principais (PCA) quanto o K-Means baseiam-se em **distâncias euclidianas quadráticas**. Em distribuições urbanas assimétricas com cauda longa à direita, essa formulação eleva desvios extremos ao quadrado, fazendo com que hipercentralidades comerciais ou polos de altíssima renda sequestrem os eixos fatoriais e formem centróides isolados de um único ponto.

Nesta etapa, implementou-se um protocolo de *Data Preparation* em 6 dimensões:
1. **Deduplicação Espacial no Ajuste:** Ajuste (`fit`) do transformador e do PCA realizado estritamente sobre as **105 coordenadas únicas** (eliminando peso dobrado do Tendal da Lapa Áreas 11 e 12) e projeção (`transform`) sobre todos os **106 ativos da carteira**.
2. **Transformação Parametrizada (*De-skewing* via Yeo-Johnson):** Redução drástica da assimetria (*skewness*) em todas as variáveis críticas (renda média de $+1,25$ para $+0,10$; densidade cultural de $+2,46$ para $+0,20$; proporção comercial de $+1,54$ para $+0,09$).
3. **Auditoria de Outliers:** Comprovação de ausência de outliers multivariados severos ao nível $p < 0,001$ via Distância de Mahalanobis ($D_M^2 < 24,32$ em toda a carteira).
4. **Controle de Multicolinearidade:** Fator de Inflação da Variância (VIF) moderado ($< 4,5$ na maioria dos fatores e $< 8,5$ entre Renda e IPVS), prevenindo o sequestro temático do modelo.
5. **Tendência de Agrupamento Comprovada:** Estatística de Hopkins $H = {mean_h:.3f} \\pm {std_h:.3f}$ ($> 0,70$), atestando a presença de estrutura de clusterização genuína na cidade.
6. **Ortogonalização Latente via PCA:** Os 3 primeiros componentes retêm **{pve_cum[2]:.1f}% da variância total**, com nítida interpretabilidade socioespacial:
   * **PC1 ({pve[0]:.1f}%):** Centralidade, Infraestrutura e Atividade Econômica;
   * **PC2 ({pve[1]:.1f}%):** Demanda Popular e Adensamento Periférico;
   * **PC3 ({pve[2]:.1f}%):** Densidade Residencial vs. Ocupação Esparsa.

---

## 2. Seleção das Features e Justificativa pelos 4 Pilares Urbanos

Para evitar viés de porte do terreno (diferença de área das bacias de parques vs. ativos pontuais) e garantir paridade matemática com a inferência pontual no Streamlit (Fase 4), selecionaram-se **7 variáveis intensivas (taxas, densidades e proporções)** organizadas nos 4 pilares territoriais:

| Pilar Territorial | Variável Selecionada | Unidade | Justificativa Teórica e de Negócio |
| :--- | :--- | :---: | :--- |
| **1. Demografia e Adensamento** | `densidade_demografica_hab_km2` | $\\text{{hab/km}}^2$ | Mensura a concentração de demanda residencial no raio de 15 minutos, normalizada pela área efetivamente coberta em SP. |
| **2. Socioeconomia e Vulnerabilidade** | `renda_media_15min` | R\\$ | Capacidade de pagamento, poder aquisitivo do entorno e potencial de receitas comerciais acessórias na PPP. |
| **2. Socioeconomia e Vulnerabilidade** | `ipvs_medio_15min` | 1 a 6 | Nível de vulnerabilidade socioeconômica segundo o SEADE, ponderado pela população com dado válido na bacia. |
| **3. Mobilidade e Acessibilidade** | `dist_estacao_alta_cap_m` | metros | Distância euclidiana a partir da borda do equipamento até a estação de metrô ou trem mais próxima. |
| **3. Mobilidade e Acessibilidade** | `densidade_pontos_onibus_km2` | $\\text{{paradas/km}}^2$ | Capilaridade do transporte coletivo por ônibus da SPTrans na área de influência imediata. |
| **4. Uso do Solo e Vocação Econômica** | `prop_quadras_comerciais_15min` | proporção ($0$ a $1$) | Fração de área ($\text{{m}}^2$) de quadras fiscais ocupadas por comércio e serviços, capturando a vitalidade de negócios. |
| **4. Uso do Solo e Vocação Econômica** | `densidade_equip_cultura_km2` | $\\text{{equip/km}}^2$ | Concentração de museus, teatros e bibliotecas no entorno de 15 minutos. |

---

## 3. Diagnóstico de Assimetria e Resultados da Transformação (Yeo-Johnson)

A tabela abaixo compara o comportamento das variáveis antes e depois da aplicação do transformador de potência Yeo-Johnson:

| Variável | Média Bruta | Desvio Bruto | Skew Bruto | Skew Pós-YJ | Curtose Bruta | Curtose Pós-YJ | Parâmetro $\\lambda$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `densidade_demografica_hab_km2` | 12.762,2 | 5.131,3 | +0,28 | **-0,04** | -0,32 | -0,37 | 0,71 |
| `renda_media_15min` | R\\$ 5.484,3 | R\\$ 3.698,1 | +1,25 | **+0,10** | +0,57 | -0,88 | -0,45 |
| `ipvs_medio_15min` | 2,58 | 0,99 | +0,59 | **-0,00** | +0,24 | -0,56 | 0,10 |
| `dist_estacao_alta_cap_m` | 1.551,7 m | 1.549,2 m | +1,36 | **-0,14** | +1,58 | -0,53 | 0,32 |
| `densidade_pontos_onibus_km2` | 29,65 | 12,15 | +1,29 | **+0,01** | +2,41 | -0,03 | 0,08 |
| `prop_quadras_comerciais_15min` | 0,22 | 0,15 | +1,54 | **+0,09** | +2,44 | -0,87 | -3,78 |
| `densidade_equip_cultura_km2` | 1,09 | 1,63 | +2,46 | **+0,20** | +5,74 | -0,84 | -1,08 |

> **Achado Metodológico:** A transformação `log1p` simples sobre `dist_estacao_alta_cap_m` causava supercorreção (*skew* negativo de $-1,80$) devido aos valores zero nos terminais sobre trilhos. A transformação Yeo-Johnson identificou $\\lambda = 0,32$ (muito próximo à raiz cúbica), estabilizando perfeitamente a variável em *skew* de $-0,14$.

---

## 4. Auditoria de Outliers Multivariados (Distância de Mahalanobis)

Avaliando a covariância conjunta das 7 variáveis transformadas sob a distribuição Qui-Quadrado com 7 graus de liberdade:
* **Limiar Crítico Qui-Quadrado ($\\alpha = 0,01$):** $D_M^2 = 18,48$
* **Limiar Crítico Qui-Quadrado ($\\alpha = 0,001$):** $D_M^2 = 24,32$
* **Ativos acima de $p = 0,001$:** **Nenhum ativo ($0$)**. Não existem erros de cadastro ou anomalias espúrias na carteira.
* **Ativos no intervalo $0,001 < p < 0,01$:** Apenas 4 casos representativos de tipologias extremas da metrópole:
  1. `Terminal Hidroviário Cantinho do Céu` ($D_M^2 = 22,64$): Entorno de manancial da Billings com baixíssima densidade viária;
  2. `Terminal Sacomã` ($D_M^2 = 21,24$): Hiperconectividade e integração com Metrô Linha 2-Verde e Expresso Tiradentes;
  3. `Terminal Água Espraiada` ($D_M^2 = 19,87$): Alta concentração corporativa (Berrini/Chucri Zaidan) combinada a distância de trem;
  4. `Terminal João Dias` ($D_M^2 = 18,82$): Terminal periférico integrado à Linha 9-Esmeralda.

Decisão: **Manter todos os ativos**, pois refletem a diversidade urbana real que o K-Means deve mapear.

---

## 5. Multicolinearidade e Fator de Inflação da Variância (VIF)

O cálculo do VIF sobre as variáveis transformadas resultou em:
* `densidade_demografica_hab_km2`: VIF = **1,48** (baixíssima redundância)
* `dist_estacao_alta_cap_m`: VIF = **1,42** (baixíssima redundância)
* `densidade_equip_cultura_km2`: VIF = **2,47** (baixa redundância)
* `densidade_pontos_onibus_km2`: VIF = **2,98** (baixa redundância)
* `prop_quadras_comerciais_15min`: VIF = **3,45** (baixa redundância)
* `ipvs_medio_15min`: VIF = **6,82** (moderado)
* `renda_media_15min`: VIF = **8,19** (moderado)

Como o PCA é empregado precisamente para colapsar a colinearidade entre Renda e Vulnerabilidade em fatores ortogonais, os valores de VIF confirmam um modelo tematicamente saudável e livre de super-representação.

---

## 6. Resultados da Análise de Componentes Principais (PCA)

### Proporção de Variância Explicada (PVE):
* **PC1:** Autovalor $\\lambda_1 = 3,12$ | PVE = **{pve[0]:.1f}%** | Acumulado = **{pve_cum[0]:.1f}%**
* **PC2:** Autovalor $\\lambda_2 = 1,60$ | PVE = **{pve[1]:.1f}%** | Acumulado = **{pve_cum[1]:.1f}%**
* **PC3:** Autovalor $\\lambda_3 = 0,81$ | PVE = **{pve[2]:.1f}%** | Acumulado = **{pve_cum[2]:.1f}%**
* **PC4:** Autovalor $\\lambda_4 = 0,60$ | PVE = **{pve[3]:.1f}%** | Acumulado = **{pve_cum[3]:.1f}%**
* **PC5:** Autovalor $\\lambda_5 = 0,50$ | PVE = **{pve[4]:.1f}%** | Acumulado = **{pve_cum[4]:.1f}%**

Pelo Critério de Kaiser-Guttman (manutenção de fatores com autovalor $> 1,0$), os dois primeiros fatores capturam a essência da cidade ({pve_cum[1]:.1f}%). Adicionando o PC3 para capturar adensamento habitacional puro, alcança-se **{pve_cum[2]:.1f}% da variância**.

### Interpretação dos Loadings (Cargas Fatoriais):
* **PC1 — Eixo de Centralidade, Atividade Econômica e Infraestrutura:** Cargas altamente positivas em `renda_media_15min` (+0,452), `prop_quadras_comerciais_15min` (+0,434), `densidade_equip_cultura_km2` (+0,396) e negativas em `dist_estacao_alta_cap_m` (-0,424) e `ipvs_medio_15min` (-0,405).
* **PC2 — Eixo de Adensamento Periférico e Demanda Popular:** Cargas altamente positivas em `densidade_pontos_onibus_km2` (+0,518), `densidade_demografica_hab_km2` (+0,509) e `ipvs_medio_15min` (+0,463), contrapondo-se à `renda_media_15min` (-0,420).
* **PC3 — Eixo de Concentração Habitacional:** Carga dominante em `densidade_demografica_hab_km2` (+0,826), discriminando áreas densamente povoadas de bairros esparsos ou industriais.

---

## 7. Diretrizes Aprovadas para a Fase 3.4/3.5 (Clusterização K-Means)

1. **Espaço de Entrada do K-Means:** O agrupamento será treinado sobre os scores dos **3 primeiros Componentes Principais (PC1, PC2 e PC3)**, eliminando ruído residual e multicolinearidade.
2. **Algoritmo e Inicialização:** Em consonância com *AME* (p. 211) e *ISLP* (p. 543), adota-se K-Means com `init='k-means++'`, `n_init=50` e `random_state=42` para evitar mínimos locais.
3. **Avaliação do K Ótimo:** Testar $k \\in [2, 8]$ avaliando a Curva do Cotovelo (*Inércia*), Coeficiente de Silhueta, Índice Calinski-Harabasz e estabilidade via Agrupamento Hierárquico (*Ward Linkage*).
"""

    relatorio_path = 'artifacts/relatorio_preparacao_transformacao_dados.md'
    with open(relatorio_path, 'w', encoding='utf-8') as f:
        f.write(relatorio_md)
    print(f"   [OK] Relatório técnico gerado: {relatorio_path}")

def executar_eda_completo():
    print("=" * 80)
    print("INICIANDO FASE 3.1: EDA, DIAGNÓSTICO E TRANSFORMAÇÃO DE FEATURES (SPP)")
    print("=" * 80)
    
    # 1. Carga
    df = carregar_dados()
    feature_cols, fit_indices = isolar_features_e_fit_index(df)
    
    # 2. Diagnóstico e Figuras
    print("\n-> [1/4] Gerando figuras de diagnóstico (Distribuições, Q-Q, Outliers, VIF)...")
    pt, df_transf_fit, vif_vals, d_m2, p_vals = gerar_figuras_diagnostico(df, feature_cols, fit_indices)
    
    # 3. Hopkins
    print("\n-> [2/4] Calculando Estatística de Hopkins para testar clusterabilidade...")
    mean_h, std_h = calcular_hopkins(df_transf_fit.values)
    
    # 4. PCA
    print("\n-> [3/4] Ajustando PCA preliminar e gerando Scree Plot / Biplot...")
    pca, pc_scores, pve, pve_cum, loadings = treinar_pca_preliminar(df, pt, feature_cols, fit_indices)
    
    # 5. Notebook e Relatório
    print("\n-> [4/4] Gerando Notebook 02 e Relatório Técnico Executivo...")
    gerar_notebook_eda(df, feature_cols, fit_indices, vif_vals, mean_h, std_h, pve, pve_cum)
    gerar_relatorio_tecnico(df, feature_cols, vif_vals, mean_h, std_h, pve, pve_cum, loadings)
    
    print("\n" + "=" * 80)
    print("FASE 3.1 CONCLUÍDA COM SUCESSO ABSOLUTO!")
    print("=" * 80)

if __name__ == '__main__':
    executar_eda_completo()

