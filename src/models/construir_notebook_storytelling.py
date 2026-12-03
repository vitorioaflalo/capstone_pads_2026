# -*- coding: utf-8 -*-
"""
Script que gera e executa o Notebook de Diagnóstico do PCA (Revisado P0–P3):
notebooks/02_diagnostico_pca_storytelling.ipynb
"""

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor


def construir_notebook():
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            """# Diagnóstico Territorial da Carteira SPP via PCA (Versão Revisada)

**Instituição:** Insper — Trabalho de Conclusão de Curso (Capstone)  
**Parceiro:** São Paulo Parcerias (SPP)  
**Escopo:** Diagnóstico do espaço latente de 3 Componentes Principais (**80,9% da variância**) sobre as 7 variáveis cardinais e livres de endogeneidade (Censo 2022, IPVS 5–6 cardinal, GeoSampa com deduplicação de ônibus $<35\text{ m}$ e área construída comercial do **IPTU 2026**)."""
        ),
        nbf.v4.new_code_cell(
            """import os, sys
sys.path.insert(0, os.path.abspath('..'))
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.outliers_influence import variance_inflation_factor
from src.models.transformers import calcular_hopkins_corrigido

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
pd.set_option('display.max_columns', 35)
pd.set_option('display.float_format', lambda x: '%.2f' % x)"""
        ),
        nbf.v4.new_markdown_cell(
            """## 1. Carga da Base, Transformação por Domínio, VIF e Hopkins Corrigido"""
        ),
        nbf.v4.new_code_cell(
            """df = pd.read_parquet('../artifacts/spatial/features_preparadas_carteira.parquet')
pipe = joblib.load('../artifacts/models/preprocessor_pipeline.pkl')
pca = joblib.load('../artifacts/models/pca_preliminar.pkl')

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
X_tr = pipe.transform(df.loc[fit_indices, feature_cols].values)
Z_fit = pca.transform(X_tr)

h_mean, h_std = calcular_hopkins_corrigido(Z_fit[:, :3], n_iter=200, seed=42)
print(f"Hopkins Corrigido (PCA 3D, potência d=3, B=200): H = {h_mean:.3f} +/- {h_std:.3f}")

pd.DataFrame({
    'Variável': feature_cols,
    'VIF': [variance_inflation_factor(X_tr, i) for i in range(len(feature_cols))],
    'Loading PC1': pca.components_[0],
    'Loading PC2': pca.components_[1],
    'Loading PC3': pca.components_[2],
}).round(3)"""
        ),
        nbf.v4.new_markdown_cell(
            """## 2. Biplot 2D (PC1 vs. PC2) e Radiografia dos 4 Quadrantes"""
        ),
        nbf.v4.new_code_cell(
            """pve = pca.explained_variance_ratio_ * 100
plt.figure(figsize=(13, 8))
ax = plt.gca()
sc = ax.scatter(df['pca_dim_1'], df['pca_dim_2'], c=df['prop_pop_alta_vulnerabilidade_15min']*100,
                cmap='viridis', edgecolor='k', s=75, alpha=0.85)
plt.colorbar(sc, ax=ax, label='População em Alta Vulnerabilidade IPVS 5–6 (%)')

labels = ['Dens. Demog.', 'Renda', 'IPVS 5–6', 'Dist. Trilhos', 'Ônibus', 'Comércio IPTU', 'Cultura']
for i in range(len(feature_cols)):
    dx, dy = pca.components_[0, i]*3.5, pca.components_[1, i]*3.5
    ax.arrow(0, 0, dx, dy, color='#d62728', alpha=0.9, width=0.03, head_width=0.15, length_includes_head=True)
    ax.text(dx*1.12, dy*1.12, labels[i], color='#990000', fontsize=10, fontweight='bold', ha='center', va='center')

ax.axhline(0, color='gray', linestyle='--'); ax.axvline(0, color='gray', linestyle='--')
ax.set_xlabel(f'PC1 ({pve[0]:.1f}%)'); ax.set_ylabel(f'PC2 ({pve[1]:.1f}%)')
ax.set_title('Biplot PCA: Espaço Latente Territorial (7 Features Revisadas)')
plt.tight_layout(); plt.show()

def definir_quadrante(r):
    if r['pca_dim_1'] >= 0 and r['pca_dim_2'] >= 0: return 'Q1 (Nordeste): Centralidade Densa'
    if r['pca_dim_1'] >= 0 and r['pca_dim_2'] < 0: return 'Q4 (Sudeste): Alta Renda / Menor Densidade'
    if r['pca_dim_1'] < 0 and r['pca_dim_2'] >= 0: return 'Q2 (Noroeste): Periferia Densa'
    return 'Q3 (Sudoeste): Extremo Desconectado / Esparso'

df['quadrante'] = df.apply(definir_quadrante, axis=1)
df.groupby('quadrante').agg(
    qtd_ativos=('id_ativo', 'count'),
    renda_rs=('renda_media_15min', 'mean'),
    valor_m2_iptu=('valor_m2_terreno_iptu_15min', 'mean'),
    vuln_56_pct=('prop_pop_alta_vulnerabilidade_15min', lambda s: s.mean()*100),
    com_iptu_pct=('prop_area_con_comercial_iptu_15min', lambda s: s.mean()*100),
    dist_trilhos_m=('dist_estacao_alta_cap_m', 'mean'),
    dens_hab_km2=('densidade_demografica_hab_km2', 'mean')
).round(1)"""
        ),
    ]

    nb["cells"] = cells
    nb_path = "notebooks/02_diagnostico_pca_storytelling.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    ep = ExecutePreprocessor(timeout=300, kernel_name="python3")
    with open(nb_path, "r", encoding="utf-8") as f:
        nb_read = nbf.read(f, as_version=4)
    ep.preprocess(nb_read, {"metadata": {"path": "notebooks/"}})
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb_read, f)
    print(f"[OK] Notebook storytelling executado e salvo: {nb_path}")


if __name__ == "__main__":
    construir_notebook()
