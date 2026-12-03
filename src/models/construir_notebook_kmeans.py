# -*- coding: utf-8 -*-
"""
Script que gera e executa o Notebook 03 (Revisado P0–P3):
notebooks/03_clusterizacao_kmeans_cenarios.ipynb

Contém:
- Comparação K-Means (K=2..8): Inércia, Silhueta, Davies-Bouldin, Calinski-Harabasz e Bootstrap ARI
- Validação cruzada com Agrupamento Hierárquico (Ward) e Gaussian Mixture Models (GMM — soft clustering)
- Análise detalhada dos cenários K=4 (Campeão Estatístico) vs. K=5 (Granularidade Secundária)
- Validação Externa Post-Hoc com dados reais da carteira SPP (ppp_modali, valor m² IPTU 2026, investimento)
- Persistência dos modelos (kmeans_k4.pkl, kmeans_k5.pkl, gmm_k4.pkl) e dataset final (Produto 1)
"""

import os
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor


def construir_notebook_kmeans():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            r"""# Modelagem Não Supervisionada: Clusterização K-Means, GMM e Validação Externa (K=4 vs. K=5)

**Instituição:** Insper — Trabalho de Conclusão de Curso (Capstone)  
**Projeto:** Inteligência Territorial para Estruturação de Projetos — São Paulo Parcerias (SPP)  
**Notebook:** `notebooks/03_clusterizacao_kmeans_cenarios.ipynb`

---

## Contexto e Revisão Metodológica
Partimos do espaço ortogonal reduzido de **3 Componentes Principais** ($\text{PC}_1, \text{PC}_2, \text{PC}_3$), que retém **80,9% da variância total** das 7 variáveis territoriais cardinais e livres de endogeneidade (Censo 2022, IPVS 5–6 cardinal, GeoSampa com deduplicação de ônibus $<35\text{ m}$ e área construída comercial do **IPTU 2026**).

Neste notebook:
1. Avaliamos $k \in [2, 8]$ por métricas internas (Inércia, Silhueta, Davies-Bouldin, Calinski-Harabasz) e **estabilidade por Bootstrap ($B=80$, ARI)**;
2. Validamos a estrutura via **Agrupamento Hierárquico (Ward)** e **Gaussian Mixture Models (GMM)** para quantificar incerteza de fronteira (*soft clustering*);
3. Comparamos **$K = 4$ (campeão estatístico unânime)** e **$K = 5$ (cenário secundário)**;
4. Executamos **validação externa (*post-hoc*)** cruzando os clusters territoriais com as modalidades contratuais reais (`ppp_modali`) e o valor venal do $\text{m}^2$ de terreno (**IPTU 2026**), que não entraram no treino."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import os, sys, json
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
sys.path.insert(0, os.path.abspath('..'))
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import ConvexHull
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster, cophenet
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score,
    davies_bouldin_score, adjusted_rand_score
)
from sklearn.preprocessing import StandardScaler

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
pd.set_option('display.max_columns', 40)
pd.set_option('display.max_rows', 120)
pd.set_option('display.float_format', lambda x: '%.2f' % x)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Carga da Matriz Reduzida ($\text{PC}_1, \text{PC}_2, \text{PC}_3$) e Deduplicação Espacial no `fit`

Ajustamos os modelos sobre as **105 coordenadas únicas** (removendo peso duplicado de ativos co-localizados no mesmo ponto) e aplicamos `.predict()` nos **106 ativos da carteira**. Os PCs são mantidos na escala natural de variância (sem `whiten=True`), de modo que $\text{PC}_1$ (47,6% da variância) tem peso proporcionalmente maior que $\text{PC}_3$ (13,3%) na distância euclidiana quadrática."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """df = pd.read_parquet('../artifacts/spatial/features_preparadas_carteira.parquet')
mask_fit = ~df.duplicated(subset=['coord_x_utm23s', 'coord_y_utm23s'], keep='first')
fit_indices = df[mask_fit].index

pc_cols = ['pca_dim_1', 'pca_dim_2', 'pca_dim_3']
X_fit = df.loc[fit_indices, pc_cols].values
X_all = df[pc_cols].values
print(f"Fit: {X_fit.shape[0]} coordenadas únicas × {X_fit.shape[1]} PCs | Predict: {X_all.shape[0]} ativos.")"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Seleção do Número de Clusters ($k=2..8$) e Estabilidade por Bootstrap"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """rng = np.random.default_rng(42)
metricas = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, init='k-means++', n_init=50, random_state=42).fit(X_fit)
    lbl = km.labels_
    aris = []
    for b in range(50):
        idx = rng.choice(len(X_fit), size=len(X_fit), replace=True)
        km_b = KMeans(n_clusters=k, init='k-means++', n_init=5, random_state=b).fit(X_fit[idx])
        aris.append(adjusted_rand_score(lbl, km_b.predict(X_fit)))
    metricas.append({
        'k': k,
        'Inércia (WCSS)': km.inertia_,
        'Silhueta': silhouette_score(X_fit, lbl),
        'Davies-Bouldin': davies_bouldin_score(X_fit, lbl),
        'Calinski-Harabasz': calinski_harabasz_score(X_fit, lbl),
        'Bootstrap ARI (B=80)': float(np.mean(aris)),
    })

tabela_k = pd.DataFrame(metricas)
tabela_k['Queda Inércia (%)'] = (-tabela_k['Inércia (WCSS)'].diff() / tabela_k['Inércia (WCSS)'].shift(1) * 100)
tabela_k.round(3)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(16, 5))
axes[0].plot(tabela_k['k'], tabela_k['Inércia (WCSS)'], marker='o', linewidth=2.5, color='#1f77b4', markersize=8)
axes[0].axvline(4, color='orange', linestyle='--', label='Ótimo Estatístico (k=4)')
axes[0].axvline(5, color='green', linestyle=':', label='Cenário Secundário (k=5)')
axes[0].set_title('Curva do Cotovelo (Inércia WCSS)', fontsize=12, fontweight='bold')
axes[0].set_xlabel('k'); axes[0].set_ylabel('WCSS'); axes[0].legend(); axes[0].grid(True)

axes[1].plot(tabela_k['k'], tabela_k['Silhueta'], marker='s', linewidth=2.5, color='#d62728', markersize=8, label='Silhueta Média')
axes[1].plot(tabela_k['k'], tabela_k['Bootstrap ARI (B=80)'], marker='^', linewidth=2.0, color='#2ca02c', linestyle='--', label='Bootstrap ARI (Estabilidade)')
axes[1].axvline(4, color='orange', linestyle='--', label='Máximo Conjunto em k=4')
axes[1].set_title('Silhueta e Estabilidade Bootstrap vs. k', fontsize=12, fontweight='bold')
axes[1].set_xlabel('k'); axes[1].set_ylabel('Score'); axes[1].legend(); axes[1].grid(True)
plt.tight_layout()
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Validação Cruzada: Hierárquico (Ward) e Soft Clustering (GMM)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """Z_link = linkage(X_fit, method='ward')
coph_r, _ = cophenet(Z_link, pdist(X_fit))
print(f"Correlação Cofenética (Ward): {coph_r:.3f}")

comp_alt = []
for k in [3, 4, 5, 6]:
    km_lbl = KMeans(n_clusters=k, init='k-means++', n_init=50, random_state=42).fit_predict(X_fit)
    w_lbl = fcluster(Z_link, t=k, criterion='maxclust')
    gmm = GaussianMixture(n_components=k, covariance_type='full', n_init=30, random_state=42).fit(X_fit)
    g_probs = gmm.predict_proba(X_fit)
    comp_alt.append({
        'k': k,
        'Ward ARI vs K-Means': adjusted_rand_score(km_lbl, w_lbl),
        'GMM BIC': gmm.bic(X_fit),
        'GMM Prob. Máx Média': g_probs.max(axis=1).mean(),
        'GMM Ativos Fronteira (p<0.70) %': (g_probs.max(axis=1) < 0.70).mean() * 100
    })
pd.DataFrame(comp_alt).round(3)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. Ajuste dos Modelos Finais ($K=4$, $K=5$ e GMM $K=4$) e Matriz de Transição"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """km4 = KMeans(n_clusters=4, init='k-means++', n_init=50, random_state=42).fit(X_fit)
df['cluster_k4'] = km4.predict(X_all)

km5 = KMeans(n_clusters=5, init='k-means++', n_init=50, random_state=42).fit(X_fit)
df['cluster_k5'] = km5.predict(X_all)

from src.models.clustering import nomear_clusters, treinar_gmm_parcimonioso
gmm4 = treinar_gmm_parcimonioso(X_fit)  # V5: GMM tied K=4 (menor BIC em K=4)
gmm4_probs = gmm4.predict_proba(X_all)
df['cluster_gmm4'] = gmm4.predict(X_all)
df['gmm4_prob_max'] = gmm4_probs.max(axis=1).round(4)
df['gmm4_is_fronteira'] = df['gmm4_prob_max'] < 0.70

# Batismo semântico centralizado (src/models/clustering.py)
df['nome_k4'] = df['cluster_k4'].map(nomear_clusters(df, df['cluster_k4'], 4))
df['nome_k5'] = df['cluster_k5'].map(nomear_clusters(df, df['cluster_k5'], 5))

pd.crosstab(df['nome_k4'], df['nome_k5'], margins=True, margins_name='Total')"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 5. Perfis Médios Territoriais e Validação Externa (*Post-Hoc*)

Abaixo cruzamos os clusters (gerados apenas por variáveis territoriais) com variáveis **externas ao treino**:
* **Valor venal do $\text{m}^2$ de terreno (IPTU 2026)** — validação imobiliária;
* **Modalidade contratual real da SPP (`ppp_modali`)** — validação de negócio."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def resumir_cenario(col_nome):
    return df.groupby(col_nome).agg(
        n_ativos=('id_ativo', 'count'),
        renda_rs=('renda_media_15min', 'mean'),
        valor_m2_iptu=('valor_m2_terreno_iptu_15min', 'mean'),
        vuln_ipvs56_pct=('prop_pop_alta_vulnerabilidade_15min', lambda s: s.mean() * 100),
        com_iptu_pct=('prop_area_con_comercial_iptu_15min', lambda s: s.mean() * 100),
        dist_trilhos_m=('dist_estacao_alta_cap_m', 'mean'),
        onibus_km2=('densidade_pontos_onibus_km2', 'mean'),
        dens_hab_km2=('densidade_demografica_hab_km2', 'mean'),
        pct_concessao_comum=('ppp_modali', lambda s: s.astype(str).str.contains('Comum', case=False).mean() * 100),
        pct_ppp=('ppp_modali', lambda s: s.astype(str).str.contains('PPP', case=False).mean() * 100),
    ).round(1)

print("=== CENÁRIO A: K = 4 CLUSTERS (CAMPEÃO ESTATÍSTICO) ===")
display(resumir_cenario('nome_k4'))

print("\\n=== CENÁRIO B: K = 5 CLUSTERS (GRANULARIDADE SECUNDÁRIA) ===")
display(resumir_cenario('nome_k5'))

print("\\n=== VALIDAÇÃO EXTERNA: CLUSTERS K=4 × MODALIDADE CONTRATUAL REAL ===")
display(pd.crosstab(df['nome_k4'], df['ppp_modali'].fillna('Não Informado'), margins=True))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 6. Persistência dos Modelos e Exportação do Produto 1"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """joblib.dump(km4, '../artifacts/models/kmeans_k4.pkl')
joblib.dump(km5, '../artifacts/models/kmeans_k5.pkl')
joblib.dump(gmm4, '../artifacts/models/gmm_k4.pkl')

cols_export = [
    'id_ativo', 'ppp', 'Parceria', 'ppp_modali',
    'cluster_k4', 'nome_k4', 'cluster_k5', 'nome_k5',
    'cluster_gmm4', 'gmm4_prob_max', 'gmm4_is_fronteira',
    'ood_mahalanobis_d2', 'ood_status',
    'pca_dim_1', 'pca_dim_2', 'pca_dim_3',
    'renda_media_15min', 'valor_m2_terreno_iptu_15min',
    'prop_pop_alta_vulnerabilidade_15min', 'ipvs_medio_15min',
    'prop_area_con_comercial_iptu_15min', 'dist_estacao_alta_cap_m',
    'densidade_pontos_onibus_km2', 'densidade_demografica_hab_km2',
    'densidade_equip_cultura_km2', 'populacao_15min'
]
df_export = df[cols_export].copy()
df_export.to_parquet('../artifacts/spatial/features_clusterizadas_spp.parquet', index=False)
df_export.to_csv('../artifacts/spatial/features_clusterizadas_spp.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')
print(f"[OK] Modelos salvos (kmeans_k4, kmeans_k5, gmm_k4) e Produto 1 exportado ({len(df_export)} linhas × {df_export.shape[1]} colunas).")"""
        )
    )

    nb["cells"] = cells
    nb_path = "notebooks/03_clusterizacao_kmeans_cenarios.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"-> [1/2] Notebook montado: {nb_path}")

    print("-> [2/2] Executando todas as células via ExecutePreprocessor...")
    ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
    with open(nb_path, "r", encoding="utf-8") as f:
        nb_read = nbf.read(f, as_version=4)
    ep.preprocess(nb_read, {"metadata": {"path": "notebooks/"}})
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb_read, f)
    print(f"   [OK] Notebook 03 executado e salvo: {nb_path}")


if __name__ == "__main__":
    construir_notebook_kmeans()
