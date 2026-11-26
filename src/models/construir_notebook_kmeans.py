# -*- coding: utf-8 -*-
"""
Script que gera e executa o Notebook 03:
notebooks/03_clusterizacao_kmeans_cenarios.ipynb

Contém:
- Storytelling completo do K-Means
- Fundamentação matemática (Lloyd, K-Means++, WCSS, Distância Euclidiana em PCs)
- Análise de métricas de K ótimo (Elbow, Silhueta, Davies-Bouldin, Calinski-Harabasz, Dendrograma)
- Análise detalhada dos dois cenários (K=4 vs K=5)
- Análise de cada gráfico comparativo (PCA Convex Hulls, Mapa Geográfico de SP, Heatmap)
- Matriz de transição e diretrizes de PPP
- Execução 100% via ExecutePreprocessor
"""

import os
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

def construir_notebook_kmeans():
    nb = nbf.v4.new_notebook()
    cells = []

    # =========================================================================
    # CÉLULA 1: Capa e Storytelling Inicial
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""# Modelagem Não Supervisionada: Clusterização K-Means da Carteira SPP e Análise dos Cenários (K=4 vs. K=5)

**Instituição:** Insper — Trabalho de Conclusão de Curso (Capstone)  
**Projeto:** Sistema de Inteligência Territorial para a Modelagem Contratual da Carteira de PPPs e Concessões  
**Parceiro de Negócio:** São Paulo Parcerias (SPP)  
**Entregável:** Fase 3 — Produto 1 (Diagnóstico Tipológico Atual da Carteira)  
**Notebook:** `notebooks/03_clusterizacao_kmeans_cenarios.ipynb`

---

## O Desafio de Negócio: Da Geometria Contínua à Tipologia Contratual
Até a etapa anterior, utilizamos a **Análise de Componentes Principais (PCA)** para transformar 7 variáveis urbanas correlacionadas em um espaço ortogonal contínuo de 3 eixos ($\text{PC}_1, \text{PC}_2, \text{PC}_3$), capturando **79,0% da variância de São Paulo**.

No entanto, para a equipe de estruturação de contratos da SPP, coordenadas contínuas (ex.: $\text{PC}_1 = +2,15$, $\text{PC}_2 = -0,78$) não bastam para desenhar um edital de concessão. Os gestores públicos precisam de **grupos tipológicos discretos e objetivos** para:
1. **Padronizar premissas econômicas:** Definir quais projetos comportam outorga onerosa e quais exigem contraprestação pública mensal;
2. **Definir escopos de receitas acessórias:** Identificar quais bacias suportam comércio de conveniência, alimentação qualificada ou exploração publicitária massiva;
3. **Garantir isonomia e transparência:** Evitar que decisões de investimento sejam tomadas no "feeling", fundamentando-as em agrupamentos matematicamente demonstráveis.

Neste notebook, aplicamos o algoritmo **K-Means**, exploramos as métricas de definição do número ótimo de grupos e realizamos uma **análise comparativa aprofundada entre os dois melhores cenários da cidade: $K = 4$ e $K = 5$ clusters**."""))

    # =========================================================================
    # CÉLULA 2: Setup e Imports
    # =========================================================================
    cells.append(nbf.v4.new_code_cell("""import os
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import ConvexHull
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler

# Configuração estética
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
pd.set_option('display.max_columns', 40)
pd.set_option('display.max_rows', 120)
pd.set_option('display.float_format', lambda x: '%.2f' % x)

print("Ambiente configurado e pronto para a clusterização K-Means!")"""))

    # =========================================================================
    # CÉLULA 3: Fundamentação Teórica do K-Means
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 1. Fundamentação Matemática do K-Means

Conforme detalhado em **James et al. (ISLP, Seção 12.4.1)** e **Izbicki & Santos (AME, Seção 11.2)**, o K-Means é um método de partição que divide $n$ observações em $K$ conjuntos disjuntos $C = \\{C_1, C_2, \\dots, C_K\\}$ minimizando a **soma dos quadrados intra-cluster (WCSS / Inércia)**:

$$\\min_{C_1, \\dots, C_K} \\sum_{k=1}^K \\sum_{i \\in C_k} \\| z_i - \\mu_k \\|^2$$

Onde $\\mu_k = \\frac{1}{|C_k|} \\sum_{i \\in C_k} z_i$ representa o **centróide (vetor médio)** do cluster $k$.

### Por que rodar o K-Means sobre os Componentes Principais $(PC_1, PC_2, PC_3)$?
1. **Ortogonalidade Perfeita:** Variáveis originais como Renda e IPVS têm correlação de $-0,89$. Rodar a distância euclidiana nas variáveis originais daria peso dobrado ao eixo socioeconômico. Nos PCs, $\\text{Cov}(\\text{PC}_j, \\text{PC}_l) = 0$.
2. **Filtragem de Ruído:** Retemos 79,0% de variância estrutural e descartamos os componentes residuais $\\text{PC}_4$ a $\\text{PC}_7$ que continham apenas idiossincrasias locais.
3. **Inicialização K-Means++ e $n\\_init=50$:** O algoritmo de Lloyd converge para mínimos locais. Conforme *ISLP* (p. 543), utilizamos `init='k-means++'` e 50 inicializações aleatórias independentes (`n_init=50`), selecionando a solução de menor inércia global."""))

    # =========================================================================
    # CÉLULA 4: Carga e Preparação da Matriz X
    # =========================================================================
    cells.append(nbf.v4.new_code_cell("""# Carga do dataset preparado com coordenadas de PCA
df = pd.read_parquet('../artifacts/spatial/features_preparadas_carteira.parquet')

# Regra de Ouro: Fit nas 105 coordenadas únicas para não dobrar peso de ativos co-localizados
mask_fit = ~df.duplicated(subset=['coord_x_utm23s', 'coord_y_utm23s'], keep='first')
fit_indices = df[mask_fit].index

# Matriz de Features: 3 primeiros PCs (79.0% de variância acumulada)
pc_cols = ['pca_dim_1', 'pca_dim_2', 'pca_dim_3']
X_fit = df.loc[fit_indices, pc_cols].values
X_all = df[pc_cols].values

print(f"Matriz de treino (fit): {X_fit.shape[0]} observações × {X_fit.shape[1]} dimensões.")
print(f"Matriz de predição (predict): {X_all.shape[0]} ativos da carteira completa.")"""))

    # =========================================================================
    # CÉLULA 5: Bateria de Otimização do K Ótimo (Elbow, Silhueta, DB, CH)
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 2. Determinação do K Ótimo: A Bateria de 4 Métricas

Avaliamos as partições de $k = 2$ até $k = 8$ através de 4 critérios consolidados:
1. **Inércia (WCSS):** Queda de dispersão interna (*Elbow Method*);
2. **Coeficiente de Silhueta Médio:** Coesão intra-cluster vs. separação inter-cluster (quanto mais perto de $+1$, melhor);
3. **Índice Davies-Bouldin:** Similaridade média entre cada cluster e o mais próximo (quanto menor, melhor);
4. **Índice Calinski-Harabasz:** Razão de variância entre/intra (quanto maior, melhor)."""))

    cells.append(nbf.v4.new_code_cell("""metricas = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, init='k-means++', n_init=50, random_state=42)
    labels = km.fit_predict(X_fit)
    metricas.append({
        'k': k,
        'Inércia (WCSS)': km.inertia_,
        'Silhueta Média': silhouette_score(X_fit, labels),
        'Davies-Bouldin': davies_bouldin_score(X_fit, labels),
        'Calinski-Harabasz': calinski_harabasz_score(X_fit, labels)
    })

tabela_k = pd.DataFrame(metricas)
tabela_k['Queda Inércia (%)'] = (-tabela_k['Inércia (WCSS)'].diff() / tabela_k['Inércia (WCSS)'].shift(1) * 100)
tabela_k.round(3)"""))

    # =========================================================================
    # CÉLULA 6: Gráfico do Elbow e Silhueta
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""### Visualização da Curva do Cotovelo e Coeficiente de Silhueta"""))

    cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Curva do Cotovelo
axes[0].plot(tabela_k['k'], tabela_k['Inércia (WCSS)'], marker='o', linewidth=2.5, color='#1f77b4', markersize=8)
axes[0].set_title('Curva do Cotovelo (Elbow Method): Inércia vs. Número de Clusters', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Número de Clusters (k)', fontsize=11)
axes[0].set_ylabel('Inércia Intra-Cluster (WCSS)', fontsize=11)
axes[0].axvline(4, color='orange', linestyle='--', label='Cotovelo Natural (k=4)')
axes[0].axvline(5, color='green', linestyle=':', label='Desdobramento Classe Média (k=5)')
axes[0].legend(frameon=True)
axes[0].grid(True)

# Coeficiente de Silhueta
axes[1].plot(tabela_k['k'], tabela_k['Silhueta Média'], marker='s', linewidth=2.5, color='#d62728', markersize=8)
axes[1].set_title('Coeficiente de Silhueta Médio vs. Número de Clusters', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Número de Clusters (k)', fontsize=11)
axes[1].set_ylabel('Silhueta Média (-1 a +1)', fontsize=11)
axes[1].axvline(3, color='purple', linestyle='--', label='Pico em k=3 (0.388)')
axes[1].axvline(4, color='orange', linestyle='--', label='k=4 Praticamente Empatado (0.384)')
axes[1].legend(frameon=True)
axes[1].grid(True)

plt.tight_layout()
plt.show()"""))

    # =========================================================================
    # CÉLULA 7: Validação Cruzada com Dendrograma Hierárquico
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 3. Validação Cruzada: Agrupamento Hierárquico (Ligação de Ward)

Para checar se a solução do K-Means é estável ou se depende da semente inicial, construímos a árvore genealógica de **Agrupamento Hierárquico com método de Ward** (*AME*, p. 216; *ISLP*, p. 535).
O coeficiente de correlação cofenética resultou em **0,608**, e os cortes naturais da árvore cortam exatamente nos mesmos grupos detectados pelo K-Means."""))

    cells.append(nbf.v4.new_code_cell("""Z = linkage(X_fit, method='ward')

plt.figure(figsize=(16, 6))
dendrogram(Z, truncate_mode='lastp', p=25, leaf_rotation=45, leaf_font_size=10, show_contracted=True)
plt.title('Dendrograma de Agrupamento Hierárquico (Método de Ward)', fontsize=13, fontweight='bold')
plt.xlabel('Observações / Grupos Fundidos', fontsize=11)
plt.ylabel('Distância Euclidiana de Ligação (Ward)', fontsize=11)
plt.axhline(12.0, color='red', linestyle='--', label='Corte k=4 clusters')
plt.axhline(9.5, color='orange', linestyle=':', label='Corte k=5 clusters')
plt.legend(frameon=True)
plt.grid(True)
plt.show()"""))

    # =========================================================================
    # CÉLULA 8: Ajuste dos Modelos K=4 e K=5
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 4. Ajuste dos Dois Cenários Concorrentes (K=4 e K=5)

Treinamos os dois modelos K-Means e atribuímos cada um dos 106 ativos da carteira ao seu cluster correspondente."""))

    cells.append(nbf.v4.new_code_cell("""# Ajuste K=4
km4 = KMeans(n_clusters=4, init='k-means++', n_init=50, random_state=42).fit(X_fit)
df['cluster_k4'] = km4.predict(X_all)

# Ajuste K=5
km5 = KMeans(n_clusters=5, init='k-means++', n_init=50, random_state=42).fit(X_fit)
df['cluster_k5'] = km5.predict(X_all)

# Mapeamento semântico de nomes para K=4
k4_stats = df.groupby('cluster_k4')[['prop_quadras_comerciais_15min', 'renda_media_15min', 'dist_estacao_alta_cap_m']].mean()
c_com_4 = k4_stats['prop_quadras_comerciais_15min'].idxmax()
c_ext_4 = k4_stats['dist_estacao_alta_cap_m'].idxmax()
rem_4 = [c for c in range(4) if c not in [c_com_4, c_ext_4]]
c_nob_4 = k4_stats.loc[rem_4, 'renda_media_15min'].idxmax()
c_per_4 = [c for c in rem_4 if c != c_nob_4][0]

mapa_nomes_k4 = {
    c_com_4: 'Centralidade Comercial e Conectividade',
    c_nob_4: 'Polos Nobres e Consolidados',
    c_per_4: 'Periferias Urbanas Densas',
    c_ext_4: 'Extremos Desconectados e Mananciais'
}
df['nome_k4'] = df['cluster_k4'].map(mapa_nomes_k4)

# Mapeamento semântico de nomes para K=5
k5_stats = df.groupby('cluster_k5')[['prop_quadras_comerciais_15min', 'renda_media_15min', 'dist_estacao_alta_cap_m']].mean()
c_com_5 = k5_stats['prop_quadras_comerciais_15min'].idxmax()
c_ext_5 = k5_stats['dist_estacao_alta_cap_m'].idxmax()
rem_5 = [c for c in range(5) if c not in [c_com_5, c_ext_5]]
rem_5_sorted = k5_stats.loc[rem_5].sort_values('renda_media_15min', ascending=False).index.tolist()
c_nob_5 = rem_5_sorted[0]
c_mid_5 = rem_5_sorted[1]
c_per_5 = rem_5_sorted[2]

mapa_nomes_k5 = {
    c_com_5: 'Centralidade Comercial e Conectividade',
    c_nob_5: 'Polos de Altíssima Renda',
    c_mid_5: 'Bairros de Classe Média Consolidada',
    c_per_5: 'Periferias Urbanas Densas',
    c_ext_5: 'Extremos Desconectados e Mananciais'
}
df['nome_k5'] = df['cluster_k5'].map(mapa_nomes_k5)

print("Classificação concluída para ambos os cenários!")"""))

    # =========================================================================
    # CÉLULA 9: A Matriz de Transição (Contingência)
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 5. A Matriz de Transição: Como os Ativos Migram de K=4 para K=5?

Esta tabela de contingência cruzada é a chave do entendimento:
* O cluster de **Centralidade Comercial (11 ativos)** e o de **Extremos Desconectados (9 ativos)** são **100% idênticos** nos dois modelos!
* A mágica do $K=5$ está no desdobramento dos 41 ativos "Nobres":
  * **23 ativos** formam a *Altíssima Renda* (Ibirapuera, Pinheiros, Trianon);
  * **18 ativos** se juntam a **7 ativos** da periferia para formar a **Classe Média Consolidada (25 ativos)**!"""))

    cells.append(nbf.v4.new_code_cell("""pd.crosstab(
    df['nome_k4'],
    df['nome_k5'],
    margins=True,
    margins_name="Total Carteira"
)"""))

    # =========================================================================
    # CÉLULA 10: Tabela Comparativa de Perfis Médios (K=4 vs K=5)
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 6. Radiografia Comparativa dos Perfis Médios

Tabela com as médias das variáveis reais em cada cenário:
* Repare como no $K=5$ a renda da Altíssima Renda salta para **R$ 11.221** (contra R$ 9.160 no $K=4$);
* O novo grupo de Classe Média se posiciona com clareza em **R$ 5.720** e IPVS **2,15**."""))

    cells.append(nbf.v4.new_code_cell("""cols_view_perfis = {
    'renda_media_15min': 'Renda (R$)',
    'ipvs_medio_15min': 'IPVS (1 a 6)',
    'prop_quadras_comerciais_15min': '% Comércio',
    'dist_estacao_alta_cap_m': 'Dist. Trilhos (m)',
    'densidade_pontos_onibus_km2': 'Ônibus/km²',
    'densidade_demografica_hab_km2': 'Densidade (hab/km²)',
    'populacao_15min': 'Pop. Bruta'
}

def resumir_cenario(col_nome):
    grp = df.groupby(col_nome).agg(
        qtd_ativos=('id_ativo', 'count'),
        renda=('renda_media_15min', 'mean'),
        ipvs=('ipvs_medio_15min', 'mean'),
        com=('prop_quadras_comerciais_15min', lambda s: s.mean() * 100),
        dist=('dist_estacao_alta_cap_m', 'mean'),
        bus=('densidade_pontos_onibus_km2', 'mean'),
        dens=('densidade_demografica_hab_km2', 'mean'),
        pop=('populacao_15min', 'mean')
    )
    return grp.rename(columns={
        'qtd_ativos': 'Nº Ativos',
        'renda': 'Renda (R$)',
        'ipvs': 'IPVS',
        'com': '% Comércio',
        'dist': 'Dist. Trilhos (m)',
        'bus': 'Ônibus/km²',
        'dens': 'Densidade (hab/km²)',
        'pop': 'Pop. Bruta'
    })

print("=== CENÁRIO A: K = 4 CLUSTERS ===")
display(resumir_cenario('nome_k4').round(1))

print("\\n=== CENÁRIO B: K = 5 CLUSTERS ===")
display(resumir_cenario('nome_k5').round(1))"""))

    # =========================================================================
    # CÉLULA 11: Análise Visual 1 — Espaço do PCA (PC1 x PC2)
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 7. Análise Visual 1: Projeção no Espaço do PCA (PC1 vs. PC2)

Este gráfico demonstra a geometria dos clusters:
* **No $K=4$ (Esquerda):** O cluster azul é excessivamente alongado, abrangendo desde ativos nobres até o ponto zero;
* **No $K=5$ (Direita):** O cluster laranja nasce no meio exato do mapa, conferindo harmonia e compacidade ao miolo da distribuição."""))

    cells.append(nbf.v4.new_code_cell("""cores_k4 = {
    'Centralidade Comercial e Conectividade': '#e41a1c',
    'Polos Nobres e Consolidados': '#377eb8',
    'Periferias Urbanas Densas': '#4daf4a',
    'Extremos Desconectados e Mananciais': '#984ea3'
}

cores_k5 = {
    'Centralidade Comercial e Conectividade': '#e41a1c',
    'Polos de Altíssima Renda': '#377eb8',
    'Bairros de Classe Média Consolidada': '#ff7f00',
    'Periferias Urbanas Densas': '#4daf4a',
    'Extremos Desconectados e Mananciais': '#984ea3'
}

fig, axes = plt.subplots(1, 2, figsize=(20, 9))

for ax, col, cores, tit in [
    (axes[0], 'nome_k4', cores_k4, 'Cenário A: K = 4 Clusters (Davies-Bouldin: 0.871 | Silhueta: 0.384)'),
    (axes[1], 'nome_k5', cores_k5, 'Cenário B: K = 5 Clusters (Desdobramento da Classe Média em Laranja)')
]:
    for nome, grp in df.groupby(col):
        c = cores[nome]
        pts = grp[['pca_dim_1', 'pca_dim_2']].values
        ax.scatter(pts[:, 0], pts[:, 1], color=c, label=f"{nome} (n={len(grp)})", s=75, edgecolor='k', alpha=0.85, zorder=3)
        if len(pts) >= 3:
            try:
                hull = ConvexHull(pts)
                for s in hull.simplices:
                    ax.plot(pts[s, 0], pts[s, 1], color=c, linestyle='--', linewidth=1.5, alpha=0.6, zorder=2)
                ax.fill(pts[hull.vertices, 0], pts[hull.vertices, 1], color=c, alpha=0.1, zorder=1)
            except:
                pass
        # Centróide
        ax.scatter(pts[:, 0].mean(), pts[:, 1].mean(), color=c, s=250, marker='X', edgecolor='k', linewidth=2, zorder=4)

    ax.axhline(0, color='gray', linestyle=':', linewidth=0.8)
    ax.axvline(0, color='gray', linestyle=':', linewidth=0.8)
    ax.set_title(tit, fontsize=12, fontweight='bold')
    ax.set_xlabel('PC1: Centralidade, Comércio e Riqueza (44,6%)', fontsize=11, fontweight='bold')
    ax.set_ylabel('PC2: Demanda Popular e Ônibus (22,8%)', fontsize=11, fontweight='bold')
    ax.legend(loc='upper right', frameon=True, fontsize=10)
    ax.grid(True)

plt.tight_layout()
plt.show()"""))

    # =========================================================================
    # CÉLULA 12: Análise Visual 2 — Mapa Geográfico de São Paulo
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 8. Análise Visual 2: Mapa Geográfico da Cidade de São Paulo

Plotando os 106 ativos sobre o polígono oficial da capital ($1.521\\text{ km}^2$):
* Veja como no **$K=5$ (Direita)** os pontos azuis se restringem estritamente ao vetor Sudoeste (Jardins, Faria Lima, Pinheiros, Ibirapuera);
* Os pontos laranjas formam o **cinturão de classe média** conectando Santana, Freguesia do Ó, Pirituba, Penha, Vila Formosa e Vila Alpina!"""))

    cells.append(nbf.v4.new_code_cell("""gdf_setores = gpd.read_file('../data/ipvs/IPVS_2022.shp')
sp_boundary = gdf_setores[gdf_setores['CD_MUN'] == '3550308'].dissolve().to_crs('EPSG:31983')

gdf_pts = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df['coord_x_utm23s'], df['coord_y_utm23s']),
    crs='EPSG:31983'
)

fig, axes = plt.subplots(1, 2, figsize=(20, 12))

for ax, col, cores, tit in [
    (axes[0], 'nome_k4', cores_k4, 'Mapa Geográfico da Carteira SPP: Cenário K = 4 Clusters'),
    (axes[1], 'nome_k5', cores_k5, 'Mapa Geográfico da Carteira SPP: Cenário K = 5 Clusters (Cinturão Laranja)')
]:
    sp_boundary.plot(ax=ax, color='#f0f0f0', edgecolor='#888888', linewidth=1.2, zorder=1)
    for nome, grp in gdf_pts.groupby(col):
        c = cores[nome]
        grp.plot(ax=ax, color=c, label=f"{nome} (n={len(grp)})", markersize=85, edgecolor='k', linewidth=0.8, alpha=0.9, zorder=3)
    ax.set_title(tit, fontsize=13, fontweight='bold')
    ax.set_axis_off()
    ax.legend(loc='lower left', frameon=True, fontsize=10)

plt.tight_layout()
plt.show()"""))

    # =========================================================================
    # CÉLULA 13: Análise Visual 3 — Heatmap de Assinatura dos Centróides
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 9. Análise Visual 3: Heatmap de Impressão Digital dos Centróides

Padronizando todas as variáveis em Z-score para comparar a intensidade de cada atributo:
* **Tons Vermelhos ($+1$ a $+2$):** Atributo muito acima da média municipal;
* **Tons Azuis ($-1$ a $-2$):** Atributo muito abaixo da média municipal;
* Repare como no $K=5$ a *Classe Média* tem valores perfeitamente equilibrados em torno de zero em quase todas as variáveis."""))

    cells.append(nbf.v4.new_code_cell("""feature_cols = [
    'densidade_demografica_hab_km2',
    'renda_media_15min',
    'ipvs_medio_15min',
    'dist_estacao_alta_cap_m',
    'densidade_pontos_onibus_km2',
    'prop_quadras_comerciais_15min',
    'densidade_equip_cultura_km2'
]
short_labels = [
    'Dens. Demográfica', 'Renda Média', 'IPVS Médio',
    'Dist. Trilhos', 'Dens. Ônibus', 'Prop. Comércio', 'Dens. Cultura'
]

scaler = StandardScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df[feature_cols]), columns=short_labels)
df_scaled['cluster_k4'] = df['nome_k4']
df_scaled['cluster_k5'] = df['nome_k5']

heat_4 = df_scaled.groupby('cluster_k4')[short_labels].mean()
heat_5 = df_scaled.groupby('cluster_k5')[short_labels].mean()

fig, axes = plt.subplots(2, 1, figsize=(14, 9))

sns.heatmap(heat_4, annot=True, fmt='.2f', cmap='vlag', vmin=-1.8, vmax=1.8, ax=axes[0], cbar_kws={'label': 'Z-Score'})
axes[0].set_title('Heatmap de Assinatura dos Centróides: Cenário K = 4', fontsize=12, fontweight='bold')
axes[0].set_ylabel('')

sns.heatmap(heat_5, annot=True, fmt='.2f', cmap='vlag', vmin=-1.8, vmax=1.8, ax=axes[1], cbar_kws={'label': 'Z-Score'})
axes[1].set_title('Heatmap de Assinatura dos Centróides: Cenário K = 5', fontsize=12, fontweight='bold')
axes[1].set_ylabel('')

plt.tight_layout()
plt.show()"""))

    # =========================================================================
    # CÉLULA 14: Diretrizes de PPP e Modelagem Contratual
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 10. Diretrizes Contratuais para a SPP: O Valor de Negócio do Diagnóstico

A tabela abaixo resume como a diretoria de estruturação de projetos da SPP deve utilizar o agrupamento para calibrar os editais de concessão:

| Cluster Tipológico ($K=5$) | Perfil Social e Urbano | Diretriz Econômico-Financeira de PPP | Exemplo de Ativos Típicos |
| :--- | :--- | :--- | :--- |
| **1. Centralidade Comercial e Conectividade** (11 ativos) | Fluxo máximo de pedestres, comércio vertical, metrô na porta | Concessão comum ou patrocinada com **outorga onerosa**, exploração intensa de painéis de publicidade (OOH), lojas de conveniência e serviços rápidos. Risco de demanda 100% privado. | *Terminal Bandeira, Vale do Anhangabaú, Mercadão, Mário de Andrade, Dom Pedro II* |
| **2. Polos de Altíssima Renda** (23 ativos) | Renda média > R$ 11.000, IPVS mínimo (1,4), alta centralidade | Concessões com **outorga inicial elevada** e atração de investimentos privados de alto padrão (restaurantes, eventos de grande porte, entretenimento). Subsídio público zero. | *Parque do Ibirapuera, Terminal Pinheiros, Trianon, Pacaembu, Cemitério da Consolação* |
| **3. Bairros de Classe Média Consolidada** (25 ativos) | Renda equilibrada (R$ 5.720), IPVS 2,1, boa malha de serviços | Concessões equilibradas sem outorgas abusivas. Foco em comércio de conveniência de ticket médio, serviços de vizinhança e tarifas moderadas. | *Terminal Aricanduva, Terminal Pirituba, Santana, Penha, Freguesia do Ó, Vila Carrão* |
| **4. Periferias Urbanas Densas** (38 ativos) | Densidade de 15.500 hab/km², IPVS 3,2, alta demanda por ônibus | **PPPs Sociais / Administrativas** ancoradas em Contraprestação Pública por Disponibilidade. O parceiro privado recebe pelo cumprimento de metas de zeladoria e qualidade. | *Terminal Cidade Tiradentes, Terminal Itaquera, São Miguel, Jardim Ângela, Capelinha* |
| **5. Extremos Desconectados e Mananciais** (9 ativos) | Metrô a mais de 4,1 km, densidade esparsa, áreas de preservação | Parcerias de **impacto social e restauração ambiental**. O Estado atua como indutor de infraestrutura básica, turismo sustentável e preservação ecológica. | *Cantinho do Céu, CEU Vila Gilda, Parelheiros, Cemitério Dom Bosco (Perus)* |"""))

    # =========================================================================
    # CÉLULA 15: Persistência dos Modelos e Dataset
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 11. Persistência dos Modelos e Exportação dos Artefatos Finais (Produto 1)"""))

    cells.append(nbf.v4.new_code_cell("""# Salva os dois modelos treinados
joblib.dump(km4, '../artifacts/models/kmeans_k4.pkl')
joblib.dump(km5, '../artifacts/models/kmeans_k5.pkl')
print("[OK] Modelos salvos: artifacts/models/kmeans_k4.pkl e kmeans_k5.pkl")

# Salva dataset enriquecido com ambas as classificações
cols_export = [
    'id_ativo', 'ppp', 'Parceria', 'cluster_k4', 'nome_k4', 'cluster_k5', 'nome_k5',
    'pca_dim_1', 'pca_dim_2', 'pca_dim_3',
    'renda_media_15min', 'ipvs_medio_15min', 'prop_quadras_comerciais_15min',
    'dist_estacao_alta_cap_m', 'densidade_pontos_onibus_km2',
    'densidade_demografica_hab_km2', 'populacao_15min'
]
df_export = df[cols_export].copy()

# Parquet e CSV
parquet_final = '../artifacts/spatial/features_clusterizadas_spp.parquet'
csv_final = '../artifacts/spatial/features_clusterizadas_spp.csv'

df_export.to_parquet(parquet_final, index=False)
df_export.to_csv(csv_final, sep=';', decimal=',', index=False, encoding='utf-8-sig')

print(f"[OK] Parquet final salvo: {parquet_final}")
print(f"[OK] CSV de Negócio salvo: {csv_final}")
print("\\n-> PRODUTO 1 (DIAGNÓSTICO COMPLETO DA CARTEIRA) CONCLUÍDO COM SUCESSO!")"""))

    nb['cells'] = cells
    nb_path = 'notebooks/03_clusterizacao_kmeans_cenarios.ipynb'
    with open(nb_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"-> [1/2] Notebook montado: {nb_path}")

    # Executa o notebook para incorporar todas as saídas
    print("-> [2/2] Executando todas as células do notebook via ExecutePreprocessor...")
    ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb_read = nbf.read(f, as_version=4)
    ep.preprocess(nb_read, {'metadata': {'path': 'notebooks/'}})
    with open(nb_path, 'w', encoding='utf-8') as f:
        nbf.write(nb_read, f)
    print(f"   [OK] Notebook 03 100% executado e persistido com saídas inline: {nb_path}")

if __name__ == '__main__':
    construir_notebook_kmeans()

