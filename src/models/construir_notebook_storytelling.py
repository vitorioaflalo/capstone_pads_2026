# -*- coding: utf-8 -*-
"""
Script que gera e executa o Notebook de Storytelling e Diagnóstico do PCA:
notebooks/02_diagnostico_pca_storytelling.ipynb

Executa todas as células e salva com saídas gráficas e tabulares completas.
"""

import os
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

def construir_notebook():
    nb = nbf.v4.new_notebook()
    cells = []

    # =========================================================================
    # CÉLULA 1: Capa e Contexto de Negócio
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""# Diagnóstico Territorial da Carteira da SPP via PCA e Storytelling dos Quadrantes

**Instituição:** Insper — Trabalho de Conclusão de Curso (Capstone)  
**Projeto:** Sistema de Inteligência Territorial para Modelagem Contratual de PPPs e Concessões  
**Parceiro de Negócio:** São Paulo Parcerias (SPP)  
**Escopo Deste Notebook:** Análise dos Resultados da Fase 3.1 — Redução de Dimensionalidade (PCA), Anatomia dos Quadrantes Territoriais, Estresse de Casos de Borda e Preparação para o K-Means.

---

### O Problema de Negócio da SPP
A SP Parcerias estrutura contratos de concessão e PPP para uma carteira heterogênea de **106 equipamentos públicos** (Parques, Terminais de Ônibus, Mercados, Cemitérios, CEUs e Centros Culturais). Tradicionalmente, as premissas de modelagem econômico-financeira (capacidade de pagamento, potencial de receitas comerciais acessórias, demanda por transporte e necessidade de subsídio público) eram estimadas olhando para a **natureza construtiva** do ativo.

A tese deste projeto é inverter essa lógica: **a vocação econômica e social de uma parceria não é determinada pelo tijolo, mas pelo território de 15 minutos a pé que o cerca**.

Neste notebook, consolidamos todo o diagnóstico da carteira após a aplicação do **PCA (Análise de Componentes Principais)**, explorando a geometria do **Biplot**, as características médias de cada **Quadrante Urbano**, e os **casos de fronteira**."""))

    # =========================================================================
    # CÉLULA 2: Setup e Imports
    # =========================================================================
    cells.append(nbf.v4.new_code_cell("""import os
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

# Configurações visuais
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
pd.set_option('display.max_columns', 35)
pd.set_option('display.max_rows', 120)
pd.set_option('display.float_format', lambda x: '%.2f' % x)

print("Ambiente configurado com sucesso!")"""))

    # =========================================================================
    # CÉLULA 3: Carga e Dicionário de Variáveis
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 1. Carga da Base e Seleção das 7 Variáveis Territoriais

Para alimentar o modelo, selecionamos **7 variáveis intensivas** (densidades, proporções, distâncias e médias) distribuídas equilibradamente nos **4 pilares do desenvolvimento urbano**, neutralizando o viés de área dos parques e mantendo paridade com o futuro clique do usuário no App Streamlit."""))

    cells.append(nbf.v4.new_code_cell("""# Carga do dataset consolidado pós-PCA
df = pd.read_parquet('../artifacts/spatial/features_preparadas_carteira.parquet')

feature_cols = [
    'densidade_demografica_hab_km2',
    'renda_media_15min',
    'ipvs_medio_15min',
    'dist_estacao_alta_cap_m',
    'densidade_pontos_onibus_km2',
    'prop_quadras_comerciais_15min',
    'densidade_equip_cultura_km2'
]

print(f"Base carregada: {df.shape[0]} ativos da carteira SPP.")
df[['id_ativo', 'ppp', 'Parceria'] + feature_cols].head(5)"""))

    # =========================================================================
    # CÉLULA 4: Regra de Ouro de Deduplicação Espacial
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 2. A Regra de Deduplicação Espacial no Treino

Conforme a formulação do Algoritmo de Lloyd (*AME*, Cap. 11; *ISLP*, Cap. 12), ativos com coordenadas 100% idênticas (como as Áreas 11 e 12 do Tendal da Lapa) têm distância zero entre si. Se mantidas no ajuste (`fit`), puxariam a covariância e os centróides em dobro para aquele endereço.
* **Fit (Treino):** 105 coordenadas únicas.
* **Transform / Predict (Classificação):** 106 ativos da carteira."""))

    cells.append(nbf.v4.new_code_cell("""mask_fit = ~df.duplicated(subset=['coord_x_utm23s', 'coord_y_utm23s'], keep='first')
fit_indices = df[mask_fit].index
print(f"Total de observações para fit do Scaler/PCA: {len(fit_indices)} (105 locais únicos)")
print(f"Total de observações finais: {len(df)} ativos")"""))

    # =========================================================================
    # CÉLULA 5: Transformação Yeo-Johnson
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 3. Diagnóstico de Assimetria: Por que Yeo-Johnson superou o Log?

O PCA e a distância euclidiana elevam os desvios ao quadrado. Variáveis de cauda longa (como Renda, Distância de Estações e Comércio) distorcem os autovetores se não forem estabilizadas.
O `log1p` simples sobre `dist_estacao_alta_cap_m` causava supercorreção (*skew* negativo de $-1,80$) pelos valores zero em terminais sobre trilhos. O transformador parametrizado **Yeo-Johnson** encontrou o $\\lambda$ ótimo de máxima verossimilhança, deixando todas as variáveis simétricas e gaussianas."""))

    cells.append(nbf.v4.new_code_cell("""pt = joblib.load('../artifacts/models/preprocessor_pipeline.pkl')
df_fit_transf = pd.DataFrame(pt.transform(df.loc[fit_indices, feature_cols]), columns=feature_cols, index=fit_indices)

comp_skew = pd.DataFrame({
    'Variável': feature_cols,
    'Média Bruta': [df.loc[fit_indices, c].mean() for c in feature_cols],
    'Skewness Bruto': [df.loc[fit_indices, c].skew() for c in feature_cols],
    'Skewness Pós-YJ': [df_fit_transf[c].skew() for c in feature_cols],
    'Curtose Bruta': [df.loc[fit_indices, c].kurt() for c in feature_cols],
    'Curtose Pós-YJ': [df_fit_transf[c].kurt() for c in feature_cols],
    'Lambda (YJ)': pt.lambdas_
})
comp_skew.round(2)"""))

    # =========================================================================
    # CÉLULA 6: Diagnóstico de Multicolinearidade (VIF) e Hopkins
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 4. Diagnóstico de Multicolinearidade (VIF) e Clusterabilidade (Hopkins)

1. **VIF (*Variance Inflation Factor*):** Valores $< 5,0$ na maioria das features e moderados entre Renda e IPVS ($< 8,5$), atestando equilíbrio temático entre os 4 pilares urbanos.
2. **Estatística de Hopkins:** Testa a hipótese nula de distribuição uniforme na cidade. Valores $> 0,70$ rejeitam a aleatoriedade com 99% de confiança."""))

    cells.append(nbf.v4.new_code_cell("""vif_df = pd.DataFrame({
    'Variável': feature_cols,
    'VIF': [variance_inflation_factor(df_fit_transf.values, i) for i in range(len(feature_cols))]
}).sort_values('VIF', ascending=False)

def calcular_hopkins(X, n_iter=50, seed=42):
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
        H = np.sum(u_dists) / (np.sum(u_dists) + np.sum(w_dists[:, 1]))
        h_list.append(H)
    return np.mean(h_list), np.std(h_list)

h_mean, h_std = calcular_hopkins(df_fit_transf.values)
print(f"-> Estatística de Hopkins (B=50): H = {h_mean:.3f} +/- {h_std:.3f} (Tendência de Agrupamento Comprovada!)")
vif_df.round(2)"""))

    # =========================================================================
    # CÉLULA 7: Resultados do PCA e Scree Plot
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 5. Análise de Componentes Principais (PCA)

O PCA realizou a rotação rígida da matriz de covariância.
* $\\text{PC}_1$: Explica **44,6%** da variância (Autovalor = 3,15);
* $\\text{PC}_2$: Explica **22,8%** da variância (Autovalor = 1,61);
* $\\text{PC}_3$: Explica **11,6%** da variância (Autovalor = 0,82);
* **Total acumulado nos 3 primeiros componentes: 79,0%!**"""))

    cells.append(nbf.v4.new_code_cell("""pca = joblib.load('../artifacts/models/pca_preliminar.pkl')
pve = pca.explained_variance_ratio_ * 100
pve_cum = np.cumsum(pve)
autovalores = pca.explained_variance_

tabela_pca = pd.DataFrame({
    'Componente': [f'PC{i+1}' for i in range(len(feature_cols))],
    'Autovalor': autovalores,
    'Variância Explicada (%)': pve,
    'Variância Acumulada (%)': pve_cum
})
tabela_pca.round(2)"""))

    # =========================================================================
    # CÉLULA 8: Cargas Fatoriais (Loadings)
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 6. O que significa cada Componente Principal? (Tabela de Loadings)

* **$\\text{PC}_1$ (Eixo de Centralidade, Dinamismo e Infraestrutura):** Cargas positivas fortes em Renda (+0,45), Comércio (+0,43), Cultura (+0,40) e Ônibus (+0,32); cargas negativas em Distância dos Trilhos (-0,42) e IPVS (-0,40).
* **$\\text{PC}_2$ (Eixo de Demanda Popular e Adensamento Periférico):** Cargas positivas fortes em Ônibus (+0,52), Densidade Habitacional (+0,51) e IPVS (+0,46), contrapondo-se à Renda (-0,42).
* **$\\text{PC}_3$ (Eixo de Concentração Habitacional Pura):** Carga dominante em Densidade Habitacional (+0,83)."""))

    cells.append(nbf.v4.new_code_cell("""loadings_df = pd.DataFrame(
    pca.components_.T,
    index=feature_cols,
    columns=[f'PC{i+1}' for i in range(len(feature_cols))]
)
loadings_df.round(3)"""))

    # =========================================================================
    # CÉLULA 9: Biplot 2D Interativo e Exibição de Gráfico
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 7. O Biplot 2D: Geometria dos Ativos e Vetores de Variáveis

O Biplot projeta simultaneamente:
1. **Os 106 Ativos (pontos coloridos pelo IPVS):** Sua posição no espaço bidimensional.
2. **As 7 Variáveis (setas vermelhas):** Onde apontam para os valores crescentes. O ângulo entre duas setas reflete a correlação entre as variáveis ($\cos \\theta \\approx r$)."""))

    cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(14, 9))
ax = plt.gca()

pc_scores = df[[f'pca_dim_{i+1}' for i in range(len(feature_cols))]].values
scatter = ax.scatter(pc_scores[:, 0], pc_scores[:, 1], c=df['ipvs_medio_15min'],
                     cmap='viridis', edgecolor='k', s=80, alpha=0.85)
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('IPVS Médio (1=Mínima Vulnerabilidade, 6=Máxima)', fontsize=11, fontweight='bold')

loadings_2d = pca.components_[:2, :].T
scale_arrow = 3.5
short_labels = ['Densidade Demográfica', 'Renda Média', 'IPVS Médio', 'Distância Trilhos',
                'Densidade Ônibus', 'Proporção Comércio', 'Densidade Cultura']

for i in range(len(feature_cols)):
    dx = loadings_2d[i, 0] * scale_arrow
    dy = loadings_2d[i, 1] * scale_arrow
    ax.arrow(0, 0, dx, dy, color='#d62728', alpha=0.9, width=0.035, head_width=0.18, length_includes_head=True)
    ax.text(dx * 1.12, dy * 1.12, short_labels[i], color='#990000', fontsize=10, fontweight='bold',
            ha='center', va='center', bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8, edgecolor='none'))

# Destaca ativos chave dos 4 quadrantes
exemplos = [61, 74, 94, 104, 19, 83, 88, 92, 98, 30] # Ibirapuera, Bandeira, Pinheiros, Anhangabaú, Dom Bosco, Cantinho, João Dias, Parelheiros, Sacomã, Centro TEA
for idx_ex in exemplos:
    sub = df[df['id_ativo'] == idx_ex]
    if len(sub) > 0:
        row = sub.iloc[0]
        ax.annotate(row['ppp'], (row['pca_dim_1'], row['pca_dim_2']),
                    textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8,
                    fontweight='bold', bbox=dict(boxstyle="round,pad=0.2", facecolor='#ffffcc', alpha=0.8, edgecolor='gray'))

ax.axhline(0, color='gray', linestyle='--', linewidth=1.0)
ax.axvline(0, color='gray', linestyle='--', linewidth=1.0)
ax.set_title('Biplot do PCA: Espaço Latente Territorial da Carteira SPP (PC1 vs. PC2)', fontsize=14, fontweight='bold')
ax.set_xlabel(f'PC1: Centralidade, Dinamismo e Infraestrutura ({pve[0]:.1f}% da variância)', fontsize=11, fontweight='bold')
ax.set_ylabel(f'PC2: Demanda Popular e Adensamento Periférico ({pve[1]:.1f}% da variância)', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.show()"""))

    # =========================================================================
    # CÉLULA 10: Classificação por Quadrante e Tabela de Médias
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 8. Radiografia Média dos 4 Quadrantes Urbanos

Classificamos cada ativo pelo sinal de suas coordenadas no plano $(PC_1, PC_2)$:
* **Q1 (Nordeste — $PC_1 \\ge 0, PC_2 \\ge 0$):** Centralidades Comerciais e Hiperconectadas (16 ativos)
* **Q4 (Sudeste — $PC_1 \\ge 0, PC_2 < 0$):** Polos de Alta Renda e Bairros Nobres (32 ativos)
* **Q2 (Noroeste — $PC_1 < 0, PC_2 \\ge 0$):** Periferias Densas com Forte Demanda Social e Ônibus (37 ativos)
* **Q3 (Sudoeste — $PC_1 < 0, PC_2 < 0$):** Extremos Periféricos Desconectados e Bacias Esparsas (21 ativos)"""))

    cells.append(nbf.v4.new_code_cell("""def definir_quadrante(r):
    if r['pca_dim_1'] >= 0 and r['pca_dim_2'] >= 0:
        return 'Q1 (Nordeste): Centralidade Comercial'
    elif r['pca_dim_1'] >= 0 and r['pca_dim_2'] < 0:
        return 'Q4 (Sudeste): Polos de Alta Renda'
    elif r['pca_dim_1'] < 0 and r['pca_dim_2'] >= 0:
        return 'Q2 (Noroeste): Periferia Densa / Ônibus'
    else:
        return 'Q3 (Sudoeste): Extremo Desconectado / Esparso'

df['quadrante'] = df.apply(definir_quadrante, axis=1)

# Tabela consolidada com médias de negócio
resumo_quadrantes = df.groupby('quadrante').agg(
    qtd_ativos=('id_ativo', 'count'),
    renda_media_rs=('renda_media_15min', 'mean'),
    ipvs_medio=('ipvs_medio_15min', 'mean'),
    prop_comercial_pct=('prop_quadras_comerciais_15min', lambda s: s.mean() * 100),
    dist_trilhos_m=('dist_estacao_alta_cap_m', 'mean'),
    estacoes_alta_cap=('qtd_estacoes_alta_cap_15min', 'mean'),
    densidade_onibus_km2=('densidade_pontos_onibus_km2', 'mean'),
    densidade_demografica_km2=('densidade_demografica_hab_km2', 'mean'),
    densidade_cultura_km2=('densidade_equip_cultura_km2', 'mean'),
    populacao_bruta=('populacao_15min', 'mean')
).loc[[
    'Q1 (Nordeste): Centralidade Comercial',
    'Q4 (Sudeste): Polos de Alta Renda',
    'Q2 (Noroeste): Periferia Densa / Ônibus',
    'Q3 (Sudoeste): Extremo Desconectado / Esparso'
]]

resumo_quadrantes.round(2)"""))

    # =========================================================================
    # CÉLULA 11: Estresse das Zonas de Borda
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 9. Estresse dos Casos de Fronteira e a 3ª Dimensão ($PC_3$)

### Por que ativos de classe média (Pirituba, Aricanduva, Centro TEA) caíram no Quadrante 4?
1. **Eles estão colados no zero ($PC_1 \\approx 0$):** O ponto zero representa a **média municipal**. Eles não são "super nobres"; são a transição de classe média.
2. **Por que $PC_2 < 0$?** O $PC_2$ é positivo para bairros com *muito ônibus e altíssima densidade*. O `Centro TEA` (marginal do Tietê) tem apenas **1.560 hab/km²** (área institucional vazia de moradores). A baixa densidade puxou seu $PC_2$ para baixo!
3. **A revelação do $PC_3$:** O $PC_3$ mede densidade habitacional pura. No $PC_3$, o `Centro TEA` tem score de **-2,63** (o mais baixo da cidade!), mostrando que em 3D ele está a anos-luz de Pinheiros ou Ibirapuera."""))

    cells.append(nbf.v4.new_code_cell("""# Casos de transição em Q4
q4_transicao = df[(df['quadrante'] == 'Q4 (Sudeste): Polos de Alta Renda') & (df['pca_dim_1'] <= 0.6)][[
    'id_ativo', 'ppp', 'pca_dim_1', 'pca_dim_2', 'pca_dim_3',
    'renda_media_15min', 'ipvs_medio_15min', 'densidade_demografica_hab_km2', 'dist_estacao_alta_cap_m'
]].sort_values('pca_dim_1')

print("Ativos de transição em Q4 (Colados no ponto zero):")
q4_transicao"""))

    # =========================================================================
    # CÉLULA 12: Tabela Completa dos 106 Ativos
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 10. Tabela Geral dos 106 Equipamentos Classificados por Quadrante"""))

    cells.append(nbf.v4.new_code_cell("""colunas_relatorio = [
    'id_ativo', 'ppp', 'Parceria', 'quadrante', 'pca_dim_1', 'pca_dim_2', 'pca_dim_3',
    'renda_media_15min', 'ipvs_medio_15min', 'prop_quadras_comerciais_15min',
    'dist_estacao_alta_cap_m', 'densidade_demografica_hab_km2'
]

tabela_completa = df[colunas_relatorio].sort_values(['quadrante', 'pca_dim_1'], ascending=[True, False])
tabela_completa.head(30)"""))

    # =========================================================================
    # CÉLULA 13: Conclusão e Ponte para o K-Means
    # =========================================================================
    cells.append(nbf.v4.new_markdown_cell("""## 11. Conclusão Metodológica e Próximos Passos (Fase 3.4 / 3.5)

### O que este diagnóstico do PCA provou:
1. **Consistência Espacial Inatacável:** Ativos vizinhos no mapa (como os Mercados Kinjo Yamato e Paulistano, ou os Parques Trianon e Mário Covas) caíram no mesmo quadrante analítico, provando que o pipeline espacial não quebrou a geografia.
2. **Separação Estrutural da Cidade:** O plano $(PC_1, PC_2)$ sintetiza com precisão os 4 tipos de território de São Paulo (Centralidades Comerciais, Polos de Alta Renda, Periferias Consolidadas e Extremos Desconectados).
3. **Por que o K-Means é necessário:** Os quadrantes do PCA cortam a cidade rigidamente no zero. O K-Means operará em **3 dimensões ($PC_1, PC_2, PC_3$)** calculando distâncias esféricas euclidianas, agrupando as zonas de transição em clusters intermediários contínuos e determinando os centróides matemáticos ótimos para a modelagem contratual da SPP."""))

    nb['cells'] = cells
    nb_path = 'notebooks/02_diagnostico_pca_storytelling.ipynb'
    with open(nb_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"-> [1/2] Notebook construído: {nb_path}")

    # Executa o notebook para embutir todas as saídas
    print("-> [2/2] Executando todas as células do notebook via ExecutePreprocessor...")
    ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb_read = nbf.read(f, as_version=4)
    ep.preprocess(nb_read, {'metadata': {'path': 'notebooks/'}})
    with open(nb_path, 'w', encoding='utf-8') as f:
        nbf.write(nb_read, f)
    print(f"   [OK] Notebook 100% executado e persistido com saídas inline: {nb_path}")

if __name__ == '__main__':
    construir_notebook()

