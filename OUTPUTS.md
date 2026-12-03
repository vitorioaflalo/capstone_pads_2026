# Catálogo de Outputs — Gráficos, Tabelas e Artefatos do Projeto

Este documento centraliza todos os outputs produzidos pelo pipeline produtivo (`artifacts/`) e pelas validações metodológicas (`validacoes/`), organizando tabelas-resumo, figuras e arquivos de dados/modelos para consulta direta.

---

## 1. Artefatos Produtivos (Dados e Modelos)

| Arquivo | Formato | Dimensão / Conteúdo | Finalidade |
| :--- | :--- | :--- | :--- |
| [`artifacts/spatial/bacias_carteira_spp.geojson`](artifacts/spatial/bacias_carteira_spp.geojson) | GeoJSON (`EPSG:31983`) | 106 polígonos | Geometrias das bacias de 15 min (anel / círculo) para mapas e Streamlit |
| [`artifacts/spatial/iptu_2026_por_quadra.parquet`](artifacts/spatial/iptu_2026_por_quadra.parquet) | Parquet | 46.120 quadras fiscais | IPTU 2026 agregado por `cd_setor_q` (valor $\text{m}^2$ e área construída comercial) |
| [`artifacts/spatial/features_carteira_spp.parquet`](artifacts/spatial/features_carteira_spp.parquet) / [`.csv`](artifacts/spatial/features_carteira_spp.csv) | Parquet / CSV (`;`) | 106 ativos × 43 colunas | Base completa com variáveis censitárias, infraestrutura e IPTU 2026 |
| [`artifacts/spatial/features_preparadas_carteira.parquet`](artifacts/spatial/features_preparadas_carteira.parquet) | Parquet | 106 ativos | Base enriquecida com scores dos componentes principais e status OOD |
| [`artifacts/spatial/features_clusterizadas_spp.parquet`](artifacts/spatial/features_clusterizadas_spp.parquet) / [`.csv`](artifacts/spatial/features_clusterizadas_spp.csv) | Parquet / CSV (`;`) | 106 ativos | **Produto 1:** classificação final ($K=4$, $K=5$, probabilidades GMM `tied`, OOD e indicadores) |
| [`artifacts/models/model_bundle.pkl`](artifacts/models/model_bundle.pkl) | Joblib (`v2.0.0`) | Bundle unificado | `DomainTransform + StandardScaler`, PCA (3 PCs), K-Means ($K=4$ e $K=5$), GMM `tied` ($K=4$), K-Medoids ($K=4$), `OODDetector` e matriz de referência da carteira |

---

## 2. Gráficos do Pipeline Produtivo (`artifacts/figures/`)

### 2.1. Pré-Processamento, Assimetria, Outliers e Multicolinearidade

* **Distribuições Antes vs. Depois (`DomainTransform` + Z-Score):** controle de assimetria sem saturação nas 7 variáveis.  
  ![Distribuições Antes vs. Depois](artifacts/figures/fig01_distribuicoes_antes_depois_transformacao.png)

* **Q-Q Plots (Aderência Normal):** comparação quantil-quantil antes e depois da transformação.  
  ![Q-Q Plots](artifacts/figures/fig02_qqplots_normalidade.png)

* **Boxplots Comparativos (Z-Score Bruto vs. Pós-Transformação):** redução da concentração nas caudas extremas.  
  ![Boxplots Outliers](artifacts/figures/fig03_boxplots_outliers.png)

* **Distância de Mahalanobis Multivariada ($D_M^2$) e Limiares OOD ($\chi^2_7$):** identifica 105 ativos dentro do domínio e 1 extremo multivariado (`Terminal Água Espraiada`).  
  ![Distância de Mahalanobis](artifacts/figures/fig04_mahalanobis_dist.png)

* **Matrizes de Correlação (Pearson e Spearman):** estrutura de dependência entre as 7 variáveis transformadas.  
  ![Matrizes de Correlação](artifacts/figures/fig05_matriz_correlacao_pearson_spearman.png)

* **Fator de Inflação da Variância (VIF):** todos os 7 indicadores abaixo do limiar de `5,0` (máximo `4,93`).  
  ![VIF Features](artifacts/figures/fig06_vif_features.png)

### 2.2. Redução de Dimensionalidade (PCA)

* **Scree Plot (Variância Individual e Acumulada):** 3 primeiros componentes explicam `81,06%` da variância (`PC1 = 47,74%`, `PC2 = 20,60%`, `PC3 = 12,72%`).  
  ![Scree Plot PCA](artifacts/figures/fig07_scree_plot_pve.png)

* **Biplot 2D ($\text{PC}_1 \times \text{PC}_2$):** projeção dos 106 ativos e vetores de carga (*loadings*) das 7 variáveis.  
  ![Biplot PCA](artifacts/figures/fig08_pca_biplot_2d.png)

### 2.3. Clusterização ($K = 4$ Principal vs. $K = 5$ Secundário)

* **Dispersão no Espaço do PCA com Convex Hulls e Centróides ($K=4$ vs. $K=5$):**  
  ![Clusters PCA K4 vs K5](artifacts/figures/fig09_clusters_pca_k4_vs_k5.png)

* **Mapa Espacial da Carteira SPP em São Paulo ($K=4$ vs. $K=5$):**  
  ![Mapa Espacial SP K4 vs K5](artifacts/figures/fig10_mapa_espacial_sao_paulo_k4_vs_k5.png)

* **Heatmap de Assinatura dos Centróides (Z-Score das 7 Variáveis):**  
  ![Heatmap Centróides K4 vs K5](artifacts/figures/fig11_heatmap_perfis_centroides_k4_vs_k5.png)

---

## 3. Gráficos e Tabelas das Validações Metodológicas (`validacoes/`)

### Fase V1 — Cobertura e EDA por Tipologia ([resumo](validacoes/v1_eda_cobertura/resumo_v1_eda.md))
* **Tabelas:** [`cobertura_bacias_spp.csv`](validacoes/v1_eda_cobertura/tabelas/cobertura_bacias_spp.csv) | [`pares_proximos_e_areas_zero.csv`](validacoes/v1_eda_cobertura/tabelas/pares_proximos_e_areas_zero.csv) | [`estatisticas_por_tipologia.csv`](validacoes/v1_eda_cobertura/tabelas/estatisticas_por_tipologia.csv)
* **Gráfico:** dispersão intra-tipologia das 7 variáveis entre Terminais, CEUs, Cemitérios, Parques, Mercados e Cultura.  
  ![EDA Boxplots por Tipologia](validacoes/v1_eda_cobertura/figuras/eda_boxplots_por_tipologia.png)

### Fase V2 — Validação Geográfica e MAUP ([resumo](validacoes/v2_geografico_maup/resumo_v2_geografico.md))
* **Tabelas:** [`sensibilidade_raios_maup.csv`](validacoes/v2_geografico_maup/tabelas/sensibilidade_raios_maup.csv) | [`ativos_sensiveis_ao_raio.csv`](validacoes/v2_geografico_maup/tabelas/ativos_sensiveis_ao_raio.csv) | [`moran_autocorrelacao.csv`](validacoes/v2_geografico_maup/tabelas/moran_autocorrelacao.csv) | [`treino_cidade_vs_carteira.csv`](validacoes/v2_geografico_maup/tabelas/treino_cidade_vs_carteira.csv) | [`poligono_real_vs_circulo.csv`](validacoes/v2_geografico_maup/tabelas/poligono_real_vs_circulo.csv)
* **Gráfico:** estabilidade por raio ($500 / 800 / 1.000 / 1.500\text{ m}$) e comparação espacial Regime A (Carteira) vs. Regime B (Grade SP 290 pts).  
  ![Comparativo Raios e Regimes](validacoes/v2_geografico_maup/figuras/comparativo_raios_e_regimes.png)

### Fase V3 — Benchmark de Normalizações ([resumo](validacoes/v3_normalizacao/resumo_v3_normalizacao.md))
* **Tabelas:** [`benchmark_normalizacoes.csv`](validacoes/v3_normalizacao/tabelas/benchmark_normalizacoes.csv) | [`matriz_ari_normalizacoes.csv`](validacoes/v3_normalizacao/tabelas/matriz_ari_normalizacoes.csv) | [`curvas_extrapolacao_normalizacoes.csv`](validacoes/v3_normalizacao/tabelas/curvas_extrapolacao_normalizacoes.csv)
* **Gráfico:** matriz ARI entre 10 estratégias de normalização e curvas de extrapolação (evidenciando ausência de saturação no `DomainTransform`).  
  ![Heatmap ARI e Extrapolação](validacoes/v3_normalizacao/figuras/heatmap_ari_e_extrapolacao.png)

### Fase V4 — Estresse do PCA, Horn e Diagnóstico Não-Linear ([resumo](validacoes/v4_pca_estresse/resumo_v4_pca.md))
* **Tabelas:** [`stress_remocao_top_variaveis.csv`](validacoes/v4_pca_estresse/tabelas/stress_remocao_top_variaveis.csv) | [`ativos_migrados_por_cenario_pca.csv`](validacoes/v4_pca_estresse/tabelas/ativos_migrados_por_cenario_pca.csv) | [`comparativo_dimensoes_pca_e_horn.csv`](validacoes/v4_pca_estresse/tabelas/comparativo_dimensoes_pca_e_horn.csv)
* **Gráficos:** Análise Paralela de Horn (P95) + degradação do ARI sob remoção de blocos/pilares e verificação visual via t-SNE.  
  ![Horn e Degradação ARI](validacoes/v4_pca_estresse/figuras/horn_e_degradacao_ari.png)
  ![t-SNE Diagnóstico](validacoes/v4_pca_estresse/figuras/tsne_diagnostico_nao_linear.png)

### Fase V5 — Multi-$K$ ($K=2..8$), DBSCAN/HDBSCAN, K-Medoids e GMM ([resumo](validacoes/v5_clusterizacao_multi_k_dbscan/resumo_v5_clusterizacao.md))
* **Tabelas:** [`evolucao_multi_k_perfis.csv`](validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/evolucao_multi_k_perfis.csv) | [`ativos_por_k2_a_k8.csv`](validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/ativos_por_k2_a_k8.csv) | [`ativos_silhueta_baixa.csv`](validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/ativos_silhueta_baixa.csv) | [`gap_statistic.csv`](validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/gap_statistic.csv) | [`dbscan_hdbscan_grid.csv`](validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/dbscan_hdbscan_grid.csv) | [`dbscan_ruido_vs_mahalanobis.csv`](validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/dbscan_ruido_vs_mahalanobis.csv) | [`kmedoids_e_gmm_covariancias.csv`](validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/kmedoids_e_gmm_covariancias.csv)
* **Gráficos:** ramificação dos clusters de $K=2$ a $K=8$ (*Clustree*), silhuetas individuais por cluster ($K=3..6$) e diagnóstico DBSCAN/HDBSCAN (*k-distance plot* e comparação com K-Means).  
  ![Clustree K2 a K8](validacoes/v5_clusterizacao_multi_k_dbscan/figuras/clustree_k2_a_k8.png)
  ![Silhuetas por Amostra](validacoes/v5_clusterizacao_multi_k_dbscan/figuras/silhuetas_por_amostra.png)
  ![DBSCAN k-distance e Clusters](validacoes/v5_clusterizacao_multi_k_dbscan/figuras/dbscan_kdistance_e_clusters.png)

### Fases V6–V7 — Paridade e Testes Automatizados ([resumo](validacoes/v6_paridade_e_testes/resumo_v6_v7_engenharia.md))
* **Tabelas e Relatórios:** [`paridade_ponto_unico_vs_batch.csv`](validacoes/v6_paridade_e_testes/tabelas/paridade_ponto_unico_vs_batch.csv) (erro máximo `0,0`) | [`paridade_batch_refatorado_vs_parquet.csv`](validacoes/v6_paridade_e_testes/tabelas/paridade_batch_refatorado_vs_parquet.csv) | [`test_report_unittest.txt`](validacoes/v6_paridade_e_testes/relatorios/test_report_unittest.txt) (`22/22 OK`)

---

## 4. Notebooks Executados (`notebooks/`)

* [`notebooks/02_eda_preparacao_transformacao.ipynb`](notebooks/02_eda_preparacao_transformacao.ipynb) — Pré-processamento, skewness, VIF, Hopkins, PCA e status OOD.
* [`notebooks/02_diagnostico_pca_storytelling.ipynb`](notebooks/02_diagnostico_pca_storytelling.ipynb) — Loadings, Biplot 2D e perfil dos quadrantes.
* [`notebooks/03_clusterizacao_kmeans_cenarios.ipynb`](notebooks/03_clusterizacao_kmeans_cenarios.ipynb) — Otimização de $K$, K-Means ($K=4$ e $K=5$), GMM `tied`, validação externa e exportação do Produto 1.
