# Resumo Executivo — Fase V5: Análise Multi-$K$ ($K=2..8$), DBSCAN/HDBSCAN, K-Medoids e GMM

## 1. Evolução K-Means ($K=2..8$) e Gap Statistic

A partir do espaço `DomainTransform v2 + StandardScaler + PCA (3 PCs)` ($n=106$ ativos), os resultados de [evolucao_multi_k_perfis.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/evolucao_multi_k_perfis.csv) e [gap_statistic.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/gap_statistic.csv) mostram:

| $K$ | Tamanhos dos Clusters | Silhueta | Gap ($B=100$) | Amostras Silhueta `< 0,10` |
| :---: | :--- | :---: | :---: | :---: |
| **2** | `48, 58` | 0,3721 | 0,4518 | — |
| **3** | `53, 11, 42` | **0,4106** | 0,6010 | 4 |
| **4** | `40, 15, 40, 11` | **0,3947** | 0,6564 | 9 |
| **5** | `34, 22, 11, 13, 26` | 0,3527 | **0,6900** (máx.) | 8 |
| **6** | `37, 20, 7, 6, 13, 23` | 0,3546 | 0,6554 | 10 |
| **7** | `7, 33, 20, 16, 19, 5, 6` | 0,3484 | 0,6333 | — |
| **8** | `30, 12, 5, 16, 20, 5, 6, 12` | 0,3490 | 0,6524 | — |

- **Gap Statistic (regra 1-SE):** Seleciona $K=1$ (`Gap(1) = 0,4756 >= Gap(2) - s_2 = 0,3967`), confirmando que a carteira SPP se distribui ao longo de um **gradiente urbano contínuo** sem ilhas isoladas por vácuo. O máximo absoluto do Gap ocorre em $K=5$ (`0,6900`), seguido de perto por $K=4$ (`0,6564`).
- **Escolha entre $K=3$ e $K=4$:** $K=3$ obtém a maior Silhueta (`0,4106`) e apenas 4 amostras com silhueta `< 0,10`, enquanto **$K=4$** mantém Silhueta próxima (`0,3947`), evita micro-clusters degenerados (menor grupo tem 11 ativos) e separa o extremo periférico de alta vulnerabilidade do miolo intermediário. A partir de $K \ge 6$, surgem grupos residuais de 5 a 7 ativos (ilustrado em [clustree_k2_a_k8.png](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/figuras/clustree_k2_a_k8.png)).

---

## 2. Protocolo DBSCAN & HDBSCAN (Densidade vs. Partição)

Resultados de [dbscan_hdbscan_grid.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/dbscan_hdbscan_grid.csv) e [dbscan_ruido_vs_mahalanobis.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/dbscan_ruido_vs_mahalanobis.csv):

- **DBSCAN (PCA 3D):** A melhor parametrização (`eps = 1,183`, `min_samples = 5`) identifica apenas **2 clusters**, classificando **13,21% da carteira como ruído (`-1`)**, com Silhueta sobre não-ruído de `0,4776`. Valores menores de `eps` fragmentam ou descartam > 40% da amostra; valores maiores fundem quase toda a carteira em 1 único componente conexo (*chaining*).
- **HDBSCAN (PCA 3D):** Com `min_cluster_size = 4` gera 3 clusters (`1,89%` ruído, Silhueta `0,3409`, `ARI = 0,2646` vs. K-Means $K=4$); com `mcs = 5` gera 2 clusters (`7,55%` ruído, Silhueta `0,4611`); com `mcs = 6` descarta `60,38%` como ruído e com `mcs >= 8` colapsa para **0 clusters** (`100%` ruído).
- **Auditoria de Ruído vs. Mahalanobis:** Os pontos marcados como `-1` por DBSCAN/HDBSCAN correspondem aos extremos periféricos ou centrais de alta distância (`Terminal Hidroviário Cantinho do Céu`, `Terminal Parelheiros`, `Cemitério de Parelheiros`, `Parada 14 Bis`, `Cemitério Dom Bosco`).
- **Conclusão sobre Densidade:** Métodos baseados em densidade não são adequados como modelo principal para o Produto 2 (Streamlit) porque (i) o espaço urbano é contínuo (sem vales de densidade zero), (ii) descartam ativos estratégicos como ruído (`-1`) e (iii) o DBSCAN não possui `.predict()` nativo para novos terrenos simulados.

---

## 3. K-Medoids (PAM) e GMM com Seleção de Covariância

Resultados de [kmedoids_e_gmm_covariancias.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/kmedoids_e_gmm_covariancias.csv):

- **K-Medoids ($K=4$):** Concordância elevada com K-Means (`ARI = 0,7498` com distância Euclidiana, Silhueta `0,3850`; `ARI = 0,8110` com distância L1). Ativos-âncora (medóides reais) em Euclidiana: `CEU Cidade Líder` (`id=36`), `Parque Dom Pedro II` (`id=64`), `Cemitério da Quarta Parada` (`id=9`) e `Terminal Parelheiros` (`id=92`).
- **GMM (Seleção de Covariância via BIC):** Os menores valores de BIC favorecem matrizes parcimoniosas: `tied` $K=3$ (`BIC = 1039,54`, Silhueta `0,4046`, `ARI = 0,9651` vs. K-Means $K=3$), `tied` $K=5$ (`BIC = 1041,26`), `spherical` $K=5$ (`BIC = 1042,44`), `tied` $K=4$ (`BIC = 1046,01`, `ARI = 0,8188`) e `spherical` $K=4$ (`BIC = 1049,36`, `ARI = 0,8947`).

---

## Arquivos Gerados
- [evolucao_multi_k_perfis.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/evolucao_multi_k_perfis.csv)
- [ativos_por_k2_a_k8.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/ativos_por_k2_a_k8.csv)
- [ativos_silhueta_baixa.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/ativos_silhueta_baixa.csv)
- [gap_statistic.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/gap_statistic.csv)
- [dbscan_hdbscan_grid.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/dbscan_hdbscan_grid.csv)
- [dbscan_ruido_vs_mahalanobis.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/dbscan_ruido_vs_mahalanobis.csv)
- [kmedoids_e_gmm_covariancias.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/tabelas/kmedoids_e_gmm_covariancias.csv)
- [clustree_k2_a_k8.png](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/figuras/clustree_k2_a_k8.png)
- [silhuetas_por_amostra.png](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/figuras/silhuetas_por_amostra.png)
- [dbscan_kdistance_e_clusters.png](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v5_clusterizacao_multi_k_dbscan/figuras/dbscan_kdistance_e_clusters.png)
