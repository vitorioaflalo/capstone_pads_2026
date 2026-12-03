# Resumo Executivo — Fase V4: Testes de Estresse do PCA e Dimensão Ótima

## 1. Remoção em Bloco e Sequencial das Variáveis Mais Explicativas

Tomando como baseline o pipeline `DomainTransform v2 + StandardScaler + PCA(3 PCs) + K-Means(K=4)` (PVE = `81,04%`, Silhueta = `0,3947`, Bootstrap ARI = `0,8151`), os 6 cenários de estresse em [stress_remocao_top_variaveis.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v4_pca_estresse/tabelas/stress_remocao_top_variaveis.csv) mostram:

| Cenário | Variáveis Removidas | PVE | Silhueta | Bootstrap ARI | ARI vs. Completo | Ativos Trocados |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline Completo (7 vars)** | — | 81,04% | 0,3947 | 0,8151 | 1,0000 | 0 |
| **Sem Top-1 PC1** | `prop_area_con_comercial_iptu_15min` | 81,05% | 0,4073 | 0,8553 | **0,9459** | 2 |
| **Sem Top-2 PC1** (= Sem Comércio/Cultura) | + `densidade_equip_cultura_km2` | 86,48% | 0,3379 | 0,7386 | **0,7698** | 11 |
| **Sem Top-3 PC1** | + `dist_estacao_alta_cap_m` | 96,74% | 0,3171 | 0,6918 | **0,6380** | 17 |
| **Sem Pilar Socioeconômico** | `renda_media_15min` + `prop_pop_alta_vulnerabilidade_15min` | 86,82% | 0,3208 | 0,6733 | **0,4713** | 22 |
| **Sem Pilar Mobilidade** | `dist_estacao_alta_cap_m` + `densidade_pontos_onibus_km2` | 92,80% | 0,3179 | 0,6104 | **0,3751** | 39 |

- **Robustez à variável líder:** A remoção da variável de maior carga no $\text{PC}_1$ (`prop_area_con_comercial_iptu_15min`, loading `+0,451`) altera apenas **2 dos 106 ativos** (`ARI = 0,9459`).
- **Dependência dos três pilares:** A remoção simultânea de um pilar completo (especialmente Mobilidade, `ARI = 0,3751`, 39 trocas; ou Socioeconômico, `ARI = 0,4713`, 22 trocas) degrada substancialmente a partição, demonstrando que os três pilares carregam informação territorial complementar e não redundante.

---

## 2. Dimensão Ótima: Análise Paralela de Horn vs. 2, 3, 4 PCs e 7D Direto

Resultados de [comparativo_dimensoes_pca_e_horn.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v4_pca_estresse/tabelas/comparativo_dimensoes_pca_e_horn.csv):

- **Análise Paralela de Horn (1.000 simulações):** Retém **2 componentes** ($\text{PC}_1: \lambda = 3,3814 > P95 = 1,5272$; $\text{PC}_2: \lambda = 1,4501 > P95 = 1,3184$). O $\text{PC}_3$ ($\lambda = 0,8957$, PVE individual `12,67%`) fica abaixo do limiar de ruído P95 (`1,1727`).
- **Comparativo Prático (2 PCs vs. 3 PCs vs. 4 PCs vs. 7D):**
  - **2 PCs:** Maior Silhueta (`0,4432`), porém menor PVE (`68,37%`) e menor estabilidade Bootstrap (`ARI = 0,7003 ± 0,1939`), com 10 ativos trocados vs. 3 PCs (`ARI = 0,7940`).
  - **3 PCs (Baseline):** PVE de **`81,04%`**, maior estabilidade Bootstrap (`ARI = 0,8151 ± 0,1369` entre os não-whitened), associação externa significativa com `ppp_modali` (Cramér's $V = 0,2766$, $p = 0,0038$) e **concordância exata (`ARI = 1,0000`, 0 ativos trocados) com 4 PCs** (`89,03%` PVE).
  - **7D Direto (sem PCA):** Silhueta cai para `0,2678` (Davies-Bouldin `1,2701`) e Bootstrap ARI cai para `0,7522`.

**Recomendação:** Manter **3 PCs** no pipeline produtivo. Embora Horn P95 sugira 2 PCs, o 3º componente eleva a PVE de 68,4% para 81,0%, aumenta a estabilidade Bootstrap em +0,115 de ARI e estabiliza completamente a partição (0 trocas ao passar para 4 PCs).

---

## 3. Diagnóstico Não-Linear (t-SNE)

As projeções t-SNE (`perplexity = 10, 20, 30` em [tsne_diagnostico_nao_linear.png](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v4_pca_estresse/figuras/tsne_diagnostico_nao_linear.png)) mostram os clusters do K-Means ocupando regiões contínuas e coerentes no espaço não-linear, sem subgrupos isolados em anéis ou filamentos não capturados pela projeção linear do PCA.

---

## Arquivos Gerados
- [stress_remocao_top_variaveis.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v4_pca_estresse/tabelas/stress_remocao_top_variaveis.csv)
- [ativos_migrados_por_cenario_pca.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v4_pca_estresse/tabelas/ativos_migrados_por_cenario_pca.csv)
- [comparativo_dimensoes_pca_e_horn.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v4_pca_estresse/tabelas/comparativo_dimensoes_pca_e_horn.csv)
- [horn_e_degradacao_ari.png](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v4_pca_estresse/figuras/horn_e_degradacao_ari.png)
- [tsne_diagnostico_nao_linear.png](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v4_pca_estresse/figuras/tsne_diagnostico_nao_linear.png)
