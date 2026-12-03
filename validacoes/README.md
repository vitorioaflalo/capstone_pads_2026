# Diretório de Validações Metodológicas e Testes de Estresse (SPP / Insper)

Esta pasta centraliza **todos os scripts experimentais, tabelas, gráficos e resumos interpretativos** das validações metodológicas do projeto, mantendo a separação clara entre:
* `src/` e `artifacts/` $\rightarrow$ pipeline produtivo e artefatos finais (Produto 1 e Produto 2 / Streamlit);
* `validacoes/` $\rightarrow$ experimentos de validação, sensibilidade, testes de estresse e comparativos de modelos.

---

## Estrutura de Pastas

```text
validacoes/
├── README.md                                  # Este índice geral
├── scripts/                                   # Scripts executáveis de cada fase de validação
│   ├── v1_auditar_eda_cobertura.py            # Fase V1: cobertura IBGE/IPVS/IPTU por bacia e EDA por tipologia
│   ├── v2_validar_geografico_maup.py          # Fase V2: raios (500–1500m), I de Moran, Cidade vs Carteira, polígono real
│   ├── v3_validar_normalizacoes.py            # Fase V3: 7 normalizações, matriz ARI 7×7 e extrapolação
│   ├── v4_stress_test_pca.py                  # Fase V4: remoção Top-1/2/3 e pilares, Horn, 2 vs 3 vs 4 vs 7D e t-SNE
│   ├── v5_validar_multi_k_dbscan.py           # Fase V5: K=2..8 (Clustree), Gap Statistic, Silhuetas, DBSCAN/HDBSCAN, K-Medoids, GMM
│   └── v6_paridade_ponto_unico.py             # Fase V6: paridade extrair_features_ponto() vs. batch (106 ativos)
│
├── v1_eda_cobertura/                          # Outputs da Fase V1
│   ├── tabelas/
│   ├── figuras/
│   └── resumo_v1_eda.md
│
├── v2_geografico_maup/                        # Outputs da Fase V2
│   ├── tabelas/
│   ├── figuras/
│   └── resumo_v2_geografico.md
│
├── v3_normalizacao/                           # Outputs da Fase V3
│   ├── tabelas/
│   ├── figuras/
│   └── resumo_v3_normalizacao.md
│
├── v4_pca_estresse/                           # Outputs da Fase V4
│   ├── tabelas/
│   ├── figuras/
│   └── resumo_v4_pca.md
│
├── v5_clusterizacao_multi_k_dbscan/           # Outputs da Fase V5
│   ├── tabelas/
│   ├── figuras/
│   └── resumo_v5_clusterizacao.md
│
└── v6_paridade_e_testes/                      # Outputs das Fases V6 e V7 (paridade ponto único e testes)
    ├── tabelas/
    ├── relatorios/
    └── resumo_v6_v7_engenharia.md
```

---

## Status das Fases

| Fase | Pasta de Outputs | Escopo Principal | Status |
| :-: | :--- | :--- | :---: |
| **V1** | `v1_eda_cobertura/` | Cobertura censitária/IPTU por bacia, áreas zeradas, pares próximos e EDA por tipologia | Concluída ([resumo](v1_eda_cobertura/resumo_v1_eda.md)) |
| **V2** | `v2_geografico_maup/` | Sensibilidade de raios ($500 / 800 / 1000 / 1500\text{ m}$), I de Moran, Grade SP vs. Carteira, Polígono real | Concluída ([resumo](v2_geografico_maup/resumo_v2_geografico.md)) |
| **V3** | `v3_normalizacao/` | Benchmark de 7 normalizações, correção `DomainTransform v2` (ônibus), matriz ARI 7×7 e extrapolação | Concluída ([resumo](v3_normalizacao/resumo_v3_normalizacao.md)) |
| **V4** | `v4_pca_estresse/` | Análise Paralela de Horn, 2 vs. 3 vs. 4 vs. 7D, remoção Top-1/2/3 e pilares inteiros, t-SNE | Concluída ([resumo](v4_pca_estresse/resumo_v4_pca.md)) |
| **V5** | `v5_clusterizacao_multi_k_dbscan/` | Evolução K-Means $K=2..8$ (*Clustree*), Gap Statistic, Silhueta individual, DBSCAN/HDBSCAN, K-Medoids, GMM | Concluída ([resumo](v5_clusterizacao_multi_k_dbscan/resumo_v5_clusterizacao.md)) |
| **V6–V7** | `v6_paridade_e_testes/` | Paridade extrator ponto único vs. batch, `model_bundle.pkl` e relatório `unittest` | Concluída ([resumo](v6_paridade_e_testes/resumo_v6_v7_engenharia.md)) |


---

## Decisões Vencedoras Aplicadas ao Pipeline Produtivo (V6)

| Fase | Decisão | Onde foi aplicada |
| :-: | :--- | :--- |
| V2 | Raio 1.000 m mantido (estável de 800 a 1.500 m); Regime A (treino na carteira) + alerta OOD | `calcular_bacias_spp.py` (`WALK_DISTANCE_M`) |
| V3 | `DomainTransform v2` (ônibus linear) + `StandardScaler` | `src/models/transformers.py` |
| V4 | PCA com 3 componentes | `src/models/clustering.py` |
| V5 | K-Means K=4 (K=5 secundário), GMM `tied` K=4, K-Medoids K=4 (âncoras); DBSCAN/HDBSCAN descartados | `src/models/clustering.py` e `artifacts/models/model_bundle.pkl` |

Reprodução: `python validacoes/scripts/v2_validar_geografico_maup.py` e `python validacoes/scripts/v6_paridade_ponto_unico.py` (usar `$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'`).
