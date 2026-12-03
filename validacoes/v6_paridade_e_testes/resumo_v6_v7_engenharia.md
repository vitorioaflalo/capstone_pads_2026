# Resumo Executivo — Fases V6–V7: Engenharia, Paridade e Testes

## 1. Decisões V3–V5 aplicadas ao pipeline produtivo

| Fase | Decisão | Implementação |
| :-: | :--- | :--- |
| V3 | `DomainTransform v2` (ônibus linear) + `StandardScaler` | `src/models/transformers.py` |
| V4 | PCA com 3 PCs (PVE 81,06%) | `src/models/clustering.py` |
| V5 | K-Means K=4 (K=5 secundário), GMM `tied` K=4, K-Medoids K=4 | `src/models/clustering.py`, `artifacts/models/model_bundle.pkl` |

Resultado no modelo reconstruído: Silhueta K=4 = 0,393; clusters 40/40/15/11 (Polos de Alta Renda, Periferias, Extremos, Centralidade); VIF máximo 4,93 (renda), todos < 5; 1 ativo `FORA_DO_DOMINIO` (Terminal Água Espraiada), com `Cemitério Dom Bosco` dentro do domínio. Âncoras K-Medoids: CEU Cidade Líder, Parque Dom Pedro II, Cemitério da Quarta Parada e Terminal Parelheiros, as mesmas da V5.

## 2. Refatoração (V6.1 e V6.2)

- `src/etl/load_spatial.py`: fonte única das camadas, com `filtrar_operando` (`tx_situaca == 'OPERANDO'`), `load_alta_capacidade` e `load_cultura`. `consolidar_ibge.py` e `calcular_bacias_spp.py` passam a usá-lo.
- `src/features/calcular_bacias_spp.py`: `carregar_camadas()` (carga única), `calcular_features_bacias()` (batch, grade, simulação) e **`extrair_features_ponto(lat, lon, area_m2=0.0, camadas=None)`**. Suporta polígono real opcional (`geometry_fisica`, usado na V2.3).
- `src/models/clustering.py`: treino e batismo semântico centralizados. Os notebooks e `gerar_graficos_comparativos_clusters.py` agora importam daqui, sem a duplicação anterior.
- `src/models/inference.py`: `carregar_bundle`, `inferir_features`, `inferir_ponto` (cluster, probabilidades GMM, status OOD e 3 ativos reais mais próximos).
- `artifacts/models/model_bundle.pkl` (v2.0.0): schema de features, pré-processador, PCA, K-Means K=4 (e K=5 secundário), GMM `tied`, K-Medoids, detector OOD e matriz de referência dos 106 ativos.

## 3. Paridade — [paridade_ponto_unico_vs_batch.csv](tabelas/paridade_ponto_unico_vs_batch.csv)

- `extrair_features_ponto()` vs. `features_carteira_spp.parquet`, em 10 ativos × 34 colunas: **erro máximo 0,0** (tolerância 1e-4).
- Batch refatorado vs. parquet anterior, 106 ativos: diferença máxima 0,0 ([paridade_batch_refatorado_vs_parquet.csv](tabelas/paridade_batch_refatorado_vs_parquet.csv)). A refatoração não alterou nenhum valor.

## 4. Testes (V7) — [test_report_unittest.txt](relatorios/test_report_unittest.txt)

`python -m unittest discover -s tests -v`: **22 testes, OK (100%)**, contra 13 antes.
Novos testes:
- paridade do ponto único com o batch e filtro `OPERANDO`;
- `DomainTransform v2` (skew de ônibus em [-0,3; +0,3], monotonicidade);
- K-Medoids e batismo semântico;
- bundle (conteúdo, inferência ponta a ponta reproduzindo a carteira, status OOD, vizinhos ordenados).

Notebooks 02, 02-storytelling e 03 foram reexecutados uma única vez (via `ExecutePreprocessor`) após as mudanças de código, sem erros, e as figuras 09–11 foram regeneradas.

## 5. Pendências e observações

- `FutureWarning` do pandas em `groupby.apply` (`calcular_bacias_spp.py`): não afeta resultados.
- Os blocos numéricos do `README.md` anteriores à V3 (VIF, PVE etc.) foram atualizados apenas nos pontos alterados pelo `DomainTransform v2`.
- Commits e push para o GitHub não foram feitos.

## Arquivos
- [resumo da V2](../v2_geografico_maup/resumo_v2_geografico.md)
- [paridade_ponto_unico_vs_batch.csv](tabelas/paridade_ponto_unico_vs_batch.csv)
- [test_report_unittest.txt](relatorios/test_report_unittest.txt)
