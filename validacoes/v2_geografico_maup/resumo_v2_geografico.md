# Resumo Executivo — Fase V2: Validação Geográfica e Sensibilidade Espacial

Script: [v2_validar_geografico_maup.py](../scripts/v2_validar_geografico_maup.py). Pipeline avaliado: `DomainTransform v2 + StandardScaler + PCA(3) + K-Means(K=4)`, ajustado nas 105 coordenadas únicas (Regime A) e projetado nos 106 ativos. As features de cada raio vêm de `calcular_features_bacias()` (mesmo código do batch produtivo).

## 1. Sensibilidade ao raio (MAUP) — [sensibilidade_raios_maup.csv](tabelas/sensibilidade_raios_maup.csv)

| Raio | PVE 3 PCs | Silhueta K=4 | Tucker médio | ARI vs 1.000 m | Ativos trocados |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 500 m | 75,5% | 0,255 | 0,986 | 0,338 | 40 |
| 800 m | 79,1% | 0,369 | 0,998 | **0,932** | 3 |
| **1.000 m** | 81,1% | 0,393 | 1,000 | 1,000 | 0 |
| 1.500 m | 83,7% | 0,441 | 0,971 | 0,802 | 8 |

- A **estrutura fatorial** (loadings) é estável em todos os raios (Tucker ≥ 0,97, acima do limiar de 0,95 de similaridade fatorial).
- A **partição em clusters** é estável entre 800–1.500 m (ARI ≥ 0,80), mas **colapsa em 500 m** (ARI = 0,34; Silhueta 0,26), onde as bacias ficam pequenas demais para capturar renda/vulnerabilidade. O raio de 1.000 m fica numa região estável, sem ser um artefato do raio.
- 45 ativos trocam de cluster em pelo menos um raio, 40 deles só em 500 m. Os mais instáveis (3 raios) é `Centro TEA`; com 2 raios: `Cemitério da Penha`, `CEU Parque Novo Mundo`, `Parque Jacintho Alberto`, `Terminal Vila Carrão` ([ativos_sensiveis_ao_raio.csv](tabelas/ativos_sensiveis_ao_raio.csv)).
- A Silhueta e o PVE crescem com o raio (suavização espacial), portanto não devem ser usados sozinhos para escolher o raio.

## 2. Autocorrelação espacial (I de Moran) — [moran_autocorrelacao.csv](tabelas/moran_autocorrelacao.csv)

Pesos kNN (k=5, padronizados por linha) sobre as 105 coordenadas únicas, 999 permutações. Todas as variáveis têm p = 0,001 (mínimo possível com 999 permutações).

- PC1: **I = 0,75**; PC2: 0,52; PC3: 0,46. Features: cultura 0,82, renda 0,75, comércio IPTU 0,71, vulnerabilidade 0,61, ônibus 0,55, densidade demográfica 0,35, distância a trilhos 0,32.
- Há forte dependência espacial, esperada porque bacias de 1 km se sobrepõem. Os clusters refletem em boa parte o gradiente centro–periferia. Isso reforça a leitura de "gradiente urbano contínuo" da V5 e é um argumento contra tratar os 106 ativos como amostra independente em inferência estatística.

## 3. Treino na carteira (A) vs. grade de SP (B) — [treino_cidade_vs_carteira.csv](tabelas/treino_cidade_vs_carteira.csv)

Grade regular de 2 km sobre a área urbanizada: 303 pontos, 290 com features completas.

| Métrica | Regime B (grade SP) |
| :--- | :---: |
| PVE 3 PCs | 83,4% |
| Tucker PC1 / PC2 / PC3 vs. Regime A | 0,931 / 0,852 / 0,704 |
| ARI A vs. B | **0,388** |
| Ativos que trocam de cluster | **37 de 106** |

- O PC1 se mantém (0,93), mas PC2 e PC3 mudam materialmente e a partição em 4 clusters **depende do espaço de treino**. Os clusters da carteira são relativos à própria carteira, que é concentrada em áreas centrais e consolidadas. Já a grade de SP está dominada pela periferia.
- **Implicação:** manter o Regime A no produto, porque o objetivo é comparar terrenos novos com a carteira SPP. Em contrapartida, os clusters não devem ser lidos como tipologia absoluta da cidade, e o status OOD (Mahalanobis, calibrado na carteira) é essencial para terrenos simulados fora do domínio.

## 4. Polígono real vs. círculo equivalente — [poligono_real_vs_circulo.csv](tabelas/poligono_real_vs_circulo.csv)

O cadastro de parques do GeoSampa (`GEOSAMPA_cadparcs`) só cobre parques. Foram comparados **5 ativos**: Ibirapuera, Lajeado, Eucaliptos, Jacintho Alberto e Jardim da Felicidade. **Dom Pedro II, Anhembi, Centro TEA, Terminal Pinheiros e Cantinho do Céu não têm polígono nessa fonte.** Cobri-los exigiria lotes/IPTU ou digitalização manual, o que fica como limitação.

Desvio percentual médio (e máximo absoluto) polígono vs. círculo:

| Variável | Média | Máx. abs. |
| :--- | :---: | :---: |
| Densidade demográfica | +4,1% | 13,1% |
| Renda média | +3,6% | 14,2% |
| Vulnerabilidade IPVS 5–6 | −2,9% | 22,9% |
| Distância a trilhos | 0,0% | 0,0% |
| Densidade de ônibus | +7,0% | 29,2% |
| Comércio IPTU | −4,4% | 32,0% |
| Densidade de cultura | −17,0% | 54,8% |

- Para glebas de poucos hectares o círculo equivalente é uma boa aproximação (≈ 6–10% de desvio médio absoluto). No Lajeado (≈ 17,5%) e nas variáveis de contagem, em especial **cultura** (poucas unidades por km²), o desvio é maior. Na amostra de controle a distância a trilhos não muda por construção (medida a partir do ponto).
- Amostra pequena (n = 5): é um indicativo, não um teste de hipótese.

## Conclusão

1. O raio de 1.000 m é defensável: a estrutura fatorial é estável e a partição é estável de 800 a 1.500 m. 500 m é inadequado.
2. A autocorrelação é alta (I de Moran até 0,82), confirmando a estrutura espacial dos clusters.
3. A tipologia depende do espaço de treino (ARI = 0,39 entre A e B), o que sustenta o Regime A com alerta OOD no Streamlit.
4. O círculo equivalente é aceitável para parques; a limitação é a falta de polígonos fora do cadastro de parques.

## Arquivos gerados
- [sensibilidade_raios_maup.csv](tabelas/sensibilidade_raios_maup.csv)
- [ativos_sensiveis_ao_raio.csv](tabelas/ativos_sensiveis_ao_raio.csv)
- [moran_autocorrelacao.csv](tabelas/moran_autocorrelacao.csv)
- [treino_cidade_vs_carteira.csv](tabelas/treino_cidade_vs_carteira.csv) e [treino_cidade_vs_carteira_resumo.csv](tabelas/treino_cidade_vs_carteira_resumo.csv)
- [poligono_real_vs_circulo.csv](tabelas/poligono_real_vs_circulo.csv)
- [comparativo_raios_e_regimes.png](figuras/comparativo_raios_e_regimes.png)
