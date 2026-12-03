# Resumo Executivo — Fase V3: Validação Sistemática de Normalizações e `DomainTransform v2`

## 1. Impacto da Correção `DomainTransform v2` (Remoção de `log1p` em Ônibus)

A remoção de `densidade_pontos_onibus_km2` de `LOG1P_COLS` (mantendo-a linear + Z-Score) corrigiu a sobre-transformação identificada na auditoria anterior, sem alterar `src/models/transformers.py` nesta etapa:

| Métrica | `DomainTransform v1 + Standard` (Atual) | `DomainTransform v2 + Standard` (Testado) |
| :--- | :---: | :---: |
| Assimetria (`skew`) de `densidade_pontos_onibus_km2` | **-0,9633** | **+0,1619** |
| Assimetria absoluta média (7 features) | 0,6608 | **0,5463** |
| Assimetria absoluta máxima (`max_abs_skew`) | 1,3641 | 1,3641 |
| Outliers Mahalanobis ($p < 0,001$) | 2 (`Cemitério Dom Bosco`; `Terminal Água Espraiada`) | **1** (`Terminal Água Espraiada`) |
| PVE (3 PCs) | 80,94% | **81,04%** |
| Silhueta ($K=4$) | 0,4023 | 0,3947 |
| Bootstrap ARI ($B=100$) | 0,8657 ± 0,1210 | 0,8151 ± 0,1369 |

- **Retorno ao domínio:** `Cemitério Dom Bosco` deixou de ser classificado como `FORA_DO_DOMINIO` ($p < 0,001$), confirmando que sua sinalização anterior era artefato da cauda esquerda criada pelo `log1p` em variável originalmente quase simétrica.
- **Concordância:** A partição $K=4$ entre `v1` e `v2` mantém alta concordância (`ARI = 0,8740`).

---

## 2. Benchmark de 10 Estratégias de Normalização

Principais resultados de [benchmark_normalizacoes.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v3_normalizacao/tabelas/benchmark_normalizacoes.csv) e [matriz_ari_normalizacoes.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v3_normalizacao/tabelas/matriz_ari_normalizacoes.csv):

- **Família Linear / Winsorizada (`StandardScaler_Puro`, `MinMaxScaler`, `Winsor_p2_p98`, `Winsor_p5_p95`):** Mantêm `max_abs_skew` elevado (entre `2,0747` e `2,4946`) e apresentam alta concordância com `DomainTransform_v2_Standard` (`ARI` entre `0,8302` e `0,8607`). Na extrapolação extrema de cultura (`20 /km²`), `StandardScaler_Puro` e `RobustScaler_Puro` explodem para `Z = 11,81` e `26,07`, enquanto a winsorização achata valores acima do percentil de corte.
- **`PowerTransformer (Yeo-Johnson)`:** Reduz a assimetria (`max_abs_skew = 0,3387`), mas apresenta menor estabilidade Bootstrap (`ARI = 0,7545`), menor Silhueta (`0,3612`) e saturação assintótica forte na extrapolação (`Z = 2,19` para 95% de comércio e `Z = 2,16` para cultura = 20/km²).
- **`QuantileTransformer (Normal)`:** Alcança a maior Silhueta aparente (`0,5374`), mas distorce a estrutura métrica original (`ARI = 0,2349` contra `DT_v2`), gera 4 alertas OOD artificiais ($p < 0,001$) e satura completamente no teto `5,199` para qualquer valor acima do máximo amostral.
- **`DomainTransform_v2_Robust`:** Eleva a PVE (`82,93%`), mas reduz a Silhueta (`0,3644`) e a estabilidade Bootstrap (`0,6816`).

**Veredito Técnico:** `DomainTransform_v2 + StandardScaler` é a estratégia recomendada por conciliar: (i) correção da assimetria de ônibus (`+0,1619`), (ii) preservação de monotonicidade sem saturação assintótica para o simulador Streamlit, (iii) eliminação do falso positivo OOD em `Cemitério Dom Bosco` e (iv) alta concordância com as alternativas lineares (`ARI > 0,83`).

---

## Arquivos Gerados
- [benchmark_normalizacoes.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v3_normalizacao/tabelas/benchmark_normalizacoes.csv)
- [matriz_ari_normalizacoes.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v3_normalizacao/tabelas/matriz_ari_normalizacoes.csv)
- [curvas_extrapolacao_normalizacoes.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v3_normalizacao/tabelas/curvas_extrapolacao_normalizacoes.csv)
- [heatmap_ari_e_extrapolacao.png](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v3_normalizacao/figuras/heatmap_ari_e_extrapolacao.png)
