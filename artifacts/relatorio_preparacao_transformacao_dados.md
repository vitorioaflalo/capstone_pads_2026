# Relatório Técnico de Preparação de Dados, Transformação por Domínio e PCA (Fase 3.1 — Revisado)

**Projeto:** Inteligência Territorial para Estruturação de Projetos — SP Parcerias (SPP) / Insper (Capstone)  
**Dataset Base:** `artifacts/spatial/features_carteira_spp.parquet` (106 ativos × 53 variáveis)  
**Artefatos Gerados:**
* `notebooks/02_eda_preparacao_transformacao.ipynb`
* `artifacts/models/preprocessor_pipeline.pkl` (`DomainTransform` + `StandardScaler`)
* `artifacts/models/ood_detector.pkl` (`OutOfDistributionDetector` via Mahalanobis)
* `artifacts/models/pca_preliminar.pkl`
* `artifacts/spatial/features_preparadas_carteira.parquet`
* `artifacts/figures/fig01..fig08`

---

## 1. Resumo das Revisões Metodológicas Incorporadas

1. **Correção Espacial e Remoção de Endogeneidade (P0.1 / P0.2 / P0.3):**
   * Alinhamento estrito entre numerador e denominador das densidades (`area_outer_coberta_sp_km2` vs. `area_coberta_sp_km2`).
   * Deduplicação espacial de pontos de ônibus ($< 35\text{ m}$) e contagem no anel de entorno estrito, eliminando a auto-contagem de até 48 baias internas nos 35 terminais da carteira (média de terminais caiu de 32,44 para 20,86 paradas/km², igualando os demais ativos em 20,43).
   * Filtro defensivo `tx_situaca == 'OPERANDO'` em Metrô e Trem.
2. **Seleção de 7 Features Cardinais e Atualizadas (P1.1 / P3.1):**
   * Substituição de `ipvs_medio_15min` (escala ordinal 1–6 e colinear com renda, VIF $> 11$) por `prop_pop_alta_vulnerabilidade_15min` (% cardinal de moradores em IPVS 5–6).
   * Substituição de `prop_quadras_comerciais_15min` (Uso do Solo 2021) por `prop_area_con_comercial_iptu_15min` (**IPTU 2026**, 3,92 milhões de imóveis agregados em 46.120 quadras fiscais).
   * `valor_m2_terreno_iptu_15min` (IPTU 2026) mantido como indicador descritivo e validação externa para evitar colinearidade com renda (VIF subiria para 14,9).
3. **Transformação Determinística por Domínio (P1.2):**
   * Substituição de `PowerTransformer(Yeo-Johnson)` livre — que estimava $\lambda = -3,78$ e saturava assintoticamente em novos terrenos — por `DomainTransform` (`log1p` e `sqrt`) + `StandardScaler`.
4. **Deduplicação Espacial no `fit`:**
   * Ajuste (`fit`) estritamente sobre as **105 coordenadas únicas** e projeção (`transform`) nos **106 ativos**.

---

## 2. Diagnóstico de Assimetria e Multicolinearidade (VIF)

| Variável | Transformação | Skew Bruto | Skew Pós-Transform | VIF |
| :--- | :--- | :---: | :---: | :---: |
| `densidade_demografica_hab_km2` | Linear + Z-Score | +0.28 | **+0.28** | **1.35** |
| `renda_media_15min` | log1p + Z-Score | +1.25 | **+0.47** | **4.93** |
| `prop_pop_alta_vulnerabilidade_15min` | sqrt + Z-Score | +1.72 | **+0.47** | **4.60** |
| `dist_estacao_alta_cap_m` | sqrt + Z-Score | +1.36 | **+0.36** | **1.76** |
| `densidade_pontos_onibus_km2` | log1p + Z-Score | +0.18 | **+0.18** | **2.21** |
| `prop_area_con_comercial_iptu_15min` | sqrt + Z-Score | +1.40 | **+0.72** | **3.59** |
| `densidade_equip_cultura_km2` | log1p + Z-Score | +2.48 | **+1.36** | **2.73** |

* **VIF Máximo:** **4.93** — todas as 7 variáveis abaixo do limiar moderado de $5,0$.

---

## 3. Auditoria Multivariada (Mahalanobis / Detector OOD) e Hopkins Corrigido

* **Limiares Qui-Quadrado ($df = 7$):** Alerta ($p = 0,01$): $D_M^2 = 18.48$ | Fora do Domínio ($p = 0,001$): $D_M^2 = 24.32$.
* **Carteira SPP:** 1 ativo(s) acima de $p = 0,001$ e 0 ativo(s) no intervalo $0,001 < p < 0,01$.
* **Estatística de Hopkins Corrigida (potência $d = 3$ sobre PCA 3D, $B = 200$):** **$H = 0.881 \pm 0.046$**, confirmando tendência real de agrupamento no subespaço ortogonal.

---

## 4. Resultados do PCA (3 Componentes = 81.1% da Variância)

* **PC1:** Autovalor $\lambda_1 = 3.37$ | PVE = **47.7%** | Acumulado = **47.7%**
* **PC2:** Autovalor $\lambda_2 = 1.46$ | PVE = **20.6%** | Acumulado = **68.3%**
* **PC3:** Autovalor $\lambda_3 = 0.90$ | PVE = **12.7%** | Acumulado = **81.1%**
* **PC4:** Autovalor $\lambda_4 = 0.57$ | PVE = **8.0%** | Acumulado = **89.1%**

### Matriz de Loadings (PC1 a PC3)

| Variável | PC1 | PC2 | PC3 |
| :--- | :---: | :---: | :---: |
| `densidade_demografica_hab_km2` | +0.085 | +0.610 | +0.602 |
| `renda_media_15min` | +0.400 | -0.463 | +0.271 |
| `prop_pop_alta_vulnerabilidade_15min` | -0.405 | +0.370 | -0.404 |
| `dist_estacao_alta_cap_m` | -0.413 | +0.056 | -0.024 |
| `densidade_pontos_onibus_km2` | +0.345 | +0.443 | +0.136 |
| `prop_area_con_comercial_iptu_15min` | +0.452 | +0.102 | -0.471 |
| `densidade_equip_cultura_km2` | +0.419 | +0.257 | -0.400 |

> **Nota Metodológica:** O K-Means e o GMM operam sobre $(\text{PC}_1, \text{PC}_2, \text{PC}_3)$ preservando a variância natural dos componentes (sem `whiten=True`). Isso implica que $\text{PC}_1$ tem peso proporcional ao seu autovalor ($\lambda_1 / \lambda_3 \approx 3.8\times$ em relação a $\text{PC}_3$ na distância euclidiana quadrática), escolha validada empiricamente (aplicar `whiten=True` degradou a Silhueta).
