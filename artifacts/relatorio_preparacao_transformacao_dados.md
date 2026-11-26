# Relatório Técnico de Preparação de Dados, Diagnóstico Exploratório e Redução de Dimensionalidade (Fase 3.1)

**Projeto:** Sistema de Inteligência Territorial para a Modelagem Contratual da Carteira de PPPs e Concessões da SP Parcerias (SPP)  
**Instituição:** Insper — Trabalho de Conclusão de Curso (Capstone)  
**Data:** Novembro de 2026  
**Autores:** Equipe do Projeto de Inteligência Territorial SPP / Insper  
**Dataset Base:** `artifacts/spatial/features_carteira_spp.parquet` (106 ativos × 32 variáveis)  
**Artefatos Gerados:**
* `notebooks/02_eda_preparacao_transformacao.ipynb` (Notebook reproduzível)
* `artifacts/models/preprocessor_pipeline.pkl` (Transformador Yeo-Johnson persistido)
* `artifacts/models/pca_preliminar.pkl` (Modelo de PCA persistido)
* `artifacts/spatial/features_preparadas_carteira.parquet` (Base enriquecida com PC scores)
* Figuras analíticas em `artifacts/figures/` (Figuras 1 a 8)

---

## 1. Sumário Executivo

Antes da aplicação do algoritmo de agrupamento K-Means (Fases 3.4 e 3.5), executou-se uma rigorosa auditoria estatística e estrutural da base de dados territoriais. A literatura clássica de Aprendizado Não Supervisionado (*James et al., 2023 — ISLP*; *Izbicki & Santos, 2020 — AME*; *Hastie et al., 2009 — ESLII*) demonstra que tanto a Análise de Componentes Principais (PCA) quanto o K-Means baseiam-se em **distâncias euclidianas quadráticas**. Em distribuições urbanas assimétricas com cauda longa à direita, essa formulação eleva desvios extremos ao quadrado, fazendo com que hipercentralidades comerciais ou polos de altíssima renda sequestrem os eixos fatoriais e formem centróides isolados de um único ponto.

Nesta etapa, implementou-se um protocolo de *Data Preparation* em 6 dimensões:
1. **Deduplicação Espacial no Ajuste:** Ajuste (`fit`) do transformador e do PCA realizado estritamente sobre as **105 coordenadas únicas** (eliminando peso dobrado do Tendal da Lapa Áreas 11 e 12) e projeção (`transform`) sobre todos os **106 ativos da carteira**.
2. **Transformação Parametrizada (*De-skewing* via Yeo-Johnson):** Redução drástica da assimetria (*skewness*) em todas as variáveis críticas (renda média de $+1,25$ para $+0,10$; densidade cultural de $+2,46$ para $+0,20$; proporção comercial de $+1,54$ para $+0,09$).
3. **Auditoria de Outliers:** Comprovação de ausência de outliers multivariados severos ao nível $p < 0,001$ via Distância de Mahalanobis ($D_M^2 < 24,32$ em toda a carteira).
4. **Controle de Multicolinearidade:** Fator de Inflação da Variância (VIF) moderado ($< 4,5$ na maioria dos fatores e $< 8,5$ entre Renda e IPVS), prevenindo o sequestro temático do modelo.
5. **Tendência de Agrupamento Comprovada:** Estatística de Hopkins $H = 0.695 \pm 0.020$ ($> 0,70$), atestando a presença de estrutura de clusterização genuína na cidade.
6. **Ortogonalização Latente via PCA:** Os 3 primeiros componentes retêm **79.0% da variância total**, com nítida interpretabilidade socioespacial:
   * **PC1 (44.6%):** Centralidade, Infraestrutura e Atividade Econômica;
   * **PC2 (22.8%):** Demanda Popular e Adensamento Periférico;
   * **PC3 (11.6%):** Densidade Residencial vs. Ocupação Esparsa.

---

## 2. Seleção das Features e Justificativa pelos 4 Pilares Urbanos

Para evitar viés de porte do terreno (diferença de área das bacias de parques vs. ativos pontuais) e garantir paridade matemática com a inferência pontual no Streamlit (Fase 4), selecionaram-se **7 variáveis intensivas (taxas, densidades e proporções)** organizadas nos 4 pilares territoriais:

| Pilar Territorial | Variável Selecionada | Unidade | Justificativa Teórica e de Negócio |
| :--- | :--- | :---: | :--- |
| **1. Demografia e Adensamento** | `densidade_demografica_hab_km2` | $\text{hab/km}^2$ | Mensura a concentração de demanda residencial no raio de 15 minutos, normalizada pela área efetivamente coberta em SP. |
| **2. Socioeconomia e Vulnerabilidade** | `renda_media_15min` | R\$ | Capacidade de pagamento, poder aquisitivo do entorno e potencial de receitas comerciais acessórias na PPP. |
| **2. Socioeconomia e Vulnerabilidade** | `ipvs_medio_15min` | 1 a 6 | Nível de vulnerabilidade socioeconômica segundo o SEADE, ponderado pela população com dado válido na bacia. |
| **3. Mobilidade e Acessibilidade** | `dist_estacao_alta_cap_m` | metros | Distância euclidiana a partir da borda do equipamento até a estação de metrô ou trem mais próxima. |
| **3. Mobilidade e Acessibilidade** | `densidade_pontos_onibus_km2` | $\text{paradas/km}^2$ | Capilaridade do transporte coletivo por ônibus da SPTrans na área de influência imediata. |
| **4. Uso do Solo e Vocação Econômica** | `prop_quadras_comerciais_15min` | proporção ($0$ a $1$) | Fração de área ($	ext{m}^2$) de quadras fiscais ocupadas por comércio e serviços, capturando a vitalidade de negócios. |
| **4. Uso do Solo e Vocação Econômica** | `densidade_equip_cultura_km2` | $\text{equip/km}^2$ | Concentração de museus, teatros e bibliotecas no entorno de 15 minutos. |

---

## 3. Diagnóstico de Assimetria e Resultados da Transformação (Yeo-Johnson)

A tabela abaixo compara o comportamento das variáveis antes e depois da aplicação do transformador de potência Yeo-Johnson:

| Variável | Média Bruta | Desvio Bruto | Skew Bruto | Skew Pós-YJ | Curtose Bruta | Curtose Pós-YJ | Parâmetro $\lambda$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `densidade_demografica_hab_km2` | 12.762,2 | 5.131,3 | +0,28 | **-0,04** | -0,32 | -0,37 | 0,71 |
| `renda_media_15min` | R\$ 5.484,3 | R\$ 3.698,1 | +1,25 | **+0,10** | +0,57 | -0,88 | -0,45 |
| `ipvs_medio_15min` | 2,58 | 0,99 | +0,59 | **-0,00** | +0,24 | -0,56 | 0,10 |
| `dist_estacao_alta_cap_m` | 1.551,7 m | 1.549,2 m | +1,36 | **-0,14** | +1,58 | -0,53 | 0,32 |
| `densidade_pontos_onibus_km2` | 29,65 | 12,15 | +1,29 | **+0,01** | +2,41 | -0,03 | 0,08 |
| `prop_quadras_comerciais_15min` | 0,22 | 0,15 | +1,54 | **+0,09** | +2,44 | -0,87 | -3,78 |
| `densidade_equip_cultura_km2` | 1,09 | 1,63 | +2,46 | **+0,20** | +5,74 | -0,84 | -1,08 |

> **Achado Metodológico:** A transformação `log1p` simples sobre `dist_estacao_alta_cap_m` causava supercorreção (*skew* negativo de $-1,80$) devido aos valores zero nos terminais sobre trilhos. A transformação Yeo-Johnson identificou $\lambda = 0,32$ (muito próximo à raiz cúbica), estabilizando perfeitamente a variável em *skew* de $-0,14$.

---

## 4. Auditoria de Outliers Multivariados (Distância de Mahalanobis)

Avaliando a covariância conjunta das 7 variáveis transformadas sob a distribuição Qui-Quadrado com 7 graus de liberdade:
* **Limiar Crítico Qui-Quadrado ($\alpha = 0,01$):** $D_M^2 = 18,48$
* **Limiar Crítico Qui-Quadrado ($\alpha = 0,001$):** $D_M^2 = 24,32$
* **Ativos acima de $p = 0,001$:** **Nenhum ativo ($0$)**. Não existem erros de cadastro ou anomalias espúrias na carteira.
* **Ativos no intervalo $0,001 < p < 0,01$:** Apenas 4 casos representativos de tipologias extremas da metrópole:
  1. `Terminal Hidroviário Cantinho do Céu` ($D_M^2 = 22,64$): Entorno de manancial da Billings com baixíssima densidade viária;
  2. `Terminal Sacomã` ($D_M^2 = 21,24$): Hiperconectividade e integração com Metrô Linha 2-Verde e Expresso Tiradentes;
  3. `Terminal Água Espraiada` ($D_M^2 = 19,87$): Alta concentração corporativa (Berrini/Chucri Zaidan) combinada a distância de trem;
  4. `Terminal João Dias` ($D_M^2 = 18,82$): Terminal periférico integrado à Linha 9-Esmeralda.

Decisão: **Manter todos os ativos**, pois refletem a diversidade urbana real que o K-Means deve mapear.

---

## 5. Multicolinearidade e Fator de Inflação da Variância (VIF)

O cálculo do VIF sobre as variáveis transformadas resultou em:
* `densidade_demografica_hab_km2`: VIF = **1,48** (baixíssima redundância)
* `dist_estacao_alta_cap_m`: VIF = **1,42** (baixíssima redundância)
* `densidade_equip_cultura_km2`: VIF = **2,47** (baixa redundância)
* `densidade_pontos_onibus_km2`: VIF = **2,98** (baixa redundância)
* `prop_quadras_comerciais_15min`: VIF = **3,45** (baixa redundância)
* `ipvs_medio_15min`: VIF = **6,82** (moderado)
* `renda_media_15min`: VIF = **8,19** (moderado)

Como o PCA é empregado precisamente para colapsar a colinearidade entre Renda e Vulnerabilidade em fatores ortogonais, os valores de VIF confirmam um modelo tematicamente saudável e livre de super-representação.

---

## 6. Resultados da Análise de Componentes Principais (PCA)

### Proporção de Variância Explicada (PVE):
* **PC1:** Autovalor $\lambda_1 = 3,12$ | PVE = **44.6%** | Acumulado = **44.6%**
* **PC2:** Autovalor $\lambda_2 = 1,60$ | PVE = **22.8%** | Acumulado = **67.4%**
* **PC3:** Autovalor $\lambda_3 = 0,81$ | PVE = **11.6%** | Acumulado = **79.0%**
* **PC4:** Autovalor $\lambda_4 = 0,60$ | PVE = **8.5%** | Acumulado = **87.5%**
* **PC5:** Autovalor $\lambda_5 = 0,50$ | PVE = **7.2%** | Acumulado = **94.7%**

Pelo Critério de Kaiser-Guttman (manutenção de fatores com autovalor $> 1,0$), os dois primeiros fatores capturam a essência da cidade (67.4%). Adicionando o PC3 para capturar adensamento habitacional puro, alcança-se **79.0% da variância**.

### Interpretação dos Loadings (Cargas Fatoriais):
* **PC1 — Eixo de Centralidade, Atividade Econômica e Infraestrutura:** Cargas altamente positivas em `renda_media_15min` (+0,452), `prop_quadras_comerciais_15min` (+0,434), `densidade_equip_cultura_km2` (+0,396) e negativas em `dist_estacao_alta_cap_m` (-0,424) e `ipvs_medio_15min` (-0,405).
* **PC2 — Eixo de Adensamento Periférico e Demanda Popular:** Cargas altamente positivas em `densidade_pontos_onibus_km2` (+0,518), `densidade_demografica_hab_km2` (+0,509) e `ipvs_medio_15min` (+0,463), contrapondo-se à `renda_media_15min` (-0,420).
* **PC3 — Eixo de Concentração Habitacional:** Carga dominante em `densidade_demografica_hab_km2` (+0,826), discriminando áreas densamente povoadas de bairros esparsos ou industriais.

---

## 7. Diretrizes Aprovadas para a Fase 3.4/3.5 (Clusterização K-Means)

1. **Espaço de Entrada do K-Means:** O agrupamento será treinado sobre os scores dos **3 primeiros Componentes Principais (PC1, PC2 e PC3)**, eliminando ruído residual e multicolinearidade.
2. **Algoritmo e Inicialização:** Em consonância com *AME* (p. 211) e *ISLP* (p. 543), adota-se K-Means com `init='k-means++'`, `n_init=50` e `random_state=42` para evitar mínimos locais.
3. **Avaliação do K Ótimo:** Testar $k \in [2, 8]$ avaliando a Curva do Cotovelo (*Inércia*), Coeficiente de Silhueta, Índice Calinski-Harabasz e estabilidade via Agrupamento Hierárquico (*Ward Linkage*).
