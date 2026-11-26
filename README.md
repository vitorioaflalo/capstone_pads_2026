# São Paulo Parcerias (SPP) - Inteligência Espacial e Vocação Territorial

Este projeto desenvolve uma metodologia de **Aprendizado Não Supervisionado** baseada na malha territorial de **Setores Censitários (IBGE / SEADE)** e camadas urbanas (**GeoSampa / SPTrans**) para tipificar e caracterizar equipamentos públicos da carteira da **São Paulo Parcerias (SPP)** (parques, mercados, terminais, CEUs) segundo a **vocação socioeconômica, demográfica e urbana do território** onde estão inseridos.

---

## 1. Estrutura do Repositório

```text
APLICACAO/
│
├── data/                                 # Dados GeoSampa, IBGE e SEADE
│   ├── consolidado_ibge/                 # Tabela consolidada dos 27.301 setores (CSV, Parquet, Dicionário)
│   ├── iptu/                             # Cadastro Imobiliário Fiscal da capital (IPTU_2026.csv)
│   ├── documentos/                       # Documentações analíticas e dicionários (.docx)
│   ├── demografia_setores/               # Censo 2022 (População e Domicílios)
│   ├── rendimento_responsavel/           # Censo 2022 (Renda do Responsável)
│   ├── alfabetizacao_setores/            # Censo 2022 (Alfabetização)
│   ├── raca_cor_setores/                 # Censo 2022 (Cor ou Raça)
│   ├── malha_setores/                    # Malha geográfica dos setores censitários
│   ├── ipvs/                             # IPVS 2022 por setor censitário
│   ├── metro/                            # Estações de Metrô (GeoSampa)
│   ├── trem/                             # Estações de Trem / CPTM (GeoSampa)
│   ├── onibus/                           # Paradas e pontos da SPTrans (GeoSampa)
│   ├── uso_predominante_solo/            # Quadras fiscais e percentuais de uso (2021)
│   ├── lotes_sp/                         # 96 shapefiles de lotes fiscais distritais
│   ├── equipamentos_cultura/             # Bibliotecas, Museus, Teatros e Parques
│   └── parcerias_lat_long.xlsx           # Carteira SPP: 106 Ativos em 24 Parcerias
│
├── notebooks/                            # Cadernos de Diagnóstico e Modelagem
│   ├── diagnostico_carteira_spp.ipynb    # Diagnóstico da Carteira SPP (106 Ativos em 24 Parcerias)
│   ├── validacao_consolidado_ibge.ipynb  # Auditoria dos 27.301 Setores Censitários (IBGE + SEADE)
│   ├── diagnostico_ipvs_2022.ipynb       # Diagnóstico do IPVS 2022 (Setores Censitários)
│   ├── diagnostico_transporte_metro.ipynb# Diagnóstico Metrô (Pontual)
│   ├── diagnostico_transporte_trem.ipynb # Diagnóstico Trem (Pontual / RMSP)
│   ├── diagnostico_transporte_onibus.ipynb # Diagnóstico Ônibus (Pontual / 22.5k paradas)
│   ├── diagnostico_uso_do_solo.ipynb     # Diagnóstico Quadras de Uso do Solo (55k)
│   ├── diagnostico_equipamentos_cultura.ipynb # Diagnóstico Cultura e Parques
│   └── diagnostico_lotes_e_iptu.ipynb    # Diagnóstico Lotes e IPTU 2026
│
├── src/                                  # Código-fonte da aplicação e pipeline
│   ├── etl/                              # Ingestão e padronização geodésica (EPSG:31983)
│   │   ├── consolidar_ibge.py            # Consolidador dos 27.301 setores censitários com GeoSampa
│   │   ├── load_spatial.py               # Loader e reprojetor geodésico SIRGAS 2000 UTM 23S
│   │   └── validar_consolidado_ibge.py   # Auditoria estatística de integridade cadastral
│   └── features/                         # Engenharia de Features e Agregação Espacial
│       ├── calcular_bacias_spp.py        # Pipeline de geração das Bacias de Demanda e Spatial Join
│       └── spatial_aggregation.py        # Primitivas de agregação espacial vetorial
│
├── artifacts/                            # Produtos e Datasets Gerados pelo Pipeline
│   ├── spatial/                          # Bacias vetoriais e matrizes consolidadas da carteira
│   │   ├── bacias_carteira_spp.geojson   # Polígonos das 106 Bacias de Demanda (15 min)
│   │   ├── features_carteira_spp.parquet # Matriz de Modelagem ML (106 linhas × 30 colunas)
│   │   └── features_carteira_spp.csv     # Matriz formatada para análise de negócio
│   └── models/                           # Modelos de Machine Learning (Scaler, PCA, K-Means)
│
├── tests/                                # Testes automatizados
├── requirements.txt                      # Dependências do projeto
└── README.md                             # Documentação metodológica e técnica
```

---

## 2. O Contexto do Negócio e Formulação Teórica

### 2.1. O Desafio de Negócio na SPP
Historicamente, as concessões e parcerias da **São Paulo Parcerias (SPP)** modelavam as premissas contratuais dos editais a partir de tipologias puramente construtivas (ex.: "todos os parques têm a mesma regra", "todos os mercados têm as mesmas metas"). Essa abordagem gerava distorções: um mercado na periferia de alta vulnerabilidade social opera em um ecossistema econômico radicalmente diferente de um mercado no centro expandido cercado por alta renda e transporte sobre trilhos.

O objetivo deste projeto é tipificar a carteira não pela engenharia física do prédio, mas pela **"vocação matemática do território que o cerca"**, entregando:
1. **Produto 1 (Diagnóstico da Carteira Atual):** Radiografia e clusterização dos 106 ativos existentes em perfis socioespaciais objetivos.
2. **Produto 2 (Motor de Inferência / Web App Streamlit):** Simulador preditivo em tempo real para novos terrenos e projetos de concessão.

---

## 3. Metodologia de Bacias de Demanda: Ponto vs. Polígono e o Efeito Centróide

### 3.1. O Conceito de Bacia de Demanda (A "Cidade de 15 Minutos")
A **Bacia de Demanda** (*catchment area*) delimita a população e as atividades urbanas situadas a uma distância caminhável do equipamento público:
* Em velocidade urbana média de pedestre (**4,8 km/h**), uma pessoa percorre cerca de **1.200 metros** na malha de ruas em **15 minutos**.
* Considerando o fator de sinuosidade viária da capital paulista (~1,2), adota-se um raio de alcance calibrado de **$D_{walk} = 1.000\text{ metros}$**.

### 3.2. O Desafio Teórico do "Efeito Centróide" (*Edge-Effect*)
* **Ativos Compactos:** Em quiosques, bibliotecas ou mercados de bairro (1.000 a 5.000 $m^2$), a coordenada pontual é uma aproximação quase perfeita dos acessos na calçada.
* **Grandes Glebas (Ex: Parque Ibirapuera com 1,58 milhão de $m^2$ ou Parque do Carmo com 1,12 milhão de $m^2$):** Se a isócrona for gerada a partir do centróide geométrico central, o cidadão gastaria até 10 dos seus 15 minutos apenas para cruzar a área interna até os portões. O resultado seria o **"paradoxo do setor desabitado"**: a bacia ficaria contida dentro do miolo do parque (onde ninguém reside), afirmando falsamente que o equipamento possui "população zero e renda zero".

### 3.3. Solução Metodológica: Ponto + Raio Equivalente Paramétrico
Para manter consistência metodológica e assegurar **paridade absoluta entre o modelo treinado e a ferramenta de inferência (App Streamlit)**, adota-se o cálculo paramétrico do **Raio Equivalente ($R_{offset}$)**:

$$R_{offset} \approx \sqrt{\frac{\text{Área Declarada ($m^2$)}}{\pi}}$$

* **Ativos Pequenos ($R_{offset} \le 30\text{ m}$):** Deslocamento negligenciável, a bacia é o círculo completo de raio $1.000\text{ m}$.
* **Grandes Glebas ($R_{offset} > 30\text{ m}$):** 
  * **Limite Externo:** $R_{outer} = R_{offset} + 1.000\text{ m}$ (expande a caminhada para além do perímetro real do terreno).
  * **Subtração do Miolo da Gleba:** Subtrai-se a geometria interna do terreno ($R_{inner} = R_{offset}$), transformando a bacia em um polígono anelar (anel de entorno imediato). Dessa forma, a população, a renda e o comércio mensurados são **exatamente os dos bairros que margeiam o equipamento**.
  * **Ativos sem área declarada:** Adota-se $R_{offset} = 0\text{ m}$.

```text
       ┌──────────────────────────────────────────────┐
       │             Bacia de Demanda                 │
       │    (15 min de caminhada a partir da borda)   │
       │                                              │
       │               ┌──────────────┐               │
       │               │   Miolo da   │               │
       │               │    Gleba     │               │
       │       ◄───────┤ (Subtraído)  ├───────►       │
       │      1.000 m  │ (R_offset)   │  1.000 m      │
       │               └──────────────┘               │
       │                                              │
       └──────────────────────────────────────────────┘
```


• ![Foto](grandes_glebas.jpeg)

---

## 4. Engenharia de Features e o Processo de Cálculo Espacial

O pipeline implementado em `src/features/calcular_bacias_spp.py` executa o cálculo de forma automatizada e vetorial em 6 etapas:

### 4.1. Reprojeção Geodésica Unificada (`EPSG:31983`)
Todas as bases (WGS84, SAD69 ou SIRGAS 2000 geográfico) são reprojetadas para o sistema métrico oficial da Prefeitura de São Paulo: **SIRGAS 2000 / UTM Zone 23S (`EPSG:31983`)**, permitindo cálculos euclidianos de distância em metros e áreas em $m^2$.

### 4.2. Interpolação Proporcional por Área (*Area-Weighted Overlay*) e Tratamento de Sigilo Estatístico / Divisas
Os setores censitários do IBGE e do SEADE não coincidem com os perímetros circulares das bacias. A interpolação proporcional calcula a fração exata de intersecção:

$$f_{i, k} = \frac{\text{Área}(\text{Setor}_i \cap \text{Bacia}_k)}{\text{Área}(\text{Setor}_i)}$$

Para cada variável censitária:
* **População Total da Bacia:** 
  $$\text{Pop}_{k} = \sum_{i} \left( \text{População}_i \times f_{i, k} \right)$$
* **Área Efetivamente Coberta em SP (`area_coberta_sp_km2`) e Correção de Divisa Municipal (*Boundary Effect*):**
  Equipamentos situados próximos aos limites municipais de São Paulo (ex.: *Terminal Campo Limpo* na divisa com Taboão da Serra, *Cemitério Dom Bosco* na divisa com Caieiras, *Cemitério do Lajeado* na divisa com Ferraz de Vasconcelos) têm parte do seu buffer geométrico projetada sobre municípios vizinhos (onde a base municipal de SP não possui polígonos). Para não subestimar a densidade tratando o município vizinho como área desabitada, a área efetiva mapeada na bacia é calculada por:
  $$\text{Área Coberta}_{k} = \sum_{i} \text{Área}(\text{Setor}_i \cap \text{Bacia}_k)$$
* **Densidade Demográfica Efetiva:**
  $$\text{Densidade}_{k} = \frac{\text{Pop}_{k}}{\text{Área Coberta}_k \text{ (em km}^2\text{)}}$$
* **Ponderação com Máscara de População Válida (Correção do Sigilo Estatístico IBGE `"X"` / `NaN`):**
  No Censo 2022, setores censitários com contagens muito baixas em determinadas características (ex.: quase zero analfabetos em setores de alta renda como Pinheiros, Santo Amaro e Moema) têm seus valores omitidos com `"X"` (`NaN`) por sigilo estatístico do IBGE. Se o numerador somasse apenas os setores válidos e o denominador usasse a população total $\text{Pop}_k$, bairros nobres sofreriam queda artificial nas taxas. Por isso, **toda variável relativa/média $Y$** (Renda, IPVS, Alfabetização, Raça/Cor e Faixas Etárias) é ponderada estritamente pela população dos setores onde $Y_i$ é válido ($i \in V_Y$):
  $$\bar{Y}_{k} = \frac{\sum_{i \in V_Y} \left( Y_i \times \text{Pop}_{i, k} \right)}{\sum_{i \in V_Y} \text{Pop}_{i, k}}$$

### 4.3. Agregação Vetorial de Infraestrutura Urbana e Uso do Solo (GeoSampa)
Para evitar que o furo central da "rosquinha" (`poly_inner`) exclua estações de metrô/trem, pontos de ônibus ou museus/bibliotecas localizados **dentro do próprio equipamento** (como as paradas internas dos Terminais de Ônibus, a estação integrada ao *Terminal João Dias* / *Sacomã* / *Vila Prudente* ou os 8 museus situados no interior do *Parque do Ibirapuera*), as camadas pontuais de acesso e cultura são avaliadas sobre o **polígono externo completo (`geometry_outer` $= R_{\text{offset}} + 1.000\text{ m}$)**:
1. **Transporte de Alta Capacidade (Metrô e Trem):**
   * **Oferta de Linhas-Estação na Bacia (`qtd_estacoes_alta_cap_15min`):** Contagem de pontos de estações em operação (`tx_situaca = OPERANDO`) situados no raio de 15 minutos. Como o GeoSampa registra um ponto por linha nas estações de transferência (ex.: *Luz*, *Brás*, *Sé*, *Pinheiros*, *Santo Amaro*), a métrica pondera naturalmente a conectividade nodal pelo número de linhas de trilhos disponíveis.
   * **Distância métrica até a borda física do equipamento (`dist_estacao_alta_cap_m`):** Calculada via árvore espacial KD-Tree descontando o raio interno do equipamento, evitando penalizar parques de grande porte pela caminhada interna:
     $$D_{\text{borda}, k} = \max\left(0,\; D(\text{Centróide}_k, \text{Estação mais próxima}) - R_{\text{offset}, k}\right)$$
2. **Transporte por Ônibus (SPTrans):**
   * Contagem exata de paradas de ônibus em `geometry_outer` (`qtd_pontos_onibus_15min`, incluindo as plataformas internas dos próprios terminais) e densidade efetiva de paradas por $\text{km}^2$ (`densidade_pontos_onibus_km2` $= \frac{\text{Paradas}_k}{\text{Área Coberta}_k}$).
3. **Equipamentos Culturais (Museus, Teatros e Bibliotecas):**
   * Contagem de equipamentos culturais em `geometry_outer` (`qtd_equipamentos_cultura_15min`, preservando equipamentos internos a Parques e CEUs) e densidade cultural por $\text{km}^2$ (`densidade_equip_cultura_km2` $= \frac{\text{Equipamentos}_k}{\text{Área Coberta}_k}$).
4. **Uso Predominante do Solo por Área de Quadra Fiscal (Atividade Comercial e Serviços):**
   * Em vez de contar o número bruto de quadras (o que atribuiria o mesmo peso a um quarteirão residencial de $1.000\text{ m}^2$ e a um complexo comercial de $80.000\text{ m}^2$), realiza-se a intersecção poligonal (`gpd.overlay`) das quadras fiscais com a bacia e calcula-se a **proporção exata de área ($\text{m}^2$)** ocupada por Comércio e Serviços Horizontal/Vertical (`prop_quadras_comerciais_15min`):
     $$\text{Proporção Comercial}_{k} = \frac{\sum \text{Área}(\text{Quadra Comercial}_j \cap \text{Bacia}_k)}{\sum \text{Área}(\text{Quadra Total}_j \cap \text{Bacia}_k)}$$

---

## 5. Outputs Produzidos pelo Pipeline

| Arquivo | Formato | Dimensões | Finalidade |
| :--- | :--- | :--- | :--- |
| `artifacts/spatial/bacias_carteira_spp.geojson` | GeoJSON Vetorial (`EPSG:31983`) | 106 geometrias poligonais | Renderização em mapas interativos (Folium, QGIS, Streamlit) |
| `artifacts/spatial/features_carteira_spp.parquet` | Apache Parquet Tabular | 106 linhas × 32 colunas | Base cadastral completa com variáveis censitárias e infraestrutura |
| `artifacts/spatial/features_carteira_spp.csv` | CSV formatado (pt-BR / `;`) | 106 linhas × 32 colunas | Relatório de negócio e auditoria da diretoria da SPP |
| `artifacts/spatial/features_preparadas_carteira.parquet` | Apache Parquet Tabular | 106 linhas × 43 colunas | Dataset pós-Yeo-Johnson com os scores das 7 dimensões do PCA e clusters K4/K5 |
| `artifacts/spatial/features_clusterizadas_spp.parquet` | Apache Parquet Tabular | 106 linhas × 17 colunas | **Produto 1 SPP:** Matriz final de tipologias territoriais para as 24 Parcerias |
| `artifacts/spatial/features_clusterizadas_spp.csv` | CSV formatado (pt-BR / `;`) | 106 linhas × 17 colunas | Relatório gerencial com labels, métricas brutas e perfis de PPP |
| `artifacts/models/preprocessor_pipeline.pkl` | Scikit-Learn Model (`joblib`) | 7 features | Pipeline de transformação Yeo-Johnson ajustado nas 105 coordenadas únicas |
| `artifacts/models/pca_preliminar.pkl` | Scikit-Learn Model (`joblib`) | 7 componentes | Modelo de PCA ajustado (79,0% de variância acumulada em 3 componentes) |
| `artifacts/models/kmeans_k4.pkl` | Scikit-Learn Model (`joblib`) | K=4 clusters | Modelo K-Means calibrado (campeão de parcimônia estatística, Davies-Bouldin 0,871) |
| `artifacts/models/kmeans_k5.pkl` | Scikit-Learn Model (`joblib`) | K=5 clusters | Modelo K-Means calibrado (campeão de granularidade de negócio e políticas públicas) |
| `notebooks/02_eda_preparacao_transformacao.ipynb` | Jupyter Notebook Executado | 6 seções analíticas | Auditoria estatística, gráficos Antes vs. Depois e testes formais |
| `notebooks/02_diagnostico_pca_storytelling.ipynb` | Jupyter Notebook Executado | 11 seções de narrativa | Storytelling completo dos resultados do PCA, tabelas de quadrantes e estresse de borda |
| `notebooks/03_clusterizacao_kmeans_cenarios.ipynb` | Jupyter Notebook Executado | 13 seções analíticas | Storytelling completo do K-Means: comparação rigorosa K=4 vs K=5, mapas e diretrizes PPP |
| `README_OUTPUTS_PCA.md` | Documento Markdown | Síntese de resultados | Relatório executivo com foco em resultados do PCA, tabelas de quadrantes e diretrizes de PPP |
| `artifacts/relatorio_preparacao_transformacao_dados.md` | Relatório Técnico Executivo | Markdown estruturado | Síntese metodológica, tabelas de Skew/VIF e fundamentação teórica |
| `artifacts/figures/fig01_distribuicoes_antes_depois_transformacao.png` | Imagem PNG (300 DPI) | 7 variáveis × 2 painéis | Histogramas com KDE Antes vs. Depois da transformação |
| `artifacts/figures/fig02_qqplots_normalidade.png` | Imagem PNG (300 DPI) | 7 variáveis × 2 painéis | Gráficos Quantil-Quantil (Q-Q Plots) de normalidade |
| `artifacts/figures/fig03_boxplots_outliers.png` | Imagem PNG (300 DPI) | 2 painéis comparativos | Boxplots univariados Z-Score Bruto vs. Pós-Transformação |
| `artifacts/figures/fig04_mahalanobis_dist.png` | Imagem PNG (300 DPI) | Gráfico de dispersão | Distância de Mahalanobis multivariada vs. limiares $\chi^2$ (p=0.01 e p=0.001) |
| `artifacts/figures/fig05_matriz_correlacao_pearson_spearman.png` | Imagem PNG (300 DPI) | 2 heatmaps | Matrizes de correlação linear (Pearson) e monotônica (Spearman) |
| `artifacts/figures/fig06_vif_features.png` | Imagem PNG (300 DPI) | Gráfico de barras horizontais | Fator de Inflação da Variância (VIF) de cada dimensão analítica |
| `artifacts/figures/fig07_scree_plot_pve.png` | Imagem PNG (300 DPI) | Gráfico duplo barras/linha | Scree Plot com PVE individual e acumulado do PCA |
| `artifacts/figures/fig08_pca_biplot_2d.png` | Imagem PNG (300 DPI) | Biplot 2D | Projeção espacial (PC1 vs. PC2) com vetores de carga e ativos emblemáticos |
| `artifacts/figures/fig09_clusters_pca_k4_vs_k5.png` | Imagem PNG (300 DPI) | Comparativo 2 painéis | Dispersão PCA 2D com Convex Hulls e centróides K=4 vs. K=5 |
| `artifacts/figures/fig10_mapa_espacial_sao_paulo_k4_vs_k5.png` | Imagem PNG (300 DPI) | Comparativo 2 painéis | Mapa geográfico municipal de São Paulo com os 106 ativos coloridos por cluster |
| `artifacts/figures/fig11_heatmap_perfis_centroides_k4_vs_k5.png` | Imagem PNG (300 DPI) | 2 heatmaps Z-score | Radiografia multivariada padronizada dos centróides K=4 e K=5 |

### Dicionário das Principais Colunas Analíticas Extraídas:
* `id_ativo`, `ppp`, `Parceria`, `ppp_modali`, `ppp_invest`: Metadados cadastrais e contratuais.
* `area_declarada_m2`, `r_offset_m`, `area_bacia_km2`, `area_coberta_sp_km2`: Métricas geométricas da gleba, do raio de expansão, da bacia bruta e da área efetivamente coberta em SP.
* `populacao_15min`: Habitantes residentes na bacia de 15 minutos a pé.
* `densidade_demografica_hab_km2`: Densidade habitacional efetiva da vizinhança imediata ($\text{hab/km}^2$).
* `renda_media_15min`: Rendimento nominal médio dos responsáveis por domicílio na vizinhança.
* `ipvs_medio_15min` / `ipvs_moda_15min`: Índice Paulista de Vulnerabilidade Social médio e predominante (escala 1 a 6).
* `taxa_alfabetizacao_15min`, `pct_preta_ou_parda_15min`, `pct_criancas_15min`, `pct_idosos_15min`: Indicadores demográficos ponderados pela população válida.
* `qtd_estacoes_alta_cap_15min` / `dist_estacao_alta_cap_m`: Conectividade sobre trilhos (Metrô/CPTM) e distância a partir da borda do ativo.
* `qtd_pontos_onibus_15min` / `densidade_pontos_onibus_km2`: Capilaridade do sistema de ônibus da SPTrans.
* `qtd_equipamentos_cultura_15min` / `densidade_equip_cultura_km2`: Oferta cultural no entorno de 15 minutos.
* `prop_quadras_comerciais_15min`: Vitalidade econômica e vocação de comércio/serviços do entorno.

---

## 6. Diretrizes Metodológicas de Preparação e Transformação de Dados (Fase 3)

Antes da aplicação da Análise de Componentes Principais (PCA) e do algoritmo de clusterização K-Means, o pipeline adota práticas rigorosas de *Data Preparation* e *Feature Transformation*, fundamentadas na literatura de referência do projeto:
* **James et al. (2023)** — *An Introduction to Statistical Learning with Applications in Python (ISLP)*, Capítulo 12 (*Unsupervised Learning*);
* **Izbicki & Santos (2020)** — *Aprendizado de Máquina: uma abordagem estatística (AME)*, Capítulos 10 (*Redução de Dimensionalidade*) e 11 (*Agrupamento*);
* **Hastie, Tibshirani & Friedman (2009)** — *The Elements of Statistical Learning (ESLII)*, Capítulo 14;
* **Fundação SEADE (2022)** — *Anexo Metodológico do Índice Paulista de Vulnerabilidade Social (IPVS 2022)*.

### 6.1. Decisões Estruturais de Seleção e Engenharia de Variáveis

#### A. Manutenção da Geometria em Anel ("Rosquinha") combinada ao uso de Densidade ($\text{hab/km}^2$) no Modelo
* **A Geometria da Rosquinha é mantida integralmente:** Para equipamentos de grande porte (como o Parque Ibirapuera), o polígono em anel (*annular buffer*) de $1.000\text{ m}$ projetado a partir da borda do parque para fora (descontando a área interna vazia do parque) é indispensável para capturar os reais quarteirões vizinhos que estão a 15 minutos a pé dos portões.
* **Por que usar Densidade ($\text{hab/km}^2$ da rosquinha) em vez da População Absoluta (`populacao_15min`) dentro do PCA/K-Means?**
  1. Como a cerca externa de um parque de grande porte tem um perímetro muito extenso, o anel de $1.000\text{ m}$ de espessura ao seu redor abrange uma área líquida de cidade muito superior (até $6,89\text{ km}^2$) à de um círculo de $1.000\text{ m}$ ao redor de um equipamento pontual ($3,14\text{ km}^2$).
  2. Se utilizássemos a contagem absoluta de moradores (`populacao_15min`) ou de pontos de ônibus (`qtd_pontos_onibus_15min`) na matriz do PCA, parques grandes teriam seus números inflados em mais de $2\times$ simplesmente pelo comprimento de sua cerca, confundindo o **porte físico do terreno** com o **adensamento real do bairro**.
  3. Ao dividir a população capturada na rosquinha pela área líquida da própria rosquinha ($\text{densidade\_demografica\_hab\_km2} = \frac{\text{Pop}_{\text{rosquinha}}}{\text{Área}_{\text{rosquinha}}}$), preservamos 100% da precisão geográfica do recorte em anel e neutralizamos a distorção de área.
  4. **Paridade com o Produto 2 (App Streamlit):** Quando um usuário clicar em uma coordenada (Lat/Long) no mapa interativo para avaliar um novo terreno, a bacia gerada será pontual ($3,14\text{ km}^2$). O uso de variáveis intensivas (taxas, densidades, médias e proporções) garante compatibilidade matemática perfeita entre o treinamento na carteira atual e a inferência em novos pontos. A população absoluta (`populacao_15min`) permanece na tabela final como indicador descritivo do volume de demanda de cada cluster.

#### B. Exclusão da Moda Discreta do IPVS (`ipvs_moda_15min`) e Manutenção da Média Contínua (`ipvs_medio_15min`)
* O IPVS original classifica setores censitários em categorias ordinais discretas de 1 a 6. A extração da moda (`ipvs_moda_15min`) gera uma variável em degraus inteiros (concentrada nos valores 2 e 3 na carteira da SPP), o que introduz descontinuidades artificiais no cálculo de variância do PCA e na distância euclidiana do K-Means.
* Por essa razão, descartamos `ipvs_moda_15min` da matriz de modelagem e utilizamos exclusivamente métricas contínuas ponderadas pela população/domicílios da bacia (`ipvs_medio_15min` e `prop_domicilios_vulneraveis_15min`), que refletem com sensibilidade contínua a transição socioeconômica do território.

#### C. Tratamento de Ativos Co-localizados (Deduplicação Espacial no `fit`, Preservação Total no `predict`)
* A auditoria espacial identificou ativos distintos que compartilham exatamente a mesma coordenada geográfica (distância = $0,0\text{ m}$), como os lotes `Centro Cultural Tendal da Lapa - Área 11` e `Centro Cultural Tendal da Lapa - Área 12`.
* Conforme demonstrado na formulação do PCA (*AME*, Cap. 10) e do algoritmo de Lloyd para o K-Means (*AME*, Cap. 11; *ISLP*, Cap. 12), cada linha na matriz de treino possui peso amostral $1/n$. Manter linhas com coordenadas idênticas durante o ajuste (`fit`) atribuiria peso dobrado àquele endereço específico no cálculo da matriz de covariância e na atração gravitacional dos centróides.
* **Regra de ouro adotada:** O ajuste (`fit`) do pipeline (`Transformação -> StandardScaler -> PCA -> KMeans`) é realizado estritamente sobre as **105 coordenadas geográficas únicas**, e a projeção/classificação (`transform` e `predict`) é aplicada sobre todos os **106 ativos da carteira**, garantindo zero viés estatístico e 100% de completude cadastral.

### 6.2. Tratamento de Assimetria (*Skewness*), Outliers e Multicolinearidade

1. **Correção de Assimetria Positiva (*De-skewing*):**
   * O PCA maximiza a variância $\text{Var}(Z_m)$ e o K-Means minimiza a soma dos quadrados intra-cluster $W(C_k)$ usando distância euclidiana quadrática (*ISLP*, p. 512–530). O `StandardScaler` iguala médias e desvios-padrão, mas **não corrige assimetria (*skewness*)**.
   * Variáveis de cauda longa à direita — como `renda_media_15min` (*skew* = 1,21), `dist_estacao_alta_cap_m` (*skew* = 1,32), `prop_quadras_comerciais_15min` (*skew* = 1,34), `qtd_estacoes_alta_cap_15min` (*skew* = 1,88) e `qtd_equipamentos_cultura_15min` (*skew* = 2,33) — passam por transformação monotônica logarítmica (`np.log1p`) ou `Yeo-Johnson` antes da padronização Z-Score, evitando que hipercentralidades (ex.: Sé/República) sequestrem os componentes principais.
2. **Diagnóstico e Controle de Outliers:**
   * Inspeção univariada via amplitude interquartil (**IQR de Tukey**) e desvio absoluto mediano (**MAD**), combinada à detecção multivariada via **Distância de Mahalanobis** e avaliação de **Winsorização** nos extremos (seguindo a referência metodológica do *IPVS 2022 / SEADE*, p. 4).
3. **Controle de Multicolinearidade e Prevenção ao "Sequestro de Variância" por Super-Representação Temática (*ESLII*, Cap. 14; *AME*, Cap. 10):**
   * Após a padronização pelo `StandardScaler`, cada variável recebe variância unitária ($\sigma^2 = 1,0$), e a distância euclidiana nos Componentes Principais preserva a variância total do espaço padronizado.
   * Na base corrigida, o bloco demográfico/socioeconômico apresenta colinearidade extrema entre `ipvs_medio_15min` e `taxa_alfabetizacao_15min` ($r = -0,974$), `pct_preta_ou_parda_15min` ($r = +0,939$), `pct_criancas_15min` ($r = +0,900$), `pct_idosos_15min` ($r = -0,888$) e `renda_media_15min` ($r = -0,814$).
   * Incluir todas essas 6 variáveis simultaneamente atribuiria peso 6 ao eixo socioeconômico contra peso 1 para atividade comercial (`prop_quadras_comerciais_15min`) e peso 1 para densidade habitacional (`densidade_demografica_hab_km2`), fazendo o 1º Componente Principal e o K-Means segregarem apenas "Renda/Vulnerabilidade" e ignorarem morfologia urbana e mobilidade.
   * Por isso, aplica-se análise de **Pearson**, **Spearman** e **VIF (*Variance Inflation Factor*)** para selecionar um subconjunto enxuto e tematicamente balanceado entre os **4 pilares urbanos (Demografia/Adensamento, Socioeconomia/Vulnerabilidade, Mobilidade e Uso Comercial/Cultural)** antes da ortogonalização via PCA.

---

## 7. Roteiro de Execução da Fase 3 (Modelagem, PCA e Clusterização K-Means)

1. **Passo 3.1: Diagnóstico Estatístico, EDA e Transformação (`notebooks/02_eda_preparacao_transformacao.ipynb`):** Auditoria comparativa *Antes vs. Depois* das transformações (Histogramas, Q-Q Plots, Boxplots, Matriz de Correlação, VIF, Estatística de Hopkins e Biplot preliminar).
2. **Passo 3.2: Padronização (`StandardScaler`) em Pipeline:** Equalização de escalas pós-transformação logarítmica e persistência em `artifacts/models/scaler.pkl`.
3. **Passo 3.3: Redução de Dimensionalidade (PCA):** Retenção de componentes baseada na Proporção de Variância Explicada (*PVE / Scree Plot*) e interpretabilidade de negócio dos *loadings*, persistindo `artifacts/models/pca_model.pkl`.
4. **Passos 3.4 e 3.5: Otimização e Treinamento do K-Means (`init='k-means++'`, `n_init=50`) [CONCLUÍDO]:** Avaliação pela Curva do Cotovelo (*Inércia*), Coeficiente de Silhueta, Índice Davies-Bouldin, Índice Calinski-Harabasz e comparação de estabilidade com Agrupamento Hierárquico (*Ward Linkage*, $r=0,608$). Exploração e modelagem dos dois cenários competitivos ($K=4$ e $K=5$), persistidos em `artifacts/models/kmeans_k4.pkl` e `artifacts/models/kmeans_k5.pkl`.
5. **Passo 3.6: Entrega do Produto 1 [CONCLUÍDO]:** Diagnóstico tipológico dos 106 ativos da carteira com o batismo técnico dos clusters, geração do notebook executivo com storytelling (`notebooks/03_clusterizacao_kmeans_cenarios.ipynb`) e exportação final em `artifacts/spatial/features_clusterizadas_spp.parquet` e `.csv`.
