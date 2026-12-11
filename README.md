# Caracterização Territorial da Carteira da São Paulo Parcerias (SPP)

Projeto de Trabalho de Conclusão de Curso (Capstone — Insper) voltado à caracterização quantitativa do entorno urbano de ativos públicos geridos ou estruturados pela **São Paulo Parcerias (SPP)**, utilizando dados geoespaciais públicos de São Paulo e técnicas de Aprendizado Não Supervisionado (PCA, K-Means, GMM e K-Medoids).

**Catálogo visual de gráficos, tabelas e arquivos gerados:** [`OUTPUTS.md`](OUTPUTS.md)  
**Documentação completa das validações metodológicas (V1 a V7):** [`validacoes/README.md`](validacoes/README.md)

---

## 1. Contexto e Objetivo

A **São Paulo Parcerias (SPP)** estrutura projetos de concessões e Parcerias Público-Privadas (PPPs) para a Prefeitura de São Paulo. A carteira analisada neste projeto contém **106 equipamentos públicos** distribuídos em **24 parcerias** (36 terminais de ônibus, 22 CEUs, 22 cemitérios, 13 equipamentos culturais/outros, 10 parques e 3 mercados municipais).

O projeto tem como objetivo fornecer subsídio quantitativo e um diagnóstico territorial padronizado para apoiar a equipe da SPP na análise de ativos existentes e de novas áreas em estudo, sintetizando as condições socioeconômicas, demográficas, de mobilidade e de uso do solo do entorno imediato. Como equipamentos de mesma tipologia física (por exemplo, dois terminais de ônibus ou dois cemitérios) podem estar inseridos em contextos urbanos distintos, a caracterização do território complementa a análise técnica de cada projeto.

O projeto estrutura-se em duas frentes integradas em um aplicativo web Streamlit (`app.py`):
1. **Produto 1 — Diagnóstico Territorial da Carteira Atual (Aba *Mapa da Carteira*):** extração de indicadores do entorno de 15 minutos a pé para os 106 ativos da carteira, agrupamento em 4 perfis territoriais objetivos, painel interativo de filtros, matrizes comparativas e exportação em CSV.
2. **Produto 2 — Simulador de Terreno e Motor de Inferência (Aba *Simulador de Terreno*):** função unitária (`extrair_features_ponto` + `inferir_features`) que recebe a coordenada de um novo terreno (`latitude`, `longitude` e área opcional), calcula os indicadores do entorno com a mesma metodologia do lote e retorna no aplicativo o perfil territorial ($K=4$), os 3 ativos reais da carteira mais semelhantes, desvios frente à média do cluster e o diagnóstico de extrapolação (*Out-of-Distribution* / divisa municipal) — além de uma aba dedicada a **Metodologia e Limitações** com exportação de documentação em PDF.

---

## 2. Bases de Dados Utilizadas

Todas as camadas espaciais são padronizadas no sistema de coordenadas métricas oficial do Município de São Paulo: **SIRGAS 2000 / UTM Zone 23S (`EPSG:31983`)**, permitindo cálculos diretos de distância em metros e área em $\text{m}^2$.

| Fonte | Base | Escopo / Granularidade | Uso no Projeto |
| :--- | :--- | :--- | :--- |
| **SPP** | `parcerias_lat_long.xlsx` | 106 ativos (24 parcerias) | Coordenadas, área declarada e metadados contratuais (`ppp_modali`, `ppp_invest`) |
| **IBGE (2022)** | Censo Demográfico 2022 | 27.301 setores censitários (SP) | População residente e rendimento médio nominal do responsável |
| **SEADE (2022)** | IPVS 2022 (`IPVS_2022.shp`) | 27.301 setores censitários (SP) | Classificação de vulnerabilidade social (grupos 1 a 6) e malha oficial de SP |
| **Prefeitura SP (2026)** | Cadastro Imobiliário Fiscal (`IPTU_2026.csv`) | 3.920.972 imóveis agregados em 46.120 quadras fiscais (`cd_setor_q`) | Proporção de área construída comercial/serviços e valor venal do $\text{m}^2$ de terreno |
| **GeoSampa** | Metrô e Trem (`estacao_metro_v2`, `estacao_trem_v2`) | Estações com filtro `tx_situaca == 'OPERANDO'` | Distância métrica até a estação sobre trilhos mais próxima |
| **GeoSampa / SPTrans** | Paradas de Ônibus (`ponto_onibus.shp`) | Pontos de parada municipais | Densidade de paradas de ônibus no entorno (após deduplicação espacial) |
| **GeoSampa** | Cultura (`bibliotecas`, `museus`, `espacos_culturais`) | Equipamentos culturais públicos | Densidade de oferta cultural no entorno |
| **GeoSampa** | Quadras Fiscais (`uso_predominante_solo_2021_simples.shp`) | 45.772 quadras fiscais (match de 99,6% com IPTU 2026) | Base poligonal para agregação do IPTU 2026 nas bacias |

---

## 3. Metodologia Espacial e Premissas

### 3.1. Bacia de Demanda de 15 Minutos ($D_{\text{walk}} = 1.000\text{ m}$)
Para caracterizar o entorno imediato acessível a pé, adota-se uma caminhada de 15 minutos a velocidade urbana média de $4,8\text{ km/h}$ ($1.200\text{ m}$ na malha viária). Aplicando um fator de sinuosidade viária de $1,2$, obtém-se o raio euclidiano calibrado de **$1.000\text{ m}$**.

O teste de sensibilidade ao raio (*Modifiable Areal Unit Problem* — MAUP, em [`validacoes/v2_geografico_maup/`](validacoes/v2_geografico_maup/resumo_v2_geografico.md)) avaliou raios de $500\text{ m}$, $800\text{ m}$, $1.000\text{ m}$ e $1.500\text{ m}$:
* A estrutura fatorial do PCA manteve **congruência de Tucker** $\ge 0,97$ em todos os raios. A congruência de Tucker ($\phi$, entre $0$ e $1$) mede o cosseno do ângulo entre dois vetores de cargas (*loadings*) do PCA; valores acima de $0,95$ indicam que os eixos fatoriais representam essencialmente a mesma estrutura estatística.
* Os clusters permaneceram estáveis entre $800\text{ m}$ (`ARI = 0,932`, 3 ativos trocados) e $1.500\text{ m}$ (`ARI = 0,802`, 8 ativos trocados), mas degradaram em $500\text{ m}$ (`ARI = 0,338`, Silhueta `0,255`, 40 ativos trocados), indicando que $1.000\text{ m}$ situa-se em uma faixa espacial estável.

### 3.2. Tratamento de Grandes Glebas (Geometria em Anel)
Para equipamentos compactos, o ponto central representa adequadamente a localização do acesso. Em grandes terrenos (como o Parque do Ibirapuera, com $1,12\text{ milhão de m}^2$, ou grandes cemitérios), um círculo de $1.000\text{ m}$ a partir do centróide cobriria em grande parte o interior desabitado do próprio equipamento.

Para corrigir esse efeito mantendo compatibilidade com entradas pontuais:
* Calcula-se o raio equivalente do terreno: $R_{\text{offset}} = \sqrt{\text{Área Declarada}/\pi}$.
* Quando $R_{\text{offset}} > 30\text{ m}$, projeta-se o limite externo em $R_{\text{offset}} + 1.000\text{ m}$ e subtrai-se o miolo interno ($R_{\text{offset}}$), formando um polígono anelar que mede o entorno a partir da borda do terreno.
* Quando $R_{\text{offset}} \le 30\text{ m}$ (ou área não informada, caso de 2 ativos da carteira), adota-se o círculo de $1.000\text{ m}$.
* A distância até a estação de metrô/trem mais próxima desconta o raio interno: $D_{\text{borda}} = \max(0,\; D_{\text{centróide}} - R_{\text{offset}})$.

### 3.3. Interpolação por Área, Sigilo Estatístico e Divisa Municipal
* **Interpolação proporcional por área (*Area-Weighted Overlay*):** como os setores censitários não coincidem com o contorno das bacias, a população e a área construída de cada setor ou quadra são ponderadas pela fração exata de área que intersecta a bacia ($f_{i,k} = \text{Área}(i \cap k) / \text{Área}(i)$).
* **Sigilo estatístico do IBGE (`"X"` / `NaN`):** setores com contagens muito baixas têm atributos omitidos pelo IBGE. Toda média ou proporção censitária utiliza no denominador apenas a população dos setores com valor válido naquela variável específica.
* **Efeito de divisa municipal:** bacias próximas aos limites da capital (5 ativos têm entre 56,6% e 76,0% da bacia dentro de São Paulo, como *Terminal Campo Limpo* e *Cemitério Dom Bosco*) têm parte da geometria projetada sobre municípios vizinhos sem polígonos na base municipal. Todas as densidades dividem as contagens estritamente pela área efetivamente coberta em São Paulo (`area_coberta_sp_km2` ou `area_entorno_estrito_sp_km2`), evitando subestimação artificial.

### 3.4. Prevenção de Endogeneidade (Ônibus e Cultura) e Deduplicação Espacial
Como 36 dos 106 ativos são terminais de ônibus — cujas baias internas aparecem registradas como dezenas de pontos individuais no shapefile da SPTrans (até 48 pontos em um raio de $100\text{ m}$) — contar paradas brutas dentro do próprio lote mediria o equipamento construído em vez da oferta do entorno.
* **Deduplicação espacial de pontos de ônibus:** consiste em agrupar todos os pontos de parada situados a menos de $35\text{ m}$ entre si (via grafo de componentes conexos sobre árvore espacial `cKDTree`) e substituí-los por um único ponto no centróide do grupo. Dessa forma, 20 ou 48 baias internas de um terminal (ou paradas gêmeas na mesma esquina) passam a contar como uma única unidade espacial em vez de dezenas de paradas independentes.
* **Recorte no anel de entorno estrito:** as densidades de paradas de ônibus e de equipamentos culturais são contabilizadas no anel externo excluindo o núcleo do próprio ativo ($\max(R_{\text{offset}}, 30\text{ m})$) e divididas pela área efetiva desse mesmo anel em São Paulo (`area_entorno_estrito_sp_km2`). Isso garante alinhamento exato entre numerador e denominador e neutraliza a diferença artificial entre terminais (`20,86 paradas/km²`) e demais ativos (`20,43 paradas/km²`).

---

## 4. Seleção de Variáveis e Pré-Processamento

### 4.1. As 7 Variáveis do Modelo, Assimetria (*Skew*) e Multicolinearidade (*VIF*)
Para evitar viés de tamanho da bacia (anéis de grandes parques têm área líquida até $6,89\text{ km}^2$, contra $3,14\text{ km}^2$ de uma bacia pontual) e garantir paridade com o simulador de pontos individuais, o modelo utiliza exclusivamente **variáveis intensivas** (densidades, proporções, médias e distâncias), distribuídas nos **4 pilares urbanos**.

Na tabela abaixo, duas métricas estatísticas orientam o diagnóstico das variáveis:
* **Assimetria (*Skewness*):** mede o grau de simetria da distribuição. Valores próximos de `0` indicam distribuição simétrica; valores positivos altos (ex.: `> 1,0`) indicam uma cauda longa à direita (poucos locais com valores muito acima da média).
* **VIF (*Variance Inflation Factor* — Fator de Inflação da Variância):** mede o grau de multicolinearidade de cada variável, ou seja, o quanto ela pode ser explicada como combinação linear das demais variáveis do modelo. Valores abaixo de `5,0` indicam baixa redundância; valores acima de `10,0` indicam colinearidade severa.

| Pilar Urbano | Variável | Unidade / Fonte | Transformação | Skew Bruto | Skew Pós | VIF |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **1. Demografia** | `densidade_demografica_hab_km2` | $\text{hab/km}^2$ (Censo 2022) | Linear + Z-Score | +0,28 | +0,28 | 1,35 |
| **2. Socioeconomia** | `renda_media_15min` | R\$ (Censo 2022) | `log1p` + Z-Score | +1,25 | +0,47 | 4,93 |
| **2. Socioeconomia** | `prop_pop_alta_vulnerabilidade_15min` | Proporção $[0,1]$ (IPVS 5–6 / SEADE) | `sqrt` + Z-Score | +1,72 | +0,47 | 4,60 |
| **3. Mobilidade** | `dist_estacao_alta_cap_m` | Metros (GeoSampa `OPERANDO`) | `sqrt` + Z-Score | +1,36 | +0,36 | 1,76 |
| **3. Mobilidade** | `densidade_pontos_onibus_km2` | $\text{paradas/km}^2$ (SPTrans dedup.) | Linear + Z-Score | +0,18 | +0,18 | 2,21 |
| **4. Uso do Solo / Cultura** | `prop_area_con_comercial_iptu_15min` | Proporção $[0,1]$ (IPTU 2026) | `sqrt` + Z-Score | +1,40 | +0,72 | 3,59 |
| **4. Uso do Solo / Cultura** | `densidade_equip_cultura_km2` | $\text{equip/km}^2$ (GeoSampa) | `log1p` + Z-Score | +2,48 | +1,36 | 2,73 |

### 4.2. Justificativa das Principais Escolhas de Variáveis
* **Vulnerabilidade cardinal (IPVS 5–6) em vez de média ordinal (1–6):** o IPVS original é uma escala categórica ordinal. Utilizar a proporção da população residente em setores de Alta e Muito Alta Vulnerabilidade (grupos 5 e 6) produz uma métrica cardinal legítima e reduz a multicolinearidade com a renda (todos os VIFs ficam abaixo de $5,0$).
* **Área construída comercial do IPTU 2026:** obtida da agregação dos 3,92 milhões de imóveis do cadastro fiscal de 2026 (ponderada por área e fração ideal), captura verticalização e uso misto comercial/serviços de forma mais atual do que o uso predominante de quadra de 2021.
* **Valor venal do $\text{m}^2$ de terreno (`valor_m2_terreno_iptu_15min`) fora do PCA:** apresenta forte colinearidade com `renda_media_15min` (incluir ambas eleva o VIF máximo para `16,2`). Por isso, é mantido fora do treino e utilizado como indicador descritivo e validação externa.
* **Exclusão do bloco demográfico redundante:** variáveis como taxa de alfabetização, proporção de população preta/parda, crianças e idosos apresentam correlações entre $|0,81|$ e $|0,97|$ com renda e vulnerabilidade; incluí-las simultaneamente inflaria o VIF acima de 50 e concentraria o $\text{PC}_1$ exclusivamente no eixo socioeconômico.

### 4.3. Deduplicação Espacial no Treino (`105 -> 106`)
Dois ativos distintos da carteira (`Centro Cultural Tendal da Lapa - Área 11` e `Área 12`) compartilham exatamente a mesma coordenada geográfica (distância $= 0,0\text{ m}$). A **deduplicação espacial no treino** garante que o ajuste (`.fit()`) de todo o pipeline (normalização, PCA, K-Means, GMM, K-Medoids e detector OOD) seja feito apenas uma vez por localização física (**105 coordenadas únicas**), evitando que aquele endereço receba peso dobrado na matriz de covariância e nos centróides. Em seguida, a classificação (`.transform()` / `.predict()`) é aplicada normalmente aos **106 ativos**, preservando a carteira completa.

### 4.4. Controle de Assimetria e Transformação por Domínio (`DomainTransform` + `StandardScaler`)

**Por que controlar a assimetria antes do PCA e do K-Means:**  
Tanto o PCA (que maximiza a variância) quanto o K-Means (que minimiza a soma dos quadrados intra-cluster) operam sobre **distâncias euclidianas elevadas ao quadrado**. A padronização Z-Score (`StandardScaler`) iguala a média em `0` e o desvio-padrão em `1`, mas **não altera o formato da distribuição**. Se uma variável possui assimetria forte à direita (por exemplo, a densidade cultural no Centro Histórico muito acima da periferia), os valores na cauda extrema geram desvios quadráticos muito grandes, puxando os eixos do PCA e deslocando os centróides do K-Means.

**O que são transformações monotônicas fixas por domínio:**  
São funções matemáticas **pré-definidas** (sem estimar expoentes livres a partir da amostra) e **estritamente monotônicas** (preservam sempre a ordem original: se o ativo A tem valor maior que o ativo B antes da transformação, continuará tendo valor maior depois), escolhidas conforme a natureza física e estatística de cada variável (`src/models/transformers.py`):
* **`log1p(x)` $= \ln(1 + x)$:** aplica compressão logarítmica suave em variáveis estritamente não-negativas, aceitando $x = 0$ sem indefinição ($\ln(1+0) = 0$) e convertendo variações multiplicativas (ex.: dobrar a renda ou dobrar a oferta cultural) em incrementos aditivos. Aplicada em `renda_media_15min` e `densidade_equip_cultura_km2` (caudas longas à direita).
* **`sqrt(x)` $= \sqrt{x}$:** aplica compressão mais moderada que o logaritmo e também aceita $x = 0$ sem gerar distorções negativas na cauda esquerda. Aplicada em `dist_estacao_alta_cap_m` (que contém zeros em ativos integrados a trilhos) e nas proporções assimétricas em $[0, 1]$ (`prop_pop_alta_vulnerabilidade_15min` e `prop_area_con_comercial_iptu_15min`).
* **Linear (sem transformação prévia):** mantém a variável em sua escala original quando a distribuição bruta já é próxima da simetria (`densidade_demografica_hab_km2`, skew `+0,28`, e `densidade_pontos_onibus_km2`, skew `+0,18`).

Após essa etapa, todas as 7 variáveis passam pelo `StandardScaler` (Z-Score) para entrar na mesma unidade de variância ($\sigma^2 = 1$).

**Por que essa normalização foi escolhida:**  
No benchmark comparativo de 10 estratégias de normalização ([`validacoes/v3_normalizacao/`](validacoes/v3_normalizacao/resumo_v3_normalizacao.md)), essa combinação apresentou o melhor equilíbrio operacional:
* Escaladores lineares puros (`StandardScaler` e `RobustScaler` sem transformação prévia) mantêm assimetria elevada (`> 2,4`) e produzem explosão de Z-scores ao extrapolar valores altos em novos terrenos (ex.: `Z = 11,8` a `26,1` em cultura).
* Transformações paramétricas/não-lineares ajustadas na amostra (`PowerTransformer/Yeo-Johnson` e `QuantileTransformer`) apresentaram **saturação assintótica** na extrapolação — isto é, a partir de certo patamar, aumentos grandes na variável real quase não alteravam o valor transformado, comprometendo a classificação de novos terrenos no simulador Streamlit — além de menor estabilidade ou distorção da métrica original.
* O `DomainTransform` + `StandardScaler` reduz a assimetria média sem saturação fora da amostra, mantém alta concordância com as alternativas lineares (`ARI > 0,83`) e evita falsos outliers multivariados.

---

## 5. Redução de Dimensionalidade (PCA) e Clusterização

### 5.1. Análise de Componentes Principais (PCA — 3 Componentes)
O PCA transforma as 7 variáveis padronizadas em componentes ortogonais (sem correlação entre si) ordenados pela proporção de variância explicada. O modelo retém os **3 primeiros componentes**, que capturam **81,06% da variância total**:

| Componente | Autovalor ($\lambda$) | Variância Individual | Acumulada | Interpretação dos *Loadings* |
| :---: | :---: | :---: | :---: | :--- |
| **$\text{PC}_1$** | 3,374 | 47,74% | 47,74% | Centralidade econômica, comércio IPTU (`+0,452`), cultura (`+0,419`), renda (`+0,400`) e ônibus (`+0,345`) vs. distância a trilhos (`-0,413`) e vulnerabilidade IPVS 5–6 (`-0,405`) |
| **$\text{PC}_2$** | 1,456 | 20,60% | 68,34% | Adensamento demográfico (`+0,610`), ônibus (`+0,443`) e vulnerabilidade (`+0,370`) vs. renda (`-0,463`) |
| **$\text{PC}_3$** | 0,899 | 12,72% | **81,06%** | Contraste entre bairros residenciais densos (`+0,602` em densidade) e áreas de uso comercial/cultural concentrado (`-0,471` em comércio, `-0,400` em cultura) |

**Conceitos utilizados na validação do PCA e da clusterização:**
* **Coeficiente de Silhueta:** métrica de validação interna que varia de `-1` a `+1`. Para cada observação, compara sua distância média aos pontos do próprio cluster com a distância média ao cluster vizinho mais próximo; valores positivos mais altos indicam grupos mais coesos e melhor separados.
* **Estabilidade Bootstrap ARI (*Adjusted Rand Index*):** procedimento que gera múltiplas reamostragens aleatórias com reposição da base (ex.: $B = 100$), reajusta o agrupamento em cada reamostragem e calcula o índice ARI (que varia de `0`, concordância ao acaso, até `1`, partição idêntica) em relação ao modelo original. Mede o quanto os clusters resistem a perturbações na amostra.
* **Análise Paralela de Horn:** critério estatístico para escolher o número de componentes do PCA. Gera centenas de matrizes de dados puramente aleatórios com as mesmas dimensões da base real ($N = 105, P = 7$), calcula seus autovalores e obtém o percentil 95 de ruído aleatório para cada componente. Componentes com autovalor real acima dessa curva capturam estrutura estatisticamente superior ao ruído.
* **Estatística de Hopkins ($H$):** teste de *clusterability* que avalia se os pontos formam agrupamentos reais ou se estão distribuídos uniformemente ao acaso no espaço. Compara a distância de pontos aleatórios até o dado real mais próximo ($u_i$) com a distância entre vizinhos reais ($w_i$), elevados à dimensão $d$ do espaço: $H = \sum u_i^d / (\sum u_i^d + \sum w_i^d)$. Valores próximos de `0,50` indicam distribuição uniforme aleatória; valores acima de `0,70–0,75` indicam forte tendência a agrupamento. No espaço ortogonal do PCA 3D ($d = 3, B = 200$), obteve-se **$H = 0,872 \pm 0,057$**.

**Por que aplicar PCA (3 PCs) antes da clusterização:**
* Os 3 componentes eliminam a variação residual de $\text{PC}_4$ a $\text{PC}_7$ (18,9%). Rodar K-Means direto em 7D reduz a Silhueta para `0,268` e a estabilidade Bootstrap ARI para `0,752`.
* Na Análise Paralela de Horn (1.000 simulações), os 2 primeiros componentes superam o limiar P95 de ruído ($\lambda_1 = 3,374$ e $\lambda_2 = 1,456$), enquanto o 3º fica abaixo ($\lambda_3 = 0,899 < 1,173$). Contudo, o comparativo prático em [`validacoes/v4_pca_estresse/`](validacoes/v4_pca_estresse/resumo_v4_pca.md) justificou manter **3 PCs**: em relação a 2 PCs, o 3º componente eleva a variância explicada de `68,3%` para `81,1%`, aumenta a estabilidade Bootstrap ARI de `0,700` para `0,815` e alcança **concordância exata (`ARI = 1,000`, 0 ativos trocados)** com a solução em 4 PCs.
* Os scores dos 3 PCs entram na clusterização preservando sua variância natural (sem `whiten=True`), de modo que cada eixo contribui na distância euclidiana proporcionalmente ao seu autovalor. Projeções não-lineares (t-SNE) não indicaram subestruturas não-lineares ocultas não capturadas pelo PCA linear.

### 5.2. Estrutura Contínua do Território, Escolha de $K = 4$ e Papel dos Modelos

**O que significa a "estrutura contínua do território":**  
Em vez de apresentar "ilhas" urbanas isoladas separadas por vazios estatísticos, os indicadores socioespaciais de São Paulo variam de forma gradual do centro expandido até os extremos periféricos, com bairros intermediários fazendo transição suave entre os extremos. Quatro resultados independentes em [`validacoes/v2_geografico_maup/`](validacoes/v2_geografico_maup/resumo_v2_geografico.md) e [`validacoes/v5_clusterizacao_multi_k_dbscan/`](validacoes/v5_clusterizacao_multi_k_dbscan/resumo_v5_clusterizacao.md) confirmaram essa característica:
1. **Gap Statistic (regra 1-SE):** selecionou $K = 1$, comportamento típico de distribuições sem vales de densidade zero entre grupos.
2. **Índice I de Moran:** autocorrelação espacial forte e significativa ($p = 0,001$) em todas as variáveis (até `0,82` em cultura e `0,75` no $\text{PC}_1$), evidenciando o gradiente centro–periferia.
3. **DBSCAN:** conectou a maior parte da carteira em apenas 2 blocos grandes (*efeito chaining*) e classificou 13,2% dos ativos como ruído (`-1`).
4. **HDBSCAN:** colapsou para 0 clusters (`100%` ruído) a partir de `min_cluster_size >= 8`.

Essa evidência justifica a escolha metodológica de **algoritmos de partição/mistura (K-Means e GMM)** em vez de algoritmos baseados em densidade (DBSCAN/HDBSCAN): o objetivo não é descartar ativos como ruído, mas particionar o contínuo urbano em **faixas territoriais operacionais** que cubram 100% da carteira e permitam classificar novos terrenos via `.predict()`.

**Escolha de $K = 4$:**  
Na varredura de $K = 2..8$, $K = 3$ obteve Silhueta `0,411`, mas agrupou extremos periféricos de alta vulnerabilidade com bairros intermediários. **$K = 4$** manteve Silhueta próxima (`0,393`), Bootstrap ARI de `0,815`, grupos balanceados (`40 / 40 / 15 / 11`) e alta concordância com Ward e K-Medoids (`ARI = 0,811` em distância L1). A partir de $K \ge 6$ surgem micro-clusters residuais de 5 a 7 ativos.

**Quais modelos seguem para produção (no `model_bundle.pkl` / aplicativo Streamlit) e quais foram apenas validação:**

| Modelo | Status no Projeto | Papel Exato |
| :--- | :---: | :--- |
| **PCA (3 PCs) + Vizinhos** | **Ativo no App e Bundle** | Reduz as 7 variáveis a 3 eixos ortogonais (81,06% da variância) e identifica os **3 ativos reais mais semelhantes** ao terreno simulado. |
| **K-Means ($K = 4$)** | **Ativo no App e Bundle (Principal)** | Define o rótulo territorial principal dos 106 ativos e de novos terrenos simulados no Streamlit. |
| **Detector OOD (`Mahalanobis`)** | **Ativo no App e Bundle (Segurança)** | Calcula $D_M^2$ frente a $\chi^2_7$ ($p = 0,01$ e $p = 0,001$) para alertar no Simulador quando um novo terreno extrapola o perfil da carteira (na carteira atual, 105 ativos estão dentro do domínio e 1 ativo — `Terminal Água Espraiada` — figura como extremo multivariado). |
| **GMM `tied` ($K = 4$)** | **No Bundle / API (`inference.py`)** | Mantido no `model_bundle.pkl` e retornado pela API programática (BIC `1046,0`; `ARI = 0,819` vs. K-Means) para consulta técnica de probabilidades de pertencimento em zonas de transição (ocultado da interface executiva do Streamlit para simplificação visual). |
| **K-Medoids ($K = 4$)** | **No Bundle / Referência** | Armazenado no bundle como referência metodológica dos **ativos reais âncora** de cada cluster (*Parque Dom Pedro II*, *Cemitério da Quarta Parada*, *CEU Cidade Líder* e *Terminal Parelheiros*). |
| **K-Means ($K = 5$)** | **No Bundle / Secundário** | Mantido no bundle e nos artefatos do Produto 1 como visão analítica secundária de maior granularidade (subdividindo o miolo em *Altíssima Renda* e *Classe Média Consolidada*). |
| **DBSCAN, HDBSCAN, Ward, t-SNE** | **Apenas validação** | Utilizados exclusivamente nos testes de validação em `validacoes/` para auditar a topologia dos dados e fundamentar a escolha dos modelos produtivos; não seguem para o aplicativo. |

---

## 6. Resultados dos Perfis Territoriais ($K = 4$) e Validação Externa

As colunas **Valor $\text{m}^2$ Terreno (IPTU 2026)** e **Modalidade Contratual (`ppp_modali`)** não participam do treinamento do modelo e atuam como validação externa (*post-hoc*, associação estatisticamente significativa com Cramér's $V = 0,277$, $p = 0,0038$):

| Cluster Territorial ($K = 4$) | Ativos | Renda Média | Pop. IPVS 5–6 | Comércio IPTU | Dist. Trilhos | Ônibus (`/km²`) | Densidade (`hab/km²`) | Cultura (`/km²`) | Valor $\text{m}^2$ IPTU *(Externo)* | Concessão Comum *(Externo)* | PPP / MROSC *(Externo)* |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Centralidade Comercial e Conectividade** | 11 | R\$ 4.938 | 7,0% | 55,3% | 266 m | 31,1 | 16.581 | 5,3 | R\$ 7.781 | 27,3% | 63,6% |
| **Polos Consolidados de Alta Renda** | 40 | R\$ 9.287 | 2,2% | 23,9% | 689 m | 20,3 | 11.174 | 0,8 | R\$ 6.120 | 60,0% | 30,0% |
| **Periferias Urbanas Densas** | 40 | R\$ 2.997 | 22,1% | 12,8% | 2.172 m | 21,4 | 15.235 | 0,3 | R\$ 1.181 | 25,0% | 75,0% |
| **Extremos Desconectados e Mananciais** | 15 | R\$ 2.757 | 43,2% | 14,7% | 3.061 m | 11,8 | 7.389 | 0,3 | R\$ 986 | 26,7% | 73,3% |

**Leitura dos perfis:**
* **Centralidade Comercial e Conectividade (11 ativos):** região central, maior proporção de área construída comercial (55,3%), maior valor venal médio do solo (R\$ 7.781/$\text{m}^2$), maior oferta cultural e proximidade imediata ao metrô/trem (266 m).
* **Polos Consolidados de Alta Renda (40 ativos):** maior renda domiciliar média (R\$ 9.287), menor vulnerabilidade (2,2% em IPVS 5–6), alto valor imobiliário (R\$ 6.120/$\text{m}^2$) e predominância histórica de Concessões Comuns (60,0%).
* **Periferias Urbanas Densas (40 ativos):** alta densidade habitacional (15.235 $\text{hab/km}^2$), forte dependência de ônibus, distância média de 2,2 km aos trilhos, 22,1% em vulnerabilidade alta e predominância de PPPs e MROSCs (75,0%).
* **Extremos Desconectados e Mananciais (15 ativos):** menor densidade habitacional (7.389 $\text{hab/km}^2$), maior distância a trilhos (3,1 km), menor oferta de ônibus, maior concentração de vulnerabilidade (43,2% em IPVS 5–6) e predominância de PPPs (73,3%).

Os agrupamentos caracterizam exclusivamente o **contexto territorial do entorno** e devem ser analisados em conjunto com o tipo de equipamento e o porte físico do terreno.

---

## 7. Validações Metodológicas e Limitações Conhecidas

Todos os experimentos de validação estão documentados em [`validacoes/README.md`](validacoes/README.md) e consolidados visualmente em [`OUTPUTS.md`](OUTPUTS.md):
* **V1 — Cobertura e EDA ([resumo](validacoes/v1_eda_cobertura/resumo_v1_eda.md)):** 100% de cobertura válida em renda, 99,7% em IPVS, 100% em IPTU 2026; 5 ativos cortados pela divisa municipal ($< 80\%$ em SP).
* **V2 — Geográfico e MAUP ([resumo](validacoes/v2_geografico_maup/resumo_v2_geografico.md)):** estabilidade de raios ($800$–$1.500\text{ m}$), I de Moran, polígono real vs. círculo e experimento de treino na carteira vs. grade regular de 290 pontos de São Paulo.
* **V3 — Normalizações ([resumo](validacoes/v3_normalizacao/resumo_v3_normalizacao.md)):** comparativo de 10 estratégias, matriz ARI e curvas de extrapolação.
* **V4 — Estresse do PCA ([resumo](validacoes/v4_pca_estresse/resumo_v4_pca.md)):** remoção sequencial das variáveis mais explicativas (remover a variável #1 altera apenas 2 ativos, `ARI = 0,946`; remover um pilar inteiro degrada o ARI para `0,38–0,47`), Análise Paralela de Horn e diagnóstico t-SNE.
* **V5 — Multi-$K$ e Algoritmos ([resumo](validacoes/v5_clusterizacao_multi_k_dbscan/resumo_v5_clusterizacao.md)):** evolução $K=2..8$ (*Clustree*), Gap Statistic, silhuetas individuais, DBSCAN/HDBSCAN, K-Medoids e seleção de covariância GMM.
* **V6–V7 — Paridade e Testes ([resumo](validacoes/v6_paridade_e_testes/resumo_v6_v7_engenharia.md)):** erro máximo `0,0` entre `extrair_features_ponto()` e o processamento batch em 10 ativos × 34 colunas; **22/22 testes automatizados aprovados**.

### Limitações Documentadas
1. **Clusters relativos à carteira SPP (Regime de Treino):** o treino sobre uma grade regular de 290 pontos da cidade (dominada pela periferia) produz partição distinta (`ARI = 0,388` vs. carteira). O modelo mantém o treino na carteira SPP para preservar a comparação direta com os ativos existentes, tornando obrigatório o uso do alerta OOD (Mahalanobis) no Produto 2 para terrenos fora do perfil conhecido da carteira.
2. **Tamanho amostral e autocorrelação espacial:** são 105 coordenadas únicas com sobreposição parcial de bacias (I de Moran até `0,82`). Os 106 ativos representam o universo analisado da carteira, não uma amostra independente da cidade.
3. **Buffer radial vs. barreiras físicas e polígonos irregulares:** buffers euclidianos não modelam barreiras físicas (rios Tietê e Pinheiros, represas, vias expressas). Na amostra de controle de 5 parques com polígono oficial (`GEOSAMPA_cadparcs`), o desvio médio do círculo equivalente foi de 3% a 7% nas variáveis principais, chegando a -17% em contagens esparsas de cultura.
4. **População residente vs. flutuante:** o Censo 2022 mede população residente; a dinâmica diurna em polos corporativos e comerciais é aproximada pela proporção de área construída comercial (IPTU 2026) e pela oferta de transporte.

---

## 8. Estrutura do Repositório

```text
APLICACAO/
├── .streamlit/
│   └── config.toml               # Tema visual do aplicativo (identidade SPP)
├── data/                         # Bases brutas locais (ignoradas no .gitignore)
├── src/
│   ├── app/
│   │   ├── data_loader.py        # Carga cacheada, paleta SPP e utilitários de mapa
│   │   ├── tab_carteira.py       # Aba 1: Mapa da Carteira, filtros, matrizes e CSV
│   │   ├── tab_simulador.py      # Aba 2: Simulador de Terreno (clique no mapa + OOD)
│   │   ├── tab_metodologia.py    # Aba 3: Metodologia, limitações e downloads PDF
│   │   └── pdf_export.py         # Conversor Markdown -> PDF estilizado (ReportLab)
│   ├── etl/
│   │   ├── load_spatial.py       # Carga única de camadas GeoSampa/IBGE (com filtro OPERANDO)
│   │   ├── consolidar_ibge.py    # Consolidação dos 27.301 setores (Censo 2022 + IPVS + GeoSampa)
│   │   ├── agregar_iptu_quadras.py # Agregação do IPTU 2026 (3,92M imóveis -> 46.120 quadras)
│   │   └── validar_consolidado_ibge.py
│   ├── features/
│   │   ├── calcular_bacias_spp.py  # Pipeline batch e extrator unitário `extrair_features_ponto()`
│   │   └── spatial_aggregation.py  # Primitivas espaciais (overlay por área)
│   └── models/
│       ├── transformers.py       # `DomainTransform`, `OutOfDistributionDetector` e Hopkins
│       ├── clustering.py         # Treino centralizado (PCA, K-Means, GMM tied, K-Medoids) e bundle
│       ├── inference.py          # API de inferência para o Produto 2 (`inferir_ponto`, `inferir_features`)
│       ├── gerar_eda_transformacao.py
│       ├── gerar_graficos_comparativos_clusters.py
│       ├── construir_notebook_storytelling.py
│       └── construir_notebook_kmeans.py
├── artifacts/
│   ├── models/model_bundle.pkl   # Bundle versionado (v2.0.0) para inferência no Streamlit
│   ├── spatial/                  # GeoJSON das bacias, IPTU agregado, datasets Parquet/CSV
│   └── figures/                  # Figuras analíticas do pipeline produtivo (fig01 a fig11)
├── notebooks/                    # Notebooks executados (EDA, PCA e Clusterização)
├── validacoes/                   # Scripts, tabelas, figuras e resumos das fases V1 a V7
├── tests/                        # Suíte de 22 testes automatizados (`unittest`)
├── app.py                        # Entrada principal do aplicativo web Streamlit
├── Logo_spp.png                  # Logotipo institucional SP Parcerias (topbar do app)
├── Logo_Insper.png               # Logotipo Insper (topbar do app)
├── README.md                     # Documentação principal do projeto
├── OUTPUTS.md                    # Catálogo consolidado de gráficos, tabelas e artefatos
└── requirements.txt
```

---

## 9. Como Reproduzir, Executar o Aplicativo e Rodar os Testes

```powershell
# 0. Instalar dependências
pip install -r requirements.txt

# 1. Executar o aplicativo web Streamlit (Produto 1 + Produto 2)
python -m streamlit run app.py

# 2. (Opcional) Reproduzir o pipeline completo a partir das bases brutas em data/
python src/etl/agregar_iptu_quadras.py
python src/features/calcular_bacias_spp.py

$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python -m src.models.gerar_eda_transformacao
python -m src.models.gerar_graficos_comparativos_clusters
python -m src.models.construir_notebook_storytelling
python -m src.models.construir_notebook_kmeans

# 3. Executar suíte completa de testes automatizados (22 testes)
python -m unittest discover -s tests -v
```

**Nota sobre a pasta `data/`:** por questão de tamanho e licença das bases públicas brutas, o diretório `data/` não é versionado no Git (`.gitignore`). As abas **Mapa da Carteira** e **Metodologia e Limitações** funcionam diretamente a partir dos artefatos versionados em `artifacts/`; já a aba **Simulador de Terreno** (cálculo em tempo real para qualquer coordenada de São Paulo) requer as camadas geoespaciais locais em `data/`.
