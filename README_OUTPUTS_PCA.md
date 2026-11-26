# Diagnóstico Territorial da Carteira SPP: Resultados do PCA e Storytelling dos Quadrantes

**Projeto:** Sistema de Inteligência Territorial para a Modelagem Contratual de PPPs e Concessões  
**Parceiro Institucional:** São Paulo Parcerias (SPP)  
**Instituição de Ensino:** Insper — Trabalho de Conclusão de Curso (Capstone)  
**Data:** Novembro de 2026  
**Notebook Interativo Completo:** [`notebooks/02_diagnostico_pca_storytelling.ipynb`](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/notebooks/02_diagnostico_pca_storytelling.ipynb)  
**Artefatos Analíticos:** `artifacts/figures/` (Figuras 1 a 8), `artifacts/spatial/features_preparadas_carteira.parquet`

---

## 1. Sumário Executivo e Racional de Negócio

Tradicionalmente, a estruturação de concessões e PPPs na administração pública avalia projetos pela sua **natureza física construtiva** (ex.: tratar todos os cemitérios sob as mesmas regras contratuais, ou padronizar editais de terminais de ônibus).

A premissa central deste projeto de inteligência de dados inverte essa ótica: **a viabilidade financeira, a capacidade de pagamento do usuário e o potencial de receitas comerciais acessórias são determinados pela "bacia de demanda de 15 minutos a pé" que envolve o equipamento, e não pelo que foi edificado no lote**.

Após aplicar a Análise de Componentes Principais (PCA) sobre as **7 variáveis territoriais normalizadas** da carteira de 106 ativos da SPP, a metrópole paulistana revelou uma estrutura latente de **4 vocações espaciais nítidas**, resumidas em **3 eixos ortogonais que capturam 79,0% de toda a variância da cidade**.

---

## 2. A Redução de Dimensionalidade (PCA): De 7 Variáveis a 3 Eixos Puros

Conforme fundamentado na literatura de Aprendizado Estatístico (*James et al., 2023 — ISLP*; *Izbicki & Santos, 2020 — AME*), alimentar modelos de agrupamento com variáveis urbanas brutas infla artificialmente o peso de dimensões correlacionadas (como Renda e IPVS, com $r = -0,89$). O PCA realizou a rotação rígida da matriz de covariância, eliminando 100% da multicolinearidade e filtrando ruídos residuais:

* **$\text{PC}_1$ (44,6% da variância — Autovalor $\lambda_1 = 3,15$):** **Eixo de Centralidade, Dinamismo Econômico e Infraestrutura**.
  * *Cargas positivas:* Renda Média ($+0,45$), Proporção Comercial ($+0,43$), Densidade Cultural ($+0,40$) e Densidade de Ônibus ($+0,32$).
  * *Cargas negativas:* Distância aos Trilhos ($-0,42$) e IPVS Médio ($-0,40$).
* **$\text{PC}_2$ (22,8% da variância — Autovalor $\lambda_2 = 1,61$):** **Eixo de Demanda Popular e Adensamento Periférico**.
  * *Cargas positivas:* Densidade de Ônibus ($+0,52$), Densidade Demográfica ($+0,51$) e IPVS Médio ($+0,46$).
  * *Cargas negativas:* Renda Média ($-0,42$).
* **$\text{PC}_3$ (11,6% da variância — Autovalor $\lambda_3 = 0,82$):** **Eixo de Concentração Habitacional Pura**.
  * Carga dominante absoluta em Densidade Demográfica ($+0,83$), discriminando bairros residenciais verticais de áreas institucionais ou industriais esparsas.
* **Variância Acumulada nos 3 Primeiros PCs:** **79,0%**.

---

## 3. A Geometria do Biplot: O que Significa Cada Seta Vermelha?

No **Biplot 2D** ([`artifacts/figures/fig08_pca_biplot_2d.png`](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/artifacts/figures/fig08_pca_biplot_2d.png)):
* **Os Pontos:** Representam os **106 equipamentos da SPP**, coloridos pelo IPVS Médio (tons roxos/azuis = alta renda; tons amarelos/verdes = vulnerabilidade social).
* **As Setas Vermelhas:** Representam os **vetores de carga (*loadings*)** das 7 variáveis originais:
  1. **Sentido da Seta:** Aponta para a direção em que aquela variável cresce. Ativos posicionados na ponta da seta possuem valores muito acima da média municipal.
  2. **Comprimento da Seta:** Reflete a força da variável no plano 2D. Setas longas (Renda, Comércio, Trilhos, IPVS) são amplamente explicadas por $\text{PC}_1$ e $\text{PC}_2$.
  3. **Ângulo entre Setas ($\theta$):** Representa a correlação ($\cos \theta \approx r$). `Renda Média` e `IPVS Médio` apontam em direções quase opostas ($\theta \approx 180^\circ$, correlação negativa severa); `Proporção Comercial` e `Densidade Cultural` apontam juntas para o nordeste ($\theta \approx 20^\circ$, forte sinergia urbana).

---

## 4. Tabela Síntese: A Radiografia dos 4 Quadrantes do PCA

Ao particionar o plano cartesiano em torno do ponto zero $(0,0)$ — que representa a **média municipal padronizada** —, os 106 ativos se distribuem em 4 territórios vocacionais distintos:

| Variável Territorial Analisada | Q1: Centralidades Comerciais (Nordeste) | Q4: Polos Nobres e Alta Renda (Sudeste) | Q2: Periferias Densas / Ônibus (Noroeste) | Q3: Extremos Desconectados (Sudoeste) | Média Global da Carteira |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qtd. de Ativos na Carteira** | **16 ativos (15%)** | **32 ativos (30%)** | **37 ativos (35%)** | **21 ativos (20%)** | **106 ativos (100%)** |
| **Renda Média Domiciliar** | R\$ 5.160 | **R\$ 10.012** | R\$ 2.773 | R\$ 3.882 | R\$ 5.484 |
| **IPVS Médio (1 a 6)** | 2,57 | **1,59** | 3,23 | 2,90 | 2,58 |
| **Proporção Comercial na Bacia** | **45,8%** | 24,6% | 15,7% | 10,6% | 22,0% |
| **Distância ao Metrô/Trem mais Próximo** | **311 metros** | 577 metros | 2.167 metros | **2.841 metros** | 1.552 metros |
| **Linhas-Estação de Metrô no Raio 15 min** | **4,8 linhas** | 2,0 linhas | 0,3 linhas | 0,2 linhas | 1,5 linhas |
| **Densidade de Ônibus ($\text{paradas/km}^2$)** | **47,7 paradas** | 27,5 paradas | 29,8 paradas | 19,6 paradas | 29,7 paradas |
| **Densidade Habitacional ($\text{hab/km}^2$)** | **16.990 hab** | 10.510 hab | 15.182 hab | 8.557 hab | 12.762 hab |
| **Densidade Cultural ($\text{equip/km}^2$)** | **4,01 equip** | 0,97 equip | 0,37 equip | 0,28 equip | 1,09 equip |
| **População Residente Média (15 min)** | **59.825 hab** | 40.199 hab | 54.873 hab | 32.138 hab | 46.684 hab |

---

## 5. Estresse das Zonas de Fronteira e a 3ª Dimensão Oculta ($PC_3$)

A inspeção detalhada revelou nuances cruciais que uma leitura superficial não capturaria:

### A. Por que ativos de classe média (Pirituba, Aricanduva, Centro TEA) caíram no Quadrante 4?
1. **Eles estão colados no Ponto Zero ($PC_1 \approx 0$):**  
   * `Centro TEA`: $PC_1 = +0,03$ | Renda R\$ 3.629  
   * `Cemitério da Freguesia do Ó`: $PC_1 = +0,02$ | Renda R\$ 5.674  
   * `Cemitério da Penha`: $PC_1 = +0,18$ | Renda R\$ 4.195  
   * `Terminal Pirituba`: $PC_1 = +0,45$ | Renda R\$ 4.770  
   * `Terminal Aricanduva`: $PC_1 = +0,54$ | Renda R\$ 5.865  
   * Enquanto o "Núcleo Nobre" (Pinheiros, Ibirapuera, Araçá) tem $PC_1 > +1,70$, esses ativos estão na **fronteira neutra municipal**, representando a classe média tradicional de São Paulo.
2. **Por que caíram no hemisfério inferior ($PC_2 < 0$)?**  
   * O eixo $PC_2$ é impulsionado positivamente por *densidade habitacional alta* e *muitas paradas de ônibus*.  
   * O `Centro TEA` (marginal do Tietê / Santana) tem densidade habitacional de apenas **1.560 hab/km²** (área predominantemente viária e institucional). A falta de densidade residencial derrubou seu $PC_2$ para **$-1,21$**, empurrando-o para a metade inferior do gráfico!
3. **A Revelação do $PC_3$:**  
   * O $PC_3$ mede exclusivamente concentração habitacional ($+0,83$ de carga em densidade demográfica). No $PC_3$, o `Centro TEA` tem score de **$-2,63$** (o mais baixo da carteira). Em 3D, ele está completamente isolado do Ibirapuera.

### B. O Caso do Complexo do Anhembi no Quadrante 3
O Anhembi caiu no Q3 ($PC_1 = -0,46, PC_2 = -1,96$). Sua renda não é baixa (R\$ 4.723), mas sua bacia é um **vazio habitacional** (pavilhões de feiras e pista do Sambódromo, com densidade de 3.460 hab/km²) e a estação de metrô fica a 1.560 m a pé. Ele foi classificado como Q3 pela **desconexão física de caminhabilidade**, e não pela pobreza!

### C. O Caso do Terminal Grajaú no Quadrante 1
O Grajaú tocou o Q1 ($PC_1 = +0,10, PC_2 = +1,54$) mesmo com renda de R\$ 2.500 porque possui **estação de trem a 0 metros**, **171 paradas de ônibus** e altíssimo fluxo comercial popular.

---

## 6. Tabela Completa dos 106 Equipamentos por Quadrante

### Quadrante 1: Centralidades Comerciais Hiperconectadas (16 ativos)
`Terminal Bandeira`, `Vale do Anhangabaú`, `Biblioteca Mário de Andrade`, `Terminal Amaral Gurgel`, `Esplanada da Liberdade`, `Parque Dom Pedro II`, `Terminal Parque Dom Pedro II`, `Terminal Mercado`, `Mercado Kinjo Yamato`, `Terminal Princesa Isabel`, `Mercado Paulistano (Mercadão)`, `Centro Cultural Vila Itororó`, `Parada 14 Bis (Elevadores)`, `Terminal Sacomã`, `Centro Cultural da Penha`, `Terminal Grajaú`.

### Quadrante 4: Polos de Alta Renda e Bairros Nobres (32 ativos)
* **Núcleo Nobre:** `Terminal Pinheiros`, `Parque do Ibirapuera`, `Pacaembu`, `Parque Trianon`, `Praça Alexandre de Gusmão`, `Parque Mário Covas`, `Cemitério da Consolação`, `Cemitério do Araçá`, `Cemitério São Paulo (Pinheiros)`, `Baixo do Viaduto Antártica`, `Baixo do Viaduto Lapa`, `Terminal Lapa`, `Tendal da Lapa (Áreas 11 e 12)`, `Terminal Santo Amaro`, `Mercado de Santo Amaro`, `Cemitério de Santo Amaro`, `Terminal Água Espraiada`, `CEU Carrão`, `Cemitério da Quarta Parada`, `Cemitério da Vila Mariana`, `Campo de Marte`, `Cemitério da Lapa`, `Cemitério de Santana`.
* **Transição de Classe Média:** `Terminal Vila Prudente`, `Terminal João Dias`, `Parque Jardim da Felicidade`, `Terminal Aricanduva`, `Terminal Pirituba`, `Cemitério da Penha`, `Centro TEA`, `Cemitério da Freguesia do Ó`.

### Quadrante 2: Periferias Densas com Alta Demanda Social e Ônibus (37 ativos)
`Cemitério São Luis`, `Terminal Jardim Ângela`, `Terminal Capelinha`, `Terminal Cidade Tiradentes`, `CEU São Miguel`, `Terminal Sapopemba`, `Terminal São Mateus`, `Terminal Itaquera`, `Terminal Vila Carrão`, `Terminal Campo Limpo`, `Terminal Guarapiranga`, `CEU Grajaú`, `Terminal Estação Varginha`, `CEU São Pedro`, `CEU Cidade A.E. Carvalho`, `CEU Pirajussara`, `Cemitério do Lajeado`, `CEU Cidade Tiradentes`, `CEU Parque do Carmo`, `Cemitério São Pedro`, `CEU Jaguaré`, `CEU Vila Alpina`, `Crematório da Vila Alpina`, `CEU Parque Novo Mundo`, `Cemitério Vila Formosa II`, `CEU Pinheirinho`, `CEU Butantã`, `CEU Paz`, `Cemitério Vila Formosa I`, `CEU Taipas`, `Terminal Casa Verde`, `CEU Meninos`, `Parque do Lajeado`, `CEU Parque Veredas`, `Terminal Grajaú (Expansão)`, `Cemitério de Itaquera`, `CEU Cidade Dutra`.

### Quadrante 3: Extremos Desconectados e Bacias Esparsas (21 ativos)
`Terminal Hidroviário Cantinho do Céu`, `CEU Vila Gilda`, `Terminal Parelheiros`, `Cemitério de Parelheiros`, `Cemitério Dom Bosco (Perus)`, `Parque Eucaliptos`, `CEU Formosa`, `Terminal Capão Redondo`, `Cemitério São Luis (Gleba B)`, `Terminal Jardim Ângela (Área 2)`, `Cemitério do Campo Grande`, `Cemitério Vila Nova Cachoeirinha`, `Parque Jacintho Alberto`, `CEU Feitiço da Vila`, `Cemitério da Saudade`, `Parque Brigadeiro Faria Lima`, `Complexo do Anhembi`, `CEU Capão Redondo`, `Cemitério Tremembé`, `Terminal Penha`, `Terminal São Miguel`.

---

## 7. Implicações Diretas para a Modelagem de Contratos de PPP da SPP

| Quadrante Territorial | Vocação Econômica Predominante | Diretriz Contratual Recomendada para a SPP |
| :--- | :--- | :--- |
| **Q1: Centralidade Comercial** | Máximo fluxo de pedestres, publicidade e conveniência | Concessão patrocinada/comum com outorga onerosa, exploração intensa de publicidade OOH (painéis de LED), locações de varejo e serviços rápidos. |
| **Q4: Polos de Alta Renda** | Altíssimo poder aquisitivo e baixa vulnerabilidade | Concessões com outorga inicial expressiva, atração de investimentos privados em gastronomia qualificada e entretenimento; risco de demanda 100% privado (subsídio zero). |
| **Q2: Periferias Densas** | Grande concentração popular e dependência de transporte | PPPs sociais ancoradas em **Contraprestação Pública de Disponibilidade**, metas rigorosas de conservação e oferta de serviços essenciais à comunidade (cursos, esporte, assistência). |
| **Q3: Extremos Desconectados** | Baixo dinamismo comercial e desafios de acessibilidade | Parcerias de impacto e reestruturação urbana com investimento público indutor, foco em preservação ambiental (mananciais/parques naturais) e regularização de serviços. |

---

## 8. Ponte Metodológica para o K-Means (Próximo Passo)

Os 4 quadrantes do PCA fornecem uma radiografia visual poderosa, mas utilizam uma régua rígida no zero ($PC_1 > 0$ e $PC_2 > 0$).
Na Fase 3.4/3.5, aplicaremos o **agrupamento K-Means diretamente sobre o espaço tridimensional contínuo ($PC_1, PC_2, PC_3$)**:
1. O algoritmo agrupará as zonas de transição em clusters intermediários próprios via distância euclidiana esférica;
2. Testaremos $k \in [2, 8]$ via **Curva do Cotovelo (*Elbow*)**, **Coeficiente de Silhueta** e **Dendrograma Hierárquico (*Ward Linkage*)** para definir o número ótimo de clusters;
3. Geraremos o **Produto 1**, com a atribuição definitiva dos 106 ativos e o batismo técnico dos perfis para entrega à diretoria da SPP.

