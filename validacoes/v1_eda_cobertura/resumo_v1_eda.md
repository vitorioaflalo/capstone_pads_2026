# Resumo Executivo — Fase V1: Auditoria de EDA e Qualidade de Dados por Bacia

## 1. Cobertura Censitária, IPVS, IPTU e Divisa Municipal (n = 106 ativos)

A auditoria espacial das bacias de 15 minutos (`R_offset + 1.000 m`) frente às bases do Censo 2022, IPVS SEADE, IPTU 2026 e limite municipal de São Paulo apresentou os seguintes indicadores:

| Indicador de Cobertura | Mediana | Mínimo | Ativos `< 80%` |
| :--- | :---: | :---: | :---: |
| População com Renda IBGE válida (`%`) | 100,00% | 100,00% | 0 |
| População com classificação IPVS válida (`%`) | 99,69% | 95,82% | 0 |
| Área de quadras com match no IPTU 2026 (`%`) | 100,00% | 86,06% | 0 |
| Área da bacia dentro do município de SP (`%`) | 100,00% | 56,63% | 5 |

**Ativos sinalizados com cobertura `< 80%` por corte na divisa municipal:**
1. **Terminal Campo Limpo** (`id=77`): 56,63% em SP (43,37% fora do município).
2. **Cemitério Dom Bosco** (`id=20`): 62,22% em SP (37,78% fora do município).
3. **Cemitério do Lajeado** (`id=19`): 73,16% em SP (26,84% fora do município).
4. **CEU Pirajussara** (`id=48`): 73,79% em SP (26,21% fora do município).
5. **Parque Eucaliptos** (`id=65`): 76,02% em SP (23,98% fora do município).

Como todas as densidades de infraestrutura e população são divididas pela área efetivamente coberta em SP (`area_coberta_sp_km2` / `area_entorno_estrito_sp_km2`), não há viés de subestimação por denominador inflado nesses 5 casos, embora representem bacias com menor área amostral observada.

---

## 2. Anomalias Cadastrais e Proximidade Espacial

- **Áreas declaradas zeradas (`area_declarada_m2 == 0`):** 2 ativos (`Parada 14 Bis (Sistema de Elevadores)`, `id=60`; e `Terminal Hidroviário Cantinho do Céu`, `id=84`). Ambos recebem `r_offset_m = 0` e bacia circular pura de 1.000 m.
- **Pares espacialmente colados (`< 100 m`):** 2 pares identificados:
  - `Centro Cultural Tendal da Lapa - Área 11` (`id=28`) e `Área 12` (`id=29`): distância de **0,00 m** (mesma coordenada cadastral; 105 coordenadas únicas para 106 ativos).
  - `Terminal Mercado` (`id=91`) e `Terminal Parque Dom Pedro II` (`id=93`): distância de **92,79 m**.

---

## 3. Heterogeneidade Territorial por Tipologia de Ativo

A carteira distribui-se em: **Terminais** (36), **CEUs** (22), **Cemitérios** (22), **Cultura/Outros** (13), **Parques** (10) e **Mercados** (3). Conforme detalhado em [estatisticas_por_tipologia.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v1_eda_cobertura/tabelas/estatisticas_por_tipologia.csv) e [eda_boxplots_por_tipologia.png](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v1_eda_cobertura/figuras/eda_boxplots_por_tipologia.png), observa-se forte dispersão intra-tipologia (ex.: terminais e cemitérios distribuídos tanto em áreas centrais de alta renda e comércio quanto em áreas periféricas de alta vulnerabilidade), o que justifica a segmentação por perfil territorial do entorno em vez de agrupamento por tipologia física.

---

## Arquivos Gerados
- [cobertura_bacias_spp.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v1_eda_cobertura/tabelas/cobertura_bacias_spp.csv)
- [pares_proximos_e_areas_zero.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v1_eda_cobertura/tabelas/pares_proximos_e_areas_zero.csv)
- [estatisticas_por_tipologia.csv](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v1_eda_cobertura/tabelas/estatisticas_por_tipologia.csv)
- [eda_boxplots_por_tipologia.png](file:///c:/Users/vitorio.aflalo/OneDrive%20-%20SP%20PARCERIAS/%C3%81rea%20de%20Trabalho/ESTUDO/INSPER/CAPSTONE/APLICACAO/validacoes/v1_eda_cobertura/figuras/eda_boxplots_por_tipologia.png)
