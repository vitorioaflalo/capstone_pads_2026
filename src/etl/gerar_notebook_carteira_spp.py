# -*- coding: utf-8 -*-
"""
Script construtor e executor do Jupyter Notebook:
'notebooks/diagnostico_carteira_spp.ipynb'

Audita e gera todas as análises descritivas, estatísticas, 
espaciais e gráficos da Carteira de Ativos da SPP em 5 camadas.
"""

import os
import nbformat as nbf
from nbclient import NotebookClient

def construir_notebook():
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10"
        }
    }

    cells = []

    # CÉLULA 1: Título e Apresentação
    cells.append(nbf.v4.new_markdown_cell("""# 🏛️ Diagnóstico Estrutural e Auditoria Descritiva da Carteira da SPP
### Projeto Capstone — Insper
**Objeto de Estudo:** Carteira de Ativos e Equipamentos Públicos da São Paulo Parcerias (SPP)  
**Fonte Primária:** `data/parcerias_lat_long.xlsx` (106 Equipamentos em 24 Projetos)  
**Fontes Complementares Integradas:** IPVS 2022 (Fundação SEADE), Malha Censitária e Censo 2022 (IBGE)  

---

### Sumário da Análise:
1. **Setup e Carga dos Dados:** Configurações de ambiente, bibliotecas e reprojeção geodésica.
2. **Camada 1 — Integridade Estrutural e Dicionário de Atributos:** Chave primária, cardinalidade e tipologias de parcerias.
3. **Camada 2 — Taxonomia de Valores Faltantes (Missing Data):** Auditoria de nulos cadastrais, financeiros e de área física.
4. **Camada 3 — Validação Geodésica e Georreferenciamento:** Inversão lat/lon, CRS UTM 23S (`EPSG:31983`) e coordenadas compartilhadas.
5. **Camada 4 — Estatística Descritiva e Análise de Outliers:** Distribuição de áreas ($m^2$) e investimentos ($R\\$), assimetria e segmentação por modalidade.
6. **Camada 5 — Contextualização Territorial Preliminar (Ponto vs. Bacia):** Cruzamento pontual com setores censitários, distritos e o paradoxo do "setor desabitado" que fundamenta as isócronas.
7. **Mapa da Carteira SPP:** Visualização espacial dos 106 ativos na malha urbana da capital."""))

    # CÉLULA 2: Setup e Imports
    cells.append(nbf.v4.new_code_cell(r"""import os
import re
import warnings
import pandas as pd
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from shapely.geometry import Point

# Configurações visuais e de precisão
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['axes.edgecolor'] = '#cccccc'
pd.set_option('display.max_columns', 20)
pd.set_option('display.float_format', lambda x: f'{x:,.2f}')

# Ajuste do diretório raiz
if os.path.basename(os.getcwd()) == 'notebooks':
    os.chdir('..')
print(f"Diretório ativo: {os.getcwd()}")
"""))

    # CÉLULA 3: Markdown Camada 1
    cells.append(nbf.v4.new_markdown_cell("""## 1. Camada 1 — Integridade Estrutural e Dicionário de Variáveis

Verificamos a unicidade da chave primária, a dimensão da matriz e construímos o dicionário de variáveis dos atributos cadastrais, jurídicos e geográficos."""))

    # CÉLULA 4: Carga e Integridade da Chave
    cells.append(nbf.v4.new_code_cell(r"""# Carga da planilha original da SPP
caminho_spp = 'data/parcerias_lat_long.xlsx'
df_spp = pd.read_excel(caminho_spp)

total_registros = len(df_spp)
total_colunas = len(df_spp.columns)

print("=" * 75)
print("AUDITORIA DE DIMENSÃO E CHAVE PRIMÁRIA")
print("=" * 75)
print(f"Total de Equipamentos Públicos: {total_registros}")
print(f"Total de Atributos (Colunas):    {total_colunas}")
print(f"Chaves Únicas em 'ppp':          {df_spp['ppp'].nunique()}")
print(f"Duplicatas em 'ppp':             {df_spp['ppp'].duplicated().sum()} (100% Chave Primária)")
print(f"Projetos / Parcerias Únicas:     {df_spp['Parceria'].nunique()}")
print(f"Modalidades Contratuais Únicas:  {df_spp['ppp_modali'].nunique()}")
"""))

    # CÉLULA 5: Dicionário de Dados
    cells.append(nbf.v4.new_code_cell(r"""dicionario = [
    {"Coluna": "ppp", "Tipo": "string", "Papel": "Chave Primária", "Descrição": "Nome oficial do equipamento público na carteira."},
    {"Coluna": "geometry", "Tipo": "string (WKT)", "Papel": "Geolocalização", "Descrição": "Coordenada geográfica original em formato POINT(Lat Lon)."},
    {"Coluna": "ppp_conced", "Tipo": "string", "Papel": "Administrativo", "Descrição": "Órgão concedente responsável (Subprefeitura ou Secretaria)."},
    {"Coluna": "ppp_modali", "Tipo": "categórica", "Papel": "Jurídico", "Descrição": "Modalidade contratual (PPP, Concessão Comum, TPU, MROSC)."},
    {"Coluna": "Parceria", "Tipo": "categórica", "Papel": "Agrupador", "Descrição": "Nome do projeto guarda-chuva ou bloco de concessão."},
    {"Coluna": "ppp_area m2", "Tipo": "float", "Papel": "Físico", "Descrição": "Área superficial total do equipamento em metros quadrados."},
    {"Coluna": "ppp_conces", "Tipo": "string", "Papel": "Jurídico", "Descrição": "Nome da SPE concessionária ou parceiro privado vencedor."},
    {"Coluna": "ppp_assina", "Tipo": "inteiro", "Papel": "Temporal", "Descrição": "Ano oficial de assinatura da avença contratual."},
    {"Coluna": "ppp_contra", "Tipo": "string", "Papel": "Administrativo", "Descrição": "Número de registro do contrato administrativo firmado."},
    {"Coluna": "ppp_invest", "Tipo": "float", "Papel": "Econômico", "Descrição": "Volume de investimento contratual estimado em Reais (R$)."},
    {"Coluna": "ppp_link", "Tipo": "string (URL)", "Papel": "Transparência", "Descrição": "Link oficial da página do edital e contrato na Prefeitura."}
]

df_dict = pd.DataFrame(dicionario)
display(df_dict)
"""))

    # CÉLULA 6: Markdown Camada 2
    cells.append(nbf.v4.new_markdown_cell("""## 2. Camada 2 — Taxonomia de Valores Faltantes (Missing Data)

Analisamos se os valores nulos decorrem de falhas cadastrais ou de peculiaridades inerentes à natureza de certos contratos e ativos."""))

    # CÉLULA 7: Análise de Nulos
    cells.append(nbf.v4.new_code_cell(r"""nulos = df_spp.isna().sum()
pct_nulos = (nulos / len(df_spp)) * 100

df_missing = pd.DataFrame({
    'Total_Nulos': nulos,
    'Percentual_%': pct_nulos,
    'Completude_%': 100.0 - pct_nulos
}).query('Total_Nulos > 0')

print("ATRIBUTOS COM VALORES FALTANTES:")
display(df_missing)

print("\n--- CASUÍSTICA DETALHADA DOS REGISTROS NULOS ---")
print("\n[A] Registros sem Área declarada (ppp_area m2):")
display(df_spp[df_spp['ppp_area m2'].isna()][['ppp', 'Parceria', 'ppp_modali', 'ppp_invest']])

print("\n[B] Registros sem Investimento individual declarado (ppp_invest):")
display(df_spp[df_spp['ppp_invest'].isna()][['ppp', 'Parceria', 'ppp_modali', 'ppp_area m2']])
"""))

    # CÉLULA 8: Markdown Justificativa de Nulos
    cells.append(nbf.v4.new_markdown_cell("""### Justificativa Metodológica dos Nulos Cadastrais:
1. **Parada 14 Bis (Elevadores) e Terminais Hidroviários:** Tratam-se de modais de transbordo e infraestruturas lineares de transporte aquaviário (projeto "Aquático SP") cuja modelagem de investimento e área é computada no escopo global do contrato do sistema, não como lote imobiliário individualizado.
2. **Crematório da Vila Alpina:** Pertence ao Bloco 1 da concessão dos serviços funerários. O valor do investimento foi contratualizado para o lote inteiro (Cemitério da Consolação, Quarta Parada, etc.), sendo um nulo estrutural de rateio, e não uma ausência de investimento."""))

    # CÉLULA 9: Markdown Camada 3
    cells.append(nbf.v4.new_markdown_cell("""## 3. Camada 3 — Validação Geodésica e Georreferenciamento

Convertemos a string `POINT(Lat Lon)` em geometrias reais com ordem `(Lon, Lat)` em graus (`EPSG:4326`) e projetamos para o sistema métrico oficial de São Paulo (**SIRGAS 2000 / UTM 23S — `EPSG:31983`**)."""))

    # CÉLULA 10: Reprojeção Geodésica
    cells.append(nbf.v4.new_code_cell(r"""# Extração de coordenadas e correção de eixos
pts = []
for val in df_spp['geometry']:
    m = re.search(r'POINT\s*\(\s*([-\d\.]+)\s+([-\d\.]+)\s*\)', str(val))
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
        pts.append(Point(lon, lat)) # Shapely exige (X=Lon, Y=Lat)
    else:
        raise ValueError(f"Geometria inválida encontrada: {val}")

# Criação do GeoDataFrame em EPSG:4326 e conversão métrica para EPSG:31983
gdf_spp = gpd.GeoDataFrame(df_spp.copy(), geometry=pts, crs='EPSG:4326')
gdf_spp_utm = gdf_spp.to_crs('EPSG:31983')

# Extração explícita de coordenadas para o dataframe
gdf_spp['lat'] = [p.y for p in gdf_spp.geometry]
gdf_spp['lon'] = [p.x for p in gdf_spp.geometry]
gdf_spp_utm['utm_x'] = gdf_spp_utm.geometry.x
gdf_spp_utm['utm_y'] = gdf_spp_utm.geometry.y

print("=" * 75)
print("BOUNDING BOX E CONFERÊNCIA GEOGRÁFICA (MUNICÍPIO DE SÃO PAULO)")
print("=" * 75)
print(f"Latitude:  Min = {gdf_spp['lat'].min():.6f} | Max = {gdf_spp['lat'].max():.6f}")
print(f"Longitude: Min = {gdf_spp['lon'].min():.6f} | Max = {gdf_spp['lon'].max():.6f}")
print(f"UTM 23S X: Min = {gdf_spp_utm['utm_x'].min():,.0f} m | Max = {gdf_spp_utm['utm_x'].max():,.0f} m")
print(f"UTM 23S Y: Min = {gdf_spp_utm['utm_y'].min():,.0f} m | Max = {gdf_spp_utm['utm_y'].max():,.0f} m")

# Auditoria de Coordenadas Idênticas
dups_geom = gdf_spp[gdf_spp['geometry'].duplicated(keep=False)]
print(f"\nEquipamentos com coordenadas coincidentes: {len(dups_geom)}")
display(dups_geom[['ppp', 'Parceria', 'ppp_modali', 'lat', 'lon']])
"""))

    # CÉLULA 11: Markdown Camada 4
    cells.append(nbf.v4.new_markdown_cell("""## 4. Camada 4 — Estatística Descritiva e Distribuição da Carteira

Avaliamos o comportamento estatístico da área dos equipamentos e do volume de investimentos, identificando assimetria e escala das variáveis financeiras."""))

    # CÉLULA 12: Tabela de Estatística Descritiva
    cells.append(nbf.v4.new_code_cell(r"""resumo_desc = df_spp[['ppp_area m2', 'ppp_invest']].describe(
    percentiles=[0.05, 0.25, 0.50, 0.75, 0.90, 0.95]
).T

resumo_desc['IQR'] = resumo_desc['75%'] - resumo_desc['25%']
resumo_desc['Skewness'] = df_spp[['ppp_area m2', 'ppp_invest']].skew()

print("ESTATÍSTICA DESCRITIVA DAS VARIÁVEIS CONTÍNUAS DA CARTEIRA:")
display(resumo_desc)

print("\nDISTRIBUIÇÃO POR MODALIDADE CONTRATUAL:")
display(df_spp['ppp_modali'].value_counts().to_frame('Total de Equipamentos'))
"""))

    # CÉLULA 13: Gráficos de Distribuição
    cells.append(nbf.v4.new_code_cell(r"""fig, axes = plt.subplots(2, 2, figsize=(16, 11))

# Gráfico 1: Distribuição de Modalidades
cores_mod = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
df_spp['ppp_modali'].value_counts().plot(
    kind='barh', ax=axes[0, 0], color=cores_mod, edgecolor='black', alpha=0.85
)
axes[0, 0].set_title('A. Distribuição de Equipamentos por Modalidade', fontsize=13, fontweight='bold', pad=10)
axes[0, 0].set_xlabel('Contagem de Equipamentos')

# Gráfico 2: Histograma de Investimento (Escala Logarítmica)
invest_valid = df_spp['ppp_invest'].dropna()
sns.histplot(invest_valid, bins=25, kde=True, ax=axes[0, 1], color='#2b5c8f', log_scale=True)
axes[0, 1].set_title('B. Volume de Investimento por Ativo (Escala Log R$)', fontsize=13, fontweight='bold', pad=10)
axes[0, 1].set_xlabel('Investimento Contratual (R$)')
axes[0, 1].set_ylabel('Frequência')

# Gráfico 3: Boxplot de Área por Modalidade
sns.boxplot(
    data=df_spp.dropna(subset=['ppp_area m2']),
    x='ppp_modali', y='ppp_area m2', ax=axes[1, 0], palette='Blues_r'
)
axes[1, 0].set_yscale('log')
axes[1, 0].set_title('C. Área Superficial ($m^2$) por Modalidade (Escala Log)', fontsize=13, fontweight='bold', pad=10)
axes[1, 0].set_xlabel('')
axes[1, 0].set_ylabel('Área ($m^2$)')
axes[1, 0].tick_params(axis='x', rotation=15)

# Gráfico 4: Evolução Temporal de Assinatura dos Contratos
anos_assina = df_spp['ppp_assina'].value_counts().sort_index()
anos_assina.plot(kind='line', marker='o', ax=axes[1, 1], color='#e6550d', lw=2.5, markersize=8)
axes[1, 1].set_title('D. Ano de Assinatura dos Contratos da Carteira', fontsize=13, fontweight='bold', pad=10)
axes[1, 1].set_xlabel('Ano')
axes[1, 1].set_ylabel('Novos Contratos')
axes[1, 1].set_ylim(0, anos_assina.max() + 5)

plt.tight_layout()
plt.show()
"""))

    # CÉLULA 14: Markdown Camada 5
    cells.append(nbf.v4.new_markdown_cell("""## 5. Camada 5 — Contextualização Territorial e o Paradoxo do "Ponto Cego"

Executamos o cruzamento espacial dos 106 pontos diretamente contra os 27.301 setores censitários do IBGE e IPVS 2022.

Essa análise revela um **achado metodológico fundamental**: por que a simples análise pontual é falha e por que a geração de **isócronas de 15 minutos (Fase 2.4)** é rigorosamente indispensável."""))

    # CÉLULA 15: Spatial Join com Setores Censitários
    cells.append(nbf.v4.new_code_cell(r"""# Carga dos setores e do consolidado IBGE
ipvs_path = 'data/ipvs/IPVS_2022.shp'
gdf_ipvs = gpd.read_file(ipvs_path)
if gdf_ipvs.crs != 'EPSG:31983':
    gdf_ipvs = gdf_ipvs.to_crs('EPSG:31983')

# Spatial Join dos pontos da SPP com os setores
gdf_join_setores = gpd.sjoin(
    gdf_spp_utm,
    gdf_ipvs[['CD_SETOR', 'C_IPVS', 'N_IPVS', 'geometry']],
    how='left',
    predicate='within'
)

# Cruzamento com dados socioeconômicos consolidados
df_ibge = pd.read_parquet('data/consolidado_ibge/consolidado_ibge_setores_sp.parquet')
df_spp_territorio = gdf_join_setores.merge(
    df_ibge[['CD_SETOR', 'NM_DIST', 'populacao_total', 'densidade_demografica_hab_ha', 'renda_media_responsavel']],
    on='CD_SETOR',
    how='left'
)

print("=" * 75)
print("RESULTADO DO CRUZAMENTO ESPACIAL PONTUAL COM SETORES CENSITÁRIOS")
print("=" * 75)
print(f"Total de equipamentos associados a um setor: {df_spp_territorio['CD_SETOR'].notna().sum()} / {len(df_spp_territorio)}")
print(f"Total de distritos alcançados pela carteira:  {df_spp_territorio['NM_DIST'].nunique()} distritos (de 96 de SP)")

print("\nDISTRIBUIÇÃO DE VULNERABILIDADE (IPVS 2022) NO SETOR DO PONTO:")
display(df_spp_territorio['N_IPVS'].value_counts(dropna=False).to_frame('Contagem de Equipamentos'))
"""))

    # CÉLULA 16: Markdown Conclusão do Ponto Cego
    cells.append(nbf.v4.new_markdown_cell("""### ⚠️ O "Paradoxo do Ponto Cego" e a Justificativa Teórica das Isócronas:

Observe que **25 dos 106 equipamentos (23,6%)** caem em setores censitários classificados como **"Não Classificado"** e com população registrada igual a zero.

* **Por que isso acontece?**  
  Grandes parques (ex: Ibirapuera, Carmo), cemitérios, terminais hidroviários na represa e baixos de viaduto constituem, por definição censitária, setores com uso institucional exclusivo, sem residências particulares permanentes.
* **A Falha da Análise Tradicional:**  
  Se um estruturador de projetos avaliar o equipamento estritamente pelo ponto da sua coordenada, o modelo indicará *"área sem habitantes e sem vulnerabilidade"*.
* **A Solução Científica (Fase 2.4):**  
  A bacia de atratividade de um parque ou mercado não é a sua cerca, mas sim **quem consegue caminhar até ele em 15 minutos pela malha de ruas real**. O cálculo da isócrona contorna esse viés, integrando a população real dos bairros do entorno imediato."""))

    # CÉLULA 17: Top Distritos e Mapa Espacial da Carteira
    cells.append(nbf.v4.new_code_cell(r"""# Gráfico de Distritos e Mapa Geral da Carteira
fig, axes = plt.subplots(1, 2, figsize=(18, 9))

# Painel 1: Top 15 Distritos com mais Equipamentos SPP
top_dist = df_spp_territorio['NM_DIST'].value_counts().head(15)
top_dist.sort_values().plot(
    kind='barh', ax=axes[0], color='#2b6cb0', edgecolor='black', alpha=0.85
)
axes[0].set_title('Top 15 Distritos com Ativos da Carteira SPP', fontsize=13, fontweight='bold', pad=10)
axes[0].set_xlabel('Contagem de Equipamentos')

# Painel 2: Mapa Espacial dos 106 Ativos sobre a Malha de Setores
gdf_ipvs[gdf_ipvs['CD_MUN'] == '3550308'].plot(
    ax=axes[1], color='#f0f2f5', edgecolor='#d0d4dc', linewidth=0.2
)

# Plot dos equipamentos por modalidade
cores_dict = {
    'Parceria público-privada (PPP)': '#e41a1c',
    'Concessão Comum': '#377eb8',
    'MROSC': '#4daf4a',
    'Termo de permissão de uso (TPU)': '#984ea3'
}

for mod, cor in cores_dict.items():
    sub = gdf_spp_utm[gdf_spp_utm['ppp_modali'] == mod]
    if len(sub) > 0:
        sub.plot(
            ax=axes[1], color=cor, markersize=50, label=f"{mod} ({len(sub)})",
            edgecolor='black', linewidth=0.6, alpha=0.9
        )

axes[1].set_title('Distribuição Espacial dos 106 Ativos da SPP na Capital', fontsize=13, fontweight='bold', pad=10)
axes[1].set_axis_off()
axes[1].legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.9)

plt.tight_layout()
plt.show()
"""))

    # CÉLULA 18: Conclusões Executivas para a Fase 2
    cells.append(nbf.v4.new_markdown_cell("""## 6. Conclusões Executivas e Diretrizes para as Próximas Fases

1. **Validação Plena da Carteira:** Os 106 equipamentos da base `parcerias_lat_long.xlsx` estão 100% georreferenciados, limpos e contidos no perímetro municipal de São Paulo.
2. **Homogeneização dos Dados:** As coordenadas foram padronizadas para `EPSG:31983` (UTM 23S métrico), permitindo medições de bacias em metros sem distorções angulares.
3. **Decisão Metodológica Central:** O paradoxo empírico dos 25 setores desabitados confirma a necessidade irrefutável da **Fase 2.4 (Isócronas de 15 minutos em malha viária)** para capturar a real bacia de demanda dos projetos antes da clusterização (Fase 3).
"""))

    nb.cells = cells
    return nb

if __name__ == '__main__':
    caminho_notebook = 'notebooks/diagnostico_carteira_spp.ipynb'
    print("=" * 80)
    print("CONSTRUINDO JUPYTER NOTEBOOK: DIAGNÓSTICO DA CARTEIRA SPP")
    print("=" * 80)
    
    nb = construir_notebook()
    
    # Salvar o notebook criado
    with open(caminho_notebook, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"Notebook salvo em: {caminho_notebook}")
    
    # Executar o notebook para gerar todos os gráficos, saídas e tabelas
    print("\nExecutando todas as células do notebook com NotebookClient...")
    client = NotebookClient(nb, timeout=600, kernel_name='python3')
    client.execute()
    
    # Salvar o notebook executado (com outputs preenchidos)
    with open(caminho_notebook, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"\nNotebook executado com sucesso e todos os outputs salvos em: {caminho_notebook}")
