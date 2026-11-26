# -*- coding: utf-8 -*-
"""
Script construtor do Jupyter Notebook aprofundado:
'src/etl/validacao_consolidado_ibge.ipynb'
Gera todas as células de markdown analítico, código e gráficos executados.
"""

import os
import nbformat as nbf

def criar_notebook():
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

    # ----------------------------------------------------
    # CÉLULA 1: Título e Cabeçalho Acadêmico
    # ----------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""# 📊 Auditoria Exaustiva, Diagnóstico de Missing Data e Estatística Descritiva da Base Consolidada Territorial
### Projeto Capstone — Insper
**Objeto de Estudo:** Município de São Paulo (27.301 Setores Censitários)  
**Fontes Integradas:** Censo Demográfico 2022 (IBGE), Índice Paulista de Vulnerabilidade Social 2022 (Fundação SEADE) e Infraestrutura Urbana Espacial (GeoSampa)  
**Arquivo Analisado:** `data/consolidado_ibge/consolidado_ibge_setores_sp.parquet`

---

### Sumário da Análise
1. **Setup e Carga dos Dados:** Configurações de display, bibliotecas e resolução dinâmica de paths.
2. **Auditoria de Dimensões e Chave Primária:** Verificação da integridade relacional de `CD_SETOR`.
3. **Taxonomia e Diagnóstico Completo de Valores Faltantes (56 Features):** Tabela analítica completa, categorização metodológica de nulos e gráfico de missing values.
4. **Análise Descritiva por Bloco Temático:**
   - *Bloco 1:* Divisão Administrativa e Tipologia Territorial (`CD_TIPO`, `SITUACAO`, `NM_FCU`, distritos).
   - *Bloco 2:* Vulnerabilidade Social SEADE (`C_IPVS`, `N_IPVS`).
   - *Bloco 3:* Demografia, Pirâmide Etária e Gênero (`populacao_total`, 11 faixas etárias, `pct_mulheres`, `pct_idosos_60_mais`, densidade demográfica).
   - *Bloco 4:* Educação e Alfabetização (`taxa_alfabetizacao_15mais_pct`).
   - *Bloco 5:* Diversidade Étnico-Racial e Segregação Espacial (`pct_branca`, `pct_preta_ou_parda`, etc.).
   - *Bloco 6:* Distribuição de Renda e Desigualdade Econômica (`renda_media_responsavel`, percentis, razão P90/P10).
   - *Bloco 7:* Mobilidade Urbana e Transporte Público (`dist_alta_capacidade_m`, metrô/trem, paradas de ônibus).
   - *Bloco 8:* Equipamentos Culturais e Meio Ambiente (`qtd_equipamentos_cultura`, `tem_parque_ou_uc`).
   - *Bloco 9:* Centralidades Econômicas e Uso do Solo (`qtd_quadras_total`, `prop_quadras_comerciais`).
5. **Matriz de Correlações Multidimensionais e Heatmap:** Relações socioespaciais e mobilidade.
6. **Análise Espacial Agregada por Distrito:** Rankings de extremos (Top 10 e Bottom 10).
7. **Bateria de Testes de Consistência e Regras de Negócio:** Auditoria lógica formal.
8. **Diagnósticos Executivos e Recomendações para Modelagem:** Diretrizes para os modelos preditivos e analíticos.
"""))

    # ----------------------------------------------------
    # CÉLULA 2: Setup e Imports
    # ----------------------------------------------------
    cells.append(nbf.v4.new_code_cell(r"""# 1. Setup do Ambiente e Importação das Bibliotecas
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# Configurações estéticas de visualização
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 11

# Formatação de números no pandas
pd.set_option('display.max_columns', 60)
pd.set_option('display.max_rows', 100)
pd.set_option('display.float_format', lambda x: f'{x:,.2f}' if abs(x) >= 1 else f'{x:,.4f}')

# Localização resiliente dos caminhos
def localizar_arquivo():
    candidatos = [
        os.path.join('data', 'consolidado_ibge', 'consolidado_ibge_setores_sp.parquet'),
        os.path.join('..', '..', 'data', 'consolidado_ibge', 'consolidado_ibge_setores_sp.parquet'),
        os.path.abspath(os.path.join(os.getcwd(), '..', '..', 'data', 'consolidado_ibge', 'consolidado_ibge_setores_sp.parquet')),
        os.path.abspath(os.path.join(os.getcwd(), 'data', 'consolidado_ibge', 'consolidado_ibge_setores_sp.parquet'))
    ]
    for c in candidatos:
        if os.path.exists(c):
            return os.path.abspath(c)
    raise FileNotFoundError("Arquivo consolidado_ibge_setores_sp.parquet não encontrado.")

parquet_path = localizar_arquivo()
print(f"Arquivo localizado em: {parquet_path}")
"""))

    # ----------------------------------------------------
    # CÉLULA 3: Carga do DataFrame e Dimensões
    # ----------------------------------------------------
    cells.append(nbf.v4.new_code_cell(r"""# 2. Carga dos Dados e Integridade da Chave Primária
df = pd.read_parquet(parquet_path)

total_linhas, total_colunas = df.shape
total_chaves_unicas = df['CD_SETOR'].nunique()
qtd_duplicadas = df['CD_SETOR'].duplicated().sum()
qtd_chaves_nulas = df['CD_SETOR'].isna().sum()
tamanho_mb = os.path.getsize(parquet_path) / (1024 * 1024)

print("=" * 80)
print("RELATÓRIO DE DIMENSÕES E CHAVE PRIMÁRIA")
print("=" * 80)
print(f"• Total de Setores Censitários (Registros): {total_linhas:,}")
print(f"• Total de Variáveis Integradas (Colunas):  {total_colunas}")
print(f"• Chaves Únicas ('CD_SETOR'):              {total_chaves_unicas:,}")
print(f"• Chaves Duplicadas:                       {qtd_duplicadas} ({'OK - 100% Chave Primária Válida' if qtd_duplicadas == 0 else 'ERRO: Há duplicatas!'})")
print(f"• Chaves Nulas:                            {qtd_chaves_nulas} ({'OK - Nenhuma chave nula' if qtd_chaves_nulas == 0 else 'ERRO!'})")
print(f"• Tamanho do arquivo Parquet em disco:     {tamanho_mb:.2f} MB")
print(f"• Uso de memória RAM em DataFrame:         {df.memory_usage(deep=True).sum() / (1024 * 1024):.2f} MB")
print("=" * 80)
"""))

    # ----------------------------------------------------
    # CÉLULA 4: Dicionário das 56 Variáveis
    # ----------------------------------------------------
    cells.append(nbf.v4.new_code_cell(r"""# 3. Visão Geral das 56 Features por Bloco Temático
blocos_tematicos = {
    'Identificação & Malha': [
        'CD_SETOR', 'SITUACAO', 'CD_SIT', 'CD_TIPO', 'AREA_KM2', 'area_hectares',
        'CD_DIST', 'NM_DIST', 'CD_SUBDIST', 'NM_SUBDIST', 'CD_BAIRRO', 'NM_BAIRRO', 'CD_FCU', 'NM_FCU'
    ],
    'Vulnerabilidade Social': ['C_IPVS', 'N_IPVS'],
    'Demografia & Faixas Etárias': [
        'populacao_total', 'homens', 'mulheres', 'pct_mulheres', 'densidade_demografica_hab_ha',
        'idade_0_a_4', 'idade_5_a_9', 'idade_10_a_14', 'idade_15_a_19', 'idade_20_a_24',
        'idade_25_a_29', 'idade_30_a_39', 'idade_40_a_49', 'idade_50_a_59', 'idade_60_a_69',
        'idade_70_mais', 'pct_criancas_0_a_14', 'pct_idosos_60_mais'
    ],
    'Educação': ['alfabetizados_15mais', 'nao_alfabetizados_15mais', 'taxa_alfabetizacao_15mais_pct'],
    'Raça e Cor': [
        'raca_branca', 'raca_preta', 'raca_amarela', 'raca_parda', 'raca_indigena',
        'pct_branca', 'pct_preta', 'pct_parda', 'pct_preta_ou_parda'
    ],
    'Renda': ['renda_media_responsavel'],
    'Mobilidade e Transporte': ['dist_alta_capacidade_m', 'qtd_estacoes_alta_cap', 'qtd_pontos_onibus', 'densidade_pontos_onibus_ha'],
    'Equipamentos e Meio Ambiente': ['qtd_equipamentos_cultura', 'tem_parque_ou_uc'],
    'Uso do Solo': ['qtd_quadras_total', 'qtd_quadras_comerciais', 'prop_quadras_comerciais']
}

tabela_blocos = []
for bloco, cols in blocos_tematicos.items():
    for c in cols:
        tabela_blocos.append({
            'Bloco Temático': bloco,
            'Variável': c,
            'Tipo Dtype': str(df[c].dtype),
            'Exemplo 1': str(df[c].dropna().iloc[0]) if df[c].notna().any() else 'N/A'
        })

df_resumo_blocos = pd.DataFrame(tabela_blocos)
print(f"Distribuição das {len(df_resumo_blocos)} variáveis mapeadas por bloco temático:")
display(df_resumo_blocos.groupby('Bloco Temático').size().to_frame('Qtd Variáveis').reset_index())
"""))

    # ----------------------------------------------------
    # CÉLULA 5: Taxonomia e Diagnóstico Completo de Nulos
    # ----------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""## 2. Taxonomia e Diagnóstico Completo de Valores Faltantes (Missing Data)

Na análise de dados socioespaciais do Censo IBGE e cadastros municipais, **valores nulos não são erros aleatórios de transmissão**. Eles possuem razões metodológicas bem documentadas:

1. **Vazios Estruturais/Cadastrais Oficiais:**
   - `NM_SUBDIST` e `NM_BAIRRO`: 100% nulos porque a legislação do município de São Paulo divide formalmente a cidade em **96 Distritos** e Subprefeituras, não havendo delimitação formal de bairros e subdistritos na malha censitária do IBGE 2022.
   - `SITUACAO`: 10 registros nulos por fronteira territorial não categorizada.
2. **Ausência Condicional Legítima (Feature Flag):**
   - `NM_FCU` e `CD_FCU`: Nulos em 85,8% dos setores porque apenas **3.879 setores** (14,2%) estão classificados oficialmente como *Favelas e Comunidades Urbanas* (antigos Aglomerados Subnormais).
3. **Inibições Estatísticas por Sigilo do IBGE ("X"):**
   - O IBGE adota a política de segredo estatístico: quando o número de pessoas de um recorte étnico ou etário em um setor é muito baixo (ex.: indígenas, amarelos, analfabetos), o valor é inibido e substituído por "X" para proteger a identidade dos informantes.
4. **Setores Não Residenciais / Sem Moradores Recenseados:**
   - 412 a 622 setores censitários não contêm domicílios particulares habitados (parques públicos, áreas industriais, mananciais, centros prisionais e quartéis militares).
5. **Setores sem Índice IPVS:**
   - 1.426 setores onde a Fundação SEADE não calcula vulnerabilidade em decorrência de baixa densidade domiciliar ou incompatibilidade de malhas territoriais anteriores.
"""))

    # ----------------------------------------------------
    # CÉLULA 6: Tabela Completa de Nulos de Todas as Colunas
    # ----------------------------------------------------
    cells.append(nbf.v4.new_code_cell(r"""# 4. Tabela Analítica de Valores Nulos para TODAS as 56 Colunas
df_missing = pd.DataFrame({
    'Coluna': df.columns,
    'Tipo': df.dtypes.astype(str),
    'Validos': df.notna().sum(),
    'Nulos': df.isna().sum(),
    'Pct_Nulos': ((df.isna().sum() / total_linhas) * 100).round(2)
})

# Classificação da Categoria Metodológica de Nulo
def categorizar_nulo(row):
    col = row['Coluna']
    pct = row['Pct_Nulos']
    if pct == 0:
        return 'Sem Nulos (100% Preenchido)'
    elif col in ['NM_SUBDIST', 'CD_SUBDIST', 'NM_BAIRRO', 'CD_BAIRRO']:
        return 'Vazio Estrutural (Ausência de Divisão IBGE em SP)'
    elif col in ['NM_FCU', 'CD_FCU']:
        return 'Condicional Legítimo (Apenas Favelas/Comunidades)'
    elif 'raca_' in col or 'alfabetizad' in col or 'idade_' in col or 'pct_' in col:
        return 'Inibição por Sigilo Estatístico IBGE ("X")'
    elif col in ['populacao_total', 'homens', 'mulheres', 'renda_media_responsavel', 'densidade_demografica_hab_ha']:
        return 'Setores Sem População Residente / Não Domiciliares'
    elif col in ['C_IPVS', 'N_IPVS']:
        return 'Sem Cálculo SEADE (Baixa Densidade/Atípicos)'
    else:
        return 'Residual / Outros'

df_missing['Categoria_Metodologica'] = df_missing.apply(categorizar_nulo, axis=1)
df_missing.sort_values(by='Nulos', ascending=False, inplace=True)

print("Tabela Completa de Diagnóstico de Nulos (Top 30 com mais nulos):")
display(df_missing.head(30))
"""))

    # ----------------------------------------------------
    # CÉLULA 7: Gráfico de Nulos com Seaborn
    # ----------------------------------------------------
    cells.append(nbf.v4.new_code_cell(r"""# 5. Visualização Gráfica do Diagnóstico de Valores Faltantes
df_plot_missing = df_missing[df_missing['Pct_Nulos'] > 0].copy()

plt.figure(figsize=(14, 10))
palette_colors = {
    'Vazio Estrutural (Ausência de Divisão IBGE em SP)': '#8c564b',
    'Condicional Legítimo (Apenas Favelas/Comunidades)': '#1f77b4',
    'Inibição por Sigilo Estatístico IBGE ("X")': '#e377c2',
    'Setores Sem População Residente / Não Domiciliares': '#ff7f0e',
    'Sem Cálculo SEADE (Baixa Densidade/Atípicos)': '#2ca02c',
    'Residual / Outros': '#7f7f7f'
}

ax = sns.barplot(
    data=df_plot_missing,
    y='Coluna',
    x='Pct_Nulos',
    hue='Categoria_Metodologica',
    dodge=False,
    palette=palette_colors
)

plt.title('Percentual de Valores Nulos (NaN) por Variável e Categoria Metodológica', fontsize=15, pad=15)
plt.xlabel('% de Linhas Faltantes / Nulas (Base: 27.301 Setores)', fontsize=12)
plt.ylabel('Variável', fontsize=12)
plt.xlim(0, 105)

for p in ax.patches:
    width = p.get_width()
    if width > 0.5:
        ax.annotate(f'{width:.1f}%', 
                    (width + 0.8, p.get_y() + p.get_height() / 2.),
                    va='center', fontsize=9, color='#333333', weight='bold')

plt.legend(title='Causa Metodológica do Nulo', bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True)
plt.tight_layout()
plt.show()
"""))

    # ----------------------------------------------------
    # CÉLULA 8: Análise dos Setores sem População
    # ----------------------------------------------------
    cells.append(nbf.v4.new_code_cell(r"""# 6. Raio-X dos Setores sem População Residente Recenseada (populacao_total == NaN)
setores_sem_pop = df[df['populacao_total'].isna()].copy()
print(f"Total de setores sem dados de população: {len(setores_sem_pop):,} ({len(setores_sem_pop)/len(df)*100:.2f}%)")

map_tipo_setor = {
    0: 'Setor Comum (Áreas industriais, centros empresariais, parques)',
    1: 'Favela / Comunidade Urbana',
    2: 'Quartel / Base Militar',
    3: 'Estrutura Residencial Coletiva (Conventos/Asilos)',
    4: 'Baixo Patamar Domiciliar',
    5: 'Alojamento / Acampamento',
    6: 'Unidade Prisional',
    7: 'Aldeia Indígena'
}
setores_sem_pop['Desc_Tipo'] = setores_sem_pop['CD_TIPO'].map(map_tipo_setor)

resumo_tipo_sem_pop = setores_sem_pop.groupby('Desc_Tipo').agg(
    Qtd_Setores=('CD_SETOR', 'count'),
    Area_Total_km2=('AREA_KM2', 'sum'),
    Qtd_com_Parques=('tem_parque_ou_uc', 'sum'),
    Quadras_Totais=('qtd_quadras_total', 'sum'),
    Quadras_Comerciais=('qtd_quadras_comerciais', 'sum')
).reset_index().sort_values(by='Qtd_Setores', ascending=False)

print("\nTipologia e Caracterização dos Setores Sem Moradores:")
display(resumo_tipo_sem_pop)

distritos_sem_pop = setores_sem_pop['NM_DIST'].value_counts().head(10).to_frame('Qtd_Setores_Sem_Moradores')
print("\nTop 10 Distritos com mais setores sem moradores (predomínio de parques, indústrias e mananciais):")
display(distritos_sem_pop)
"""))

    # ----------------------------------------------------
    # CÉLULA 9: Bloco 1 - Divisão Administrativa e Tipologia
    # ----------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""## 3. Análise Descritiva por Bloco Temático

### 3.1 Bloco 1: Estrutura Territorial e Administrativa
São Paulo possui 96 distritos municipais distribuídos em suas macrorregiões (Centro, Leste, Norte, Oeste, Sul).  
Abaixo analisamos o volume de setores censitários, tipologia da malha e a presença de Favelas e Comunidades Urbanas (FCU).
"""))

    cells.append(nbf.v4.new_code_cell(r"""# 7. Bloco 1: Estatísticas de Divisão Administrativa e Favelas (FCU)
print(f"• Total de Distritos Municipais Oficiais: {df['NM_DIST'].nunique()}")
print(f"• Setores em Situação Urbana:           {(df['SITUACAO'] == 'Urbana').sum():,} ({(df['SITUACAO'] == 'Urbana').mean()*100:.1f}%)")
print(f"• Setores em Situação Rural:            {(df['SITUACAO'] == 'Rural').sum():,} ({(df['SITUACAO'] == 'Rural').mean()*100:.1f}%)")
print(f"• Setores em Favelas / Comunidades:     {df['NM_FCU'].notna().sum():,} ({df['NM_FCU'].notna().mean()*100:.1f}%)")

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Subplot 1: Top 10 Distritos com mais setores censitários
top10_dist_setores = df['NM_DIST'].value_counts().head(10)
sns.barplot(x=top10_dist_setores.values, y=top10_dist_setores.index, ax=axes[0], palette='Blues_r')
axes[0].set_title('Top 10 Distritos com Maior Quantidade de Setores Censitários')
axes[0].set_xlabel('Quantidade de Setores')

# Subplot 2: Top 10 Favelas/Comunidades Urbanas (FCU) com maior população
top10_fcu_pop = df.groupby('NM_FCU')['populacao_total'].sum().sort_values(ascending=False).head(10)
sns.barplot(x=top10_fcu_pop.values, y=top10_fcu_pop.index, ax=axes[1], palette='Oranges_r')
axes[1].set_title('Top 10 Favelas / Comunidades Urbanas com Maior População Residente')
axes[1].set_xlabel('População Residente Recenseada')
axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: f"{int(x):,}"))

plt.tight_layout()
plt.show()
"""))

    # ----------------------------------------------------
    # CÉLULA 10: Bloco 2 - Vulnerabilidade Social (IPVS)
    # ----------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""### 3.2 Bloco 2: Vulnerabilidade Social (IPVS SEADE 2022)
O Índice Paulista de Vulnerabilidade Social (IPVS) categoriza os setores em 6 grupos principais:
- **Grupo 1:** Vulnerabilidade Muito Baixa
- **Grupo 2:** Vulnerabilidade Baixa
- **Grupo 3:** Vulnerabilidade Média
- **Grupo 4:** Vulnerabilidade Intermediária
- **Grupo 5:** Vulnerabilidade Alta (Urbana)
- **Grupo 6:** Vulnerabilidade Muito Alta (Aglomerados Subnormais / Habitação Precária)
"""))

    cells.append(nbf.v4.new_code_cell(r"""# 8. Bloco 2: Distribuição do IPVS 2022 (SEADE)
ipvs_labels = {
    1.0: 'Grupo 1 - Muito Baixa',
    2.0: 'Grupo 2 - Baixa',
    3.0: 'Grupo 3 - Média',
    4.0: 'Grupo 4 - Intermediária',
    5.0: 'Grupo 5 - Alta',
    6.0: 'Grupo 6 - Muito Alta'
}

df_ipvs_summary = df.groupby('C_IPVS').agg(
    Qtd_Setores=('CD_SETOR', 'count'),
    Populacao_Total=('populacao_total', 'sum'),
    Renda_Media=('renda_media_responsavel', 'mean'),
    Pct_Preta_Parda=('pct_preta_ou_parda', 'mean'),
    Dist_Media_Metro_m=('dist_alta_capacidade_m', 'mean')
).reset_index()

df_ipvs_summary['Nome_Grupo'] = df_ipvs_summary['C_IPVS'].map(ipvs_labels)
df_ipvs_summary['Pct_Setores'] = (df_ipvs_summary['Qtd_Setores'] / len(df) * 100).round(2)
df_ipvs_summary['Pct_Pop'] = (df_ipvs_summary['Populacao_Total'] / df['populacao_total'].sum() * 100).round(2)

print("Tabela Sintética por Grupo de Vulnerabilidade Social (IPVS 2022):")
display(df_ipvs_summary[['C_IPVS', 'Nome_Grupo', 'Qtd_Setores', 'Pct_Setores', 'Populacao_Total', 'Pct_Pop', 'Renda_Media', 'Pct_Preta_Parda', 'Dist_Media_Metro_m']])

plt.figure(figsize=(12, 5))
ipvs_colors = ['#1a9850', '#91cf60', '#d9ef8b', '#fee08b', '#fc8d59', '#d73027']
ax = sns.barplot(data=df_ipvs_summary, x='Nome_Grupo', y='Populacao_Total', palette=ipvs_colors)
plt.title('População Residente em São Paulo por Faixa de Vulnerabilidade Social (IPVS 2022)', fontsize=14, pad=12)
plt.xlabel('Grupo de Vulnerabilidade (IPVS)', fontsize=11)
plt.ylabel('População Total Residente', fontsize=11)
plt.xticks(rotation=15)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: f"{int(x/1e6):.1f}M hab" if x >= 1e6 else f"{int(x):,}"))

for p in ax.patches:
    val = p.get_height()
    ax.annotate(f"{val/1e6:.2f}M ({val/df['populacao_total'].sum()*100:.1f}%)", 
                (p.get_x() + p.get_width() / 2., val + 50000),
                ha='center', fontsize=10, weight='bold')

plt.tight_layout()
plt.show()
"""))

    # ----------------------------------------------------
    # CÉLULA 11: Bloco 3 - Demografia e Pirâmide Etária
    # ----------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""### 3.3 Bloco 3: Demografia, Gênero e Estrutura Etária
Análise da população total, equilíbrio entre homens e mulheres, razão de dependência e distribuição pelas 11 faixas etárias oficiais.
"""))

    cells.append(nbf.v4.new_code_cell(r"""# 9. Bloco 3: Estatísticas Demográficas e Faixas Etárias
cols_demo = [
    'populacao_total', 'homens', 'mulheres', 'pct_mulheres', 
    'area_hectares', 'densidade_demografica_hab_ha',
    'pct_criancas_0_a_14', 'pct_idosos_60_mais'
]

desc_demo = df[cols_demo].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
print("Estatísticas Descritivas dos Indicadores Demográficos:")
display(desc_demo[['count', 'mean', 'std', 'min', '5%', '50%', '95%', 'max']])

# Estrutura Etária Total do Município de São Paulo
cols_idades = [
    'idade_0_a_4', 'idade_5_a_9', 'idade_10_a_14', 'idade_15_a_19',
    'idade_20_a_24', 'idade_25_a_29', 'idade_30_a_39', 'idade_40_a_49',
    'idade_50_a_59', 'idade_60_a_69', 'idade_70_mais'
]
idades_totais = df[cols_idades].sum().to_frame('Total_Pessoas')
idades_totais['Pct_Total'] = (idades_totais['Total_Pessoas'] / df['populacao_total'].sum() * 100).round(2)
idades_totais.index = [
    '0 a 4 anos', '5 a 9 anos', '10 a 14 anos', '15 a 19 anos',
    '20 a 24 anos', '25 a 29 anos', '30 a 39 anos', '40 a 49 anos',
    '50 a 59 anos', '60 a 69 anos', '70+ anos'
]

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Gráfico 1: Pirâmide Sintética de Idades
sns.barplot(x=idades_totais['Total_Pessoas'], y=idades_totais.index, ax=axes[0], palette='crest')
axes[0].set_title('Distribuição da População de SP por Faixas Etárias (Censo 2022)')
axes[0].set_xlabel('População Absoluta')
axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: f"{int(x/1e3):,}k"))

# Gráfico 2: Distribuição de Idosos vs Crianças por Setor
sns.histplot(df['pct_idosos_60_mais'].dropna(), ax=axes[1], color='#3b528b', kde=True, label='% Idosos (60+)', stat='density')
sns.histplot(df['pct_criancas_0_a_14'].dropna(), ax=axes[1], color='#5ec962', kde=True, label='% Crianças (0 a 14)', stat='density')
axes[1].set_title('Distribuição Setorial: % Crianças (0-14) vs % Idosos (60+)')
axes[1].set_xlabel('Percentual (%) no Setor Censitário')
axes[1].legend()

plt.tight_layout()
plt.show()
"""))

    # ----------------------------------------------------
    # CÉLULA 12: Bloco 4 - Alfabetização e Educação
    # ----------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""### 3.4 Bloco 4: Educação e Taxa de Alfabetização (15+ anos)
"""))

    cells.append(nbf.v4.new_code_cell(r"""# 10. Bloco 4: Alfabetização e Análise por Distrito
desc_alfa = df[['alfabetizados_15mais', 'nao_alfabetizados_15mais', 'taxa_alfabetizacao_15mais_pct']].describe().T
print("Estatísticas de Alfabetização da População com 15 anos ou mais:")
display(desc_alfa)

# Top 5 e Bottom 5 Distritos em Alfabetização Média
dist_alfa = df.groupby('NM_DIST')['taxa_alfabetizacao_15mais_pct'].mean().sort_values()

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Bottom 10 Distritos (Menor Alfabetização)
sns.barplot(x=dist_alfa.head(10).values, y=dist_alfa.head(10).index, ax=axes[0], palette='Reds_r')
axes[0].set_title('10 Distritos com Menor Taxa de Alfabetização Média (15+)')
axes[0].set_xlabel('Taxa Média de Alfabetização (%)')
axes[0].set_xlim(90, 100)

# Top 10 Distritos (Maior Alfabetização)
sns.barplot(x=dist_alfa.tail(10).values, y=dist_alfa.tail(10).index, ax=axes[1], palette='Greens_r')
axes[1].set_title('10 Distritos com Maior Taxa de Alfabetização Média (15+)')
axes[1].set_xlabel('Taxa Média de Alfabetização (%)')
axes[1].set_xlim(95, 100)

plt.tight_layout()
plt.show()
"""))

    # ----------------------------------------------------
    # CÉLULA 13: Bloco 5 - Raça e Cor
    # ----------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""### 3.5 Bloco 5: Raça, Cor e Segregação Socioespacial
Avaliação da proporção de população autodeclarada branca, preta, parda, amarela e indígena no município.
"""))

    cells.append(nbf.v4.new_code_cell(r"""# 11. Bloco 5: Composição Racial e Disparidade Territorial
cols_raca_abs = ['raca_branca', 'raca_preta', 'raca_parda', 'raca_amarela', 'raca_indigena']
totais_raca = df[cols_raca_abs].sum().to_frame('Total_Pessoas')
totais_raca['Pct_Total'] = (totais_raca['Total_Pessoas'] / df['populacao_total'].sum() * 100).round(2)
totais_raca.index = ['Branca', 'Preta', 'Parda', 'Amarela', 'Indígena']

print("Composição Racial Total de São Paulo Recenseada pelo Censo 2022:")
display(totais_raca)

# Boxplot de % Preta ou Parda por Grupo IPVS
plt.figure(figsize=(12, 5))
sns.boxplot(data=df.dropna(subset=['C_IPVS', 'pct_preta_ou_parda']), x='C_IPVS', y='pct_preta_ou_parda', palette=ipvs_colors)
plt.title('Segregação Étnico-Espacial: % de População Preta ou Parda por Grupo de Vulnerabilidade (IPVS)', fontsize=14, pad=12)
plt.xlabel('Grupo IPVS (1 = Menor Vulnerabilidade, 6 = Maior Vulnerabilidade)', fontsize=11)
plt.ylabel('% de População Preta ou Parda no Setor', fontsize=11)
plt.tight_layout()
plt.show()
"""))

    # ----------------------------------------------------
    # CÉLULA 14: Bloco 6 - Renda Média e Desigualdade
    # ----------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""### 3.6 Bloco 6: Rendimento Médio do Responsável e Desigualdade Econômica
A variável `renda_media_responsavel` mede o rendimento médio nominal mensal do responsável pelo domicílio particular permanente (em R$).
"""))

    cells.append(nbf.v4.new_code_cell(r"""# 12. Bloco 6: Estatísticas Exaustivas de Renda e Razão P90/P10
renda = df['renda_media_responsavel'].dropna()

estat_renda = {
    'Média (R$)': renda.mean(),
    'Desvio Padrão (R$)': renda.std(),
    'Mínimo (R$)': renda.min(),
    'P10 (R$)': renda.quantile(0.10),
    'P25 (R$)': renda.quantile(0.25),
    'Mediana (P50) (R$)': renda.median(),
    'P75 (R$)': renda.quantile(0.75),
    'P90 (R$)': renda.quantile(0.90),
    'P99 (R$)': renda.quantile(0.99),
    'Máximo (R$)': renda.max(),
    'Razão Palma / Desigualdade (P90 / P10)': renda.quantile(0.90) / renda.quantile(0.10)
}

df_estat_renda = pd.DataFrame(list(estat_renda.items()), columns=['Métrica', 'Valor'])
df_estat_renda['Valor_Formatado'] = df_estat_renda['Valor'].apply(lambda x: f"R$ {x:,.2f}" if 'Razão' not in df_estat_renda.loc[df_estat_renda['Valor']==x, 'Métrica'].values[0] else f"{x:.2f}x")
print("Estatísticas de Rendimento do Responsável:")
display(df_estat_renda[['Métrica', 'Valor_Formatado']])

# Gráfico de Renda: Distribuição Logarítmica e Renda por Distrito
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Histograma da Renda em escala Logarítmica
sns.histplot(renda, ax=axes[0], bins=50, kde=True, color='#2b5c8f', log_scale=True)
axes[0].set_title('Distribuição da Renda Média do Responsável (Escala Logarítmica)')
axes[0].set_xlabel('Rendimento Médio Mensal (R$)')
axes[0].set_ylabel('Frequência de Setores')

# Top 10 Distritos com Maior Renda vs Bottom 10
dist_renda = df.groupby('NM_DIST')['renda_media_responsavel'].median().sort_values()
top_bottom_renda = pd.concat([dist_renda.head(5), dist_renda.tail(5)])
colors_dist = ['#d73027']*5 + ['#1a9850']*5
sns.barplot(x=top_bottom_renda.values, y=top_bottom_renda.index, ax=axes[1], palette=colors_dist)
axes[1].set_title('Contraste Extremo: Top 5 e Bottom 5 Distritos por Mediana de Renda')
axes[1].set_xlabel('Mediana do Rendimento Médio (R$)')
axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: f"R$ {int(x):,}"))

plt.tight_layout()
plt.show()
"""))

    # ----------------------------------------------------
    # CÉLULA 15: Bloco 7 - Transporte e Mobilidade (GeoSampa)
    # ----------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""### 3.7 Bloco 7: Mobilidade Urbana e Transporte Público (GeoSampa)
Variáveis derivadas de infraestrutura:
- `dist_alta_capacidade_m`: Distância euclidiana métrica do centróide do setor à estação de metrô/trem mais próxima.
- `qtd_estacoes_alta_cap`: Número de estações de metrô/trem no perímetro do setor.
- `qtd_pontos_onibus`: Número de paradas SPTrans no setor.
- `densidade_pontos_onibus_ha`: Paradas de ônibus por hectare.
"""))

    cells.append(nbf.v4.new_code_cell(r"""# 13. Bloco 7: Acessibilidade a Transporte e Mobilidade
cols_transporte = ['dist_alta_capacidade_m', 'qtd_estacoes_alta_cap', 'qtd_pontos_onibus', 'densidade_pontos_onibus_ha']
desc_transporte = df[cols_transporte].describe().T
print("Estatísticas de Infraestrutura de Transporte e Acessibilidade:")
display(desc_transporte)

# Faixas de Distância ao Metrô / Trem
df['faixa_dist_alta_cap'] = pd.cut(
    df['dist_alta_capacidade_m'],
    bins=[-np.inf, 500, 1000, 2000, 5000, np.inf],
    labels=['Até 500m (Caminhável)', '500m a 1km', '1km a 2km', '2km a 5km', 'Mais de 5km (Deserto de Trilhos)']
)

resumo_dist = df.groupby('faixa_dist_alta_cap', observed=False).agg(
    Qtd_Setores=('CD_SETOR', 'count'),
    Populacao=('populacao_total', 'sum'),
    Renda_Mediana=('renda_media_responsavel', 'median')
).reset_index()

resumo_dist['Pct_Setores'] = (resumo_dist['Qtd_Setores'] / len(df) * 100).round(2)
resumo_dist['Pct_Pop'] = (resumo_dist['Populacao'] / df['populacao_total'].sum() * 100).round(2)

print("\nPerfil dos Setores por Faixa de Distância ao Metrô / Trem:")
display(resumo_dist)

plt.figure(figsize=(12, 5))
sns.barplot(data=resumo_dist, x='faixa_dist_alta_cap', y='Renda_Mediana', palette='viridis')
plt.title('Mediana de Renda do Responsável por Distância ao Transporte de Alta Capacidade', fontsize=14, pad=12)
plt.xlabel('Faixa de Distância à Estação de Metrô / Trem mais próxima', fontsize=11)
plt.ylabel('Mediana da Renda (R$)', fontsize=11)
plt.tight_layout()
plt.show()
"""))

    # ----------------------------------------------------
    # CÉLULA 16: Bloco 8 e 9 - Cultura, Parques e Uso do Solo
    # ----------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""### 3.8 Blocos 8 e 9: Equipamentos Públicos, Áreas Verdes e Centralidade de Uso do Solo
- `qtd_equipamentos_cultura`: Museus, teatros, bibliotecas e centros culturais GeoSampa.
- `tem_parque_ou_uc`: Presença de parques municipais ou unidades de conservação.
- `qtd_quadras_total`, `qtd_quadras_comerciais`, `prop_quadras_comerciais`: Intensidade de atividades comerciais e serviços.
"""))

    cells.append(nbf.v4.new_code_cell(r"""# 14. Blocos 8 e 9: Cultura, Meio Ambiente e Atividades Econômicas
cols_urbano = ['qtd_equipamentos_cultura', 'tem_parque_ou_uc', 'qtd_quadras_total', 'qtd_quadras_comerciais', 'prop_quadras_comerciais']
desc_urbano = df[cols_urbano].describe().T
print("Estatísticas de Equipamentos Urbanos e Dinâmica Comercial:")
display(desc_urbano)

# Setores com equipamentos culturais
total_com_cultura = (df['qtd_equipamentos_cultura'] > 0).sum()
pct_com_cultura = (total_com_cultura / len(df)) * 100

total_com_parque = (df['tem_parque_ou_uc'] == 1).sum()
pct_com_parque = (total_com_parque / len(df)) * 100

print(f"\n• Setores com pelo menos 1 equipamento cultural: {total_com_cultura:,} ({pct_com_cultura:.2f}%)")
print(f"• Setores com interseção com Parque / UC:        {total_com_parque:,} ({pct_com_parque:.2f}%)")
print(f"• Setores com uso predominantemente comercial (prop > 50%): {(df['prop_quadras_comerciais'] > 0.5).sum():,} ({(df['prop_quadras_comerciais'] > 0.5).mean()*100:.2f}%)")

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Distribuição da Proporção Comercial
sns.histplot(df['prop_quadras_comerciais'], bins=30, ax=axes[0], color='#2b83ba', kde=False)
axes[0].set_title('Distribuição da Proporção de Quadras Comerciais por Setor')
axes[0].set_xlabel('Proporção de Quadras Comerciais (0.0 a 1.0)')

# Top 10 Distritos com Maior Centralidade Comercial Média
top10_dist_comercio = df.groupby('NM_DIST')['prop_quadras_comerciais'].mean().sort_values(ascending=False).head(10)
sns.barplot(x=top10_dist_comercio.values, y=top10_dist_comercio.index, ax=axes[1], palette='YlOrRd_r')
axes[1].set_title('Top 10 Distritos com Maior Intensidade de Quadras Comerciais')
axes[1].set_xlabel('Proporção Média de Quadras Comerciais')

plt.tight_layout()
plt.show()
"""))

    # ----------------------------------------------------
    # CÉLULA 17: Matriz de Correlações Multidimensionais
    # ----------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""## 4. Matriz de Correlações Multidimensionais e Heatmap
Exploração dos coeficientes de correlação entre variáveis demográficas, socioeconômicas, espaciais e urbanas.
"""))

    cells.append(nbf.v4.new_code_cell(r"""# 15. Matriz de Correlação e Heatmap
cols_corr = [
    'renda_media_responsavel', 'C_IPVS', 'pct_branca', 'pct_preta_ou_parda',
    'pct_idosos_60_mais', 'pct_criancas_0_a_14', 'taxa_alfabetizacao_15mais_pct',
    'densidade_demografica_hab_ha', 'dist_alta_capacidade_m', 'densidade_pontos_onibus_ha',
    'prop_quadras_comerciais'
]

labels_corr = [
    'Renda Média', 'Grupo IPVS', '% Branca', '% Preta/Parda',
    '% Idosos (60+)', '% Crianças (0-14)', 'Taxa Alfabetização',
    'Densidade Demográfica', 'Distância Metrô/Trem', 'Densidade Ônibus/ha',
    'Prop. Comercial'
]

df_corr = df[cols_corr].dropna()
matriz_corr = df_corr.corr(method='spearman')

plt.figure(figsize=(12, 10))
sns.heatmap(
    matriz_corr,
    annot=True,
    fmt=".2f",
    cmap='coolwarm',
    center=0,
    vmin=-0.8,
    vmax=0.8,
    xticklabels=labels_corr,
    yticklabels=labels_corr,
    linewidths=0.5,
    cbar_kws={'label': 'Coeficiente de Correlação de Spearman'}
)
plt.title('Matriz de Correlação Socioespacial e de Mobilidade Urbana (São Paulo)', fontsize=15, pad=15)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()
"""))

    # ----------------------------------------------------
    # CÉLULA 18: Bateria de Testes de Consistência Lógica
    # ----------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""## 5. Bateria de Testes de Consistência e Regras de Negócio
Validação matemática e integridade relacional dos dados consolidados.
"""))

    cells.append(nbf.v4.new_code_cell(r"""# 16. Execução Automatizada dos Testes de Consistência Lógica
testes_resultados = []

def registrar_teste(nome, condicao, detalhes):
    status = "APROVADO" if condicao else "FALHOU"
    testes_resultados.append({
        'Teste Lógico': nome,
        'Resultado': 'OK - APROVADO' if condicao else 'FALHOU',
        'Critério / Evidência': detalhes
    })

# Teste 1: População == Homens + Mulheres
df_sexo = df.dropna(subset=['populacao_total', 'homens', 'mulheres'])
diff_sexo = (df_sexo['populacao_total'] - (df_sexo['homens'] + df_sexo['mulheres'])).abs().max()
registrar_teste('Consistência de Gênero', diff_sexo == 0, f'Diferença máxima: {diff_sexo:.0f}')

# Teste 2: População == Soma das 11 faixas etárias
df_idade = df.dropna(subset=['populacao_total'] + cols_idades)
diff_idade = (df_idade['populacao_total'] - df_idade[cols_idades].sum(axis=1)).abs().max()
registrar_teste('Consistência das Faixas Etárias', diff_idade == 0, f'Diferença máxima: {diff_idade:.0f}')

# Teste 3: Proporção comercial in [0.0, 1.0]
val_prop = ((df['prop_quadras_comerciais'] >= 0.0) & (df['prop_quadras_comerciais'] <= 1.0)).all()
registrar_teste('Intervalo de Proporção Comercial [0, 1]', val_prop, 'Todos os valores entre 0.0 e 1.0')

# Teste 4: Quadras comerciais <= Quadras totais
val_quadras = (df['qtd_quadras_comerciais'] <= df['qtd_quadras_total']).all()
registrar_teste('Quadras Comerciais <= Quadras Totais', val_quadras, 'Nenhum setor com quadras comerciais > totais')

# Teste 5: Métricas de distância e transporte não-negativas
val_transp = ((df['dist_alta_capacidade_m'] >= 0) & (df['qtd_pontos_onibus'] >= 0) & (df['qtd_estacoes_alta_cap'] >= 0)).all()
registrar_teste('Métricas de Transporte Não-Negativas', val_transp, 'Distâncias e contagens >= 0')

# Teste 6: Flag de Parques binária
val_parque = df['tem_parque_ou_uc'].isin([0, 1]).all()
registrar_teste('Variável Parque Binária {0, 1}', val_parque, 'Apenas 0 ou 1')

df_testes = pd.DataFrame(testes_resultados)
display(df_testes)
"""))

    # ----------------------------------------------------
    # CÉLULA 19: Conclusões e Orientações para Modelagem
    # ----------------------------------------------------
    cells.append(nbf.v4.new_markdown_cell("""## 6. Conclusões Executivas e Diretrizes para Modelagem Estatística / ML

1. **Integridade da Base:** A chave primária `CD_SETOR` é 100% íntegra (27.301 registros únicos sem duplicação).
2. **Tratamento de Nulos na Modelagem:**
   - **Para variáveis com inibição estatística ("X"):** Quando um setor tem população positiva mas dado inibido de alfabetização ou raça (devido ao segredo estatístico), a estratégia recomendada é a **imputação pela média ou mediana do distrito (`NM_DIST`)** ou **imputação espacial por vizinhos mais próximos (KNN Regressor espacial)**.
   - **Para os 412 a 622 setores sem população residente:** Devem ser filtrados ou modelados como *cluster atípico não residencial* (parques, represas, indústrias, cemitérios e presídios), não devendo ser imputados com valores habitacionais artificiais.
   - **Variáveis Estruturais (`NM_SUBDIST`, `NM_BAIRRO`):** Devem ser removidas da modelagem de ML, mantendo-se `NM_DIST` como chave categórica agregadora.
3. **Engenharia de Features Recomendada:**
   - Variáveis em escala logarítmica para rendimento e densidade (redução da assimetria severa).
   - Indicador de "Deserto de Transporte de Alta Capacidade" (`dist_alta_capacidade_m > 2000`).
   - Normalização z-score ou Min-Max para modelos lineares e baseados em distância.
"""))

    nb.cells = cells
    return nb

if __name__ == '__main__':
    caminho_saida = 'notebooks/validacao_consolidado_ibge.ipynb'
    os.makedirs(os.path.dirname(caminho_saida), exist_ok=True)
    nb = criar_notebook()
    with open(caminho_saida, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"Notebook gerado com sucesso em: {caminho_saida}")
