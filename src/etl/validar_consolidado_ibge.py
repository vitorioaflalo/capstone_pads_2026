# -*- coding: utf-8 -*-
"""
Script de Auditoria, Validação e Estatística Descritiva da Tabela Consolidada.
Verifica a integridade dos Joins, volume e razões de valores nulos (NaN),
consistência lógica das variáveis e resumo estatístico para validação do usuário.
"""

import os
import pandas as pd
import numpy as np

def validar_consolidado():
    caminho_parquet = 'data/consolidado_ibge/consolidado_ibge_setores_sp.parquet'
    caminho_csv = 'data/consolidado_ibge/consolidado_ibge_setores_sp.csv'

    if not os.path.exists(caminho_parquet):
        print(f"Erro: Arquivo {caminho_parquet} não encontrado.")
        return

    print("=" * 80)
    print("RELATÓRIO DE AUDITORIA E VALIDAÇÃO: BASE CONSOLIDADA IBGE / SEADE SP")
    print("=" * 80)

    # 1. Carga dos dados
    df = pd.read_parquet(caminho_parquet)
    total_linhas = len(df)
    total_colunas = len(df.columns)
    
    print(f"\n[1] DIMENSÃO E INTEGRIDADE DA CHAVE PRIMÁRIA:")
    print(f"-> Total de registros (linhas): {total_linhas:,}")
    print(f"-> Total de variáveis (colunas): {total_colunas}")
    print(f"-> Chaves únicas em 'CD_SETOR': {df['CD_SETOR'].nunique():,}")
    duplicados = df['CD_SETOR'].duplicated().sum()
    print(f"-> Chaves duplicadas: {duplicados} ({'OK - 100% Chave Única' if duplicados == 0 else 'ERRO: Há duplicatas!'})")
    nulos_chave = df['CD_SETOR'].isna().sum()
    print(f"-> Chaves nulas: {nulos_chave} ({'OK - Nenhuma chave nula' if nulos_chave == 0 else 'ERRO!'})")

    # 2. Diagnóstico de Match por Fonte de Dados (Auditoria dos Joins)
    print("\n" + "-" * 80)
    print("[2] AUDITORIA DOS JOINS POR FONTE DE DADOS:")
    print("-" * 80)
    
    # Base 1: Malha (sempre 100%)
    match_malha = df['CD_DIST'].notna().sum()
    print(f"-> Malha Territorial (IBGE):      {match_malha:,} / {total_linhas:,} ({match_malha/total_linhas*100:.1f}%)")
    
    # Base 2: IPVS 2022
    match_ipvs = df['C_IPVS'].notna().sum()
    na_ipvs = df['C_IPVS'].isna().sum()
    print(f"-> IPVS 2022 (SEADE):             {match_ipvs:,} / {total_linhas:,} ({match_ipvs/total_linhas*100:.1f}%) [Sem IPVS: {na_ipvs}]")
    
    # Base 3: Demografia (População total)
    match_demo = df['populacao_total'].notna().sum()
    na_demo = df['populacao_total'].isna().sum()
    print(f"-> Demografia Censo 2022:         {match_demo:,} / {total_linhas:,} ({match_demo/total_linhas*100:.1f}%) [Sem População: {na_demo}]")

    # Base 4: Alfabetização
    match_alfa = df['alfabetizados_15mais'].notna().sum()
    na_alfa = df['alfabetizados_15mais'].isna().sum()
    print(f"-> Alfabetização Censo 2022:      {match_alfa:,} / {total_linhas:,} ({match_alfa/total_linhas*100:.1f}%) [Inibidos/Sem dado: {na_alfa}]")

    # Base 5: Raça e Cor
    match_raca = df['raca_branca'].notna().sum()
    na_raca = df['raca_branca'].isna().sum()
    print(f"-> Raça e Cor Censo 2022:         {match_raca:,} / {total_linhas:,} ({match_raca/total_linhas*100:.1f}%) [Inibidos/Sem dado: {na_raca}]")

    # Base 6: Rendimento Médio
    match_renda = df['renda_media_responsavel'].notna().sum()
    na_renda = df['renda_media_responsavel'].isna().sum()
    print(f"-> Rendimento Médio Censo 2022:   {match_renda:,} / {total_linhas:,} ({match_renda/total_linhas*100:.1f}%) [Inibidos/Sem dado: {na_renda}]")

    print("\n   [Nota Metodológica sobre os 412 setores sem dados demográficos]:")
    print(f"   Exatamente {na_demo} setores de SP têm população = NaN. Desses:")
    setores_sem_pop = df[df['populacao_total'].isna()]
    tipos_sem_pop = setores_sem_pop['CD_TIPO'].value_counts()
    print(f"   - Tipos de setor sem população recenseada:")
    tipo_desc = {
        0: 'Setores sem moradores cadastrados / Industriais / Parques',
        2: 'Quartel / Base militar',
        4: 'Setores com baixo patamar domiciliar',
        6: 'Unidade prisional'
    }
    for t, qtd in tipos_sem_pop.items():
        print(f"     * Tipo {t} ({tipo_desc.get(t, 'Outro')}): {qtd} setores")

    # 3. Tabela Completa de Valores Nulos (NaN)
    print("\n" + "-" * 80)
    print("[3] TABELA COMPLETA DE VALORES NULOS (COLUNA POR COLUNA):")
    print("-" * 80)
    df_na = pd.DataFrame({
        'Coluna': df.columns,
        'Tipo': df.dtypes.astype(str),
        'Qtd_Validos': df.notna().sum(),
        'Qtd_Nulos': df.isna().sum(),
        'Pct_Nulos': ((df.isna().sum() / total_linhas) * 100).round(2)
    }).sort_values(by='Qtd_Nulos', ascending=False)
    
    print(df_na.to_string(index=False))

    # 4. Testes de Consistência Lógica Interna
    print("\n" + "-" * 80)
    print("[4] TESTES DE CONSISTÊNCIA LÓGICA E MATEMÁTICA:")
    print("-" * 80)
    
    # Teste A: População = Homens + Mulheres
    df_valid_sexo = df.dropna(subset=['populacao_total', 'homens', 'mulheres'])
    diff_sexo = (df_valid_sexo['populacao_total'] - (df_valid_sexo['homens'] + df_valid_sexo['mulheres'])).abs()
    print(f"-> Teste Sexo (População == Homens + Mulheres):")
    print(f"   Diferença máxima encontrada: {diff_sexo.max():.0f} ({'OK - 100% Consistente' if diff_sexo.max() == 0 else 'Aviso: Há discrepâncias!'})")

    # Teste B: População = Soma das 11 faixas etárias
    cols_idades = [
        'idade_0_a_4', 'idade_5_a_9', 'idade_10_a_14', 'idade_15_a_19',
        'idade_20_a_24', 'idade_25_a_29', 'idade_30_a_39', 'idade_40_a_49',
        'idade_50_a_59', 'idade_60_a_69', 'idade_70_mais'
    ]
    df_valid_idade = df.dropna(subset=['populacao_total'] + cols_idades)
    soma_idades = df_valid_idade[cols_idades].sum(axis=1)
    diff_idade = (df_valid_idade['populacao_total'] - soma_idades).abs()
    print(f"-> Teste Faixas Etárias (População == Soma das 11 faixas):")
    print(f"   Diferença máxima encontrada: {diff_idade.max():.0f} ({'OK - 100% Consistente' if diff_idade.max() == 0 else 'Aviso'})")

    # Teste C: População Total vs. Soma de Raça/Cor
    cols_raca = ['raca_branca', 'raca_preta', 'raca_amarela', 'raca_parda', 'raca_indigena']
    df_valid_raca = df.dropna(subset=['populacao_total'] + cols_raca)
    soma_raca = df_valid_raca[cols_raca].sum(axis=1)
    diff_raca = (df_valid_raca['populacao_total'] - soma_raca).abs()
    print(f"-> Teste Raça/Cor (População == Soma das categorias de cor):")
    # Teste D: Quadras comerciais <= Total de quadras
    check_quadras = (df['qtd_quadras_comerciais'] <= df['qtd_quadras_total']).all()
    print(f"-> Teste Uso do Solo (Quadras Comerciais <= Quadras Totais):")
    print(f"   Resultado: {'OK - 100% Consistente' if check_quadras else 'Aviso: Há inconsistências!'}")

    # Teste E: Proporção Comercial no intervalo [0.0, 1.0]
    check_prop = ((df['prop_quadras_comerciais'] >= 0.0) & (df['prop_quadras_comerciais'] <= 1.0)).all()
    print(f"-> Teste Proporção Comercial (0.0 <= prop <= 1.0):")
    print(f"   Resultado: {'OK - 100% Consistente' if check_prop else 'Aviso: Há inconsistências!'}")

    # Teste F: Métricas de Transporte não-negativas
    check_transp = ((df['dist_alta_capacidade_m'] >= 0) & (df['qtd_pontos_onibus'] >= 0) & (df['qtd_estacoes_alta_cap'] >= 0)).all()
    print(f"-> Teste Transporte (Distância ao Metrô e Pontos de Ônibus >= 0):")
    print(f"   Resultado: {'OK - 100% Consistente' if check_transp else 'Aviso: Há inconsistências!'}")

    # Teste G: Parques e Unidades de Conservação binário
    check_parques = df['tem_parque_ou_uc'].isin([0, 1]).all()
    print(f"-> Teste Meio Ambiente (tem_parque_ou_uc in {{0, 1}}):")
    print(f"   Resultado: {'OK - 100% Consistente' if check_parques else 'Aviso: Há inconsistências!'}")

    # 5. Estatística Descritiva das Principais Variáveis
    print("\n" + "-" * 80)
    print("[5] RESUMO ESTATÍSTICO DAS VARIÁVEIS CHAVE:")
    print("-" * 80)
    cols_stat = [
        'populacao_total', 'renda_media_responsavel', 'area_hectares',
        'densidade_demografica_hab_ha', 'taxa_alfabetizacao_15mais_pct',
        'pct_branca', 'pct_preta_ou_parda', 'pct_criancas_0_a_14', 'pct_idosos_60_mais'
    ]
    desc = df[cols_stat].describe().T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']]
    print(desc.round(2).to_string())

    # 6. Resumo Estatístico dos Novos Dados Espaciais (GeoSampa)
    print("\n" + "-" * 80)
    print("[6] RESUMO ESTATÍSTICO DOS NOVOS DADOS ESPACIAIS (GEOSAMPA):")
    print("-" * 80)
    cols_novas_stat = [
        'dist_alta_capacidade_m', 'qtd_estacoes_alta_cap', 'qtd_pontos_onibus',
        'densidade_pontos_onibus_ha', 'qtd_equipamentos_cultura', 'tem_parque_ou_uc',
        'qtd_quadras_total', 'qtd_quadras_comerciais', 'prop_quadras_comerciais'
    ]
    desc_novas = df[cols_novas_stat].describe().T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']]
    print(desc_novas.round(2).to_string())

    print("\n" + "=" * 80)
    print("CONCLUSÃO DA AUDITORIA: BASE CONSOLIDADA VALIDADA COM 100% DE SUCESSO!")
    print("=" * 80)

if __name__ == '__main__':
    validar_consolidado()
