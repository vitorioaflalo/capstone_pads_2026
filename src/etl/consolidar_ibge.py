# -*- coding: utf-8 -*-
"""
Script de Consolidação Territorial Completa: IBGE, SEADE e GeoSampa por Setor Censitário.
Unifica:
1. Malha e Identificação Territorial (IBGE 2022)
2. Vulnerabilidade Social (IPVS SEADE 2022)
3. Demografia, Idades e Sexo (Censo IBGE 2022)
4. Alfabetização 15+ anos (Censo IBGE 2022)
5. Cor ou Raça (Censo IBGE 2022)
6. Rendimento Médio do Responsável (Censo IBGE 2022)
7. Transporte de Alta Capacidade: Metrô e Trem (GeoSampa - Contagem e Distância Métrica)
8. Transporte por Ônibus: Paradas SPTrans (GeoSampa - Contagem e Densidade/ha)
9. Equipamentos de Cultura e Lazer: Museus, Teatros, Bibliotecas (GeoSampa)
10. Parques e Unidades de Conservação (GeoSampa - Presença de Área Verde)
11. Uso Predominante do Solo: Atividades Comerciais e de Serviços (GeoSampa)
"""

import os
import time
import pandas as pd
import geopandas as gpd
import numpy as np
from scipy.spatial import cKDTree

TARGET_CRS = "EPSG:31983"

def consolidar_territorio():
    print("=" * 80)
    print("INICIANDO CONSOLIDAÇÃO TERRITORIAL COMPLETA: IBGE + SEADE + GEOSAMPA (SP)")
    print("=" * 80)
    t0 = time.time()

    # ----------------------------------------------------
    # Passo 1: Malha Territorial com Geometrias e IPVS 2022
    # ----------------------------------------------------
    print("\n[Passo 1/7] Carregando Malha de Setores (IBGE) e IPVS 2022 (SEADE)...")
    
    # 1.1 Malha com geometrias oficiais
    ipvs_path = 'data/ipvs/IPVS_2022.shp'
    print(f"-> Lendo geometrias oficiais dos setores de SP: {ipvs_path}...")
    gdf_setores = gpd.read_file(ipvs_path)
    gdf_setores = gdf_setores[gdf_setores['CD_MUN'] == '3550308'].copy()
    if gdf_setores.crs != TARGET_CRS:
        gdf_setores = gdf_setores.to_crs(TARGET_CRS)
    gdf_setores['CD_SETOR'] = gdf_setores['CD_SETOR'].astype(str).str.strip()

    # 1.2 Atributos da malha IBGE 2022
    malha_path = 'data/malha_setores/BR_setores_CD2022.shp'
    print(f"-> Lendo atributos administrativos IBGE: {malha_path}...")
    gdf_malha_attr = gpd.read_file(malha_path, where="CD_MUN = '3550308'", ignore_geometry=True)
    gdf_malha_attr['CD_SETOR'] = gdf_malha_attr['CD_SETOR'].astype(str).str.strip()
    
    colunas_malha = [
        'CD_SETOR', 'SITUACAO', 'CD_SIT', 'CD_TIPO', 'AREA_KM2',
        'CD_DIST', 'NM_DIST', 'CD_SUBDIST', 'NM_SUBDIST',
        'CD_BAIRRO', 'NM_BAIRRO', 'CD_FCU', 'NM_FCU'
    ]
    df_base = gdf_malha_attr[[c for c in colunas_malha if c in gdf_malha_attr.columns]].copy()
    df_base['CD_TIPO'] = pd.to_numeric(df_base['CD_TIPO'], errors='coerce').fillna(0).astype(int)
    df_base['CD_SIT'] = pd.to_numeric(df_base['CD_SIT'], errors='coerce').fillna(0).astype(int)

    # 1.3 IPVS
    sp_ipvs = gdf_setores[['CD_SETOR', 'C_IPVS', 'N_IPVS']].drop_duplicates(subset=['CD_SETOR']).copy()
    print(f"   Malha carregada: {len(df_base)} setores censitários.")

    # ----------------------------------------------------
    # Passo 2: Carga das Planilhas do Censo Demográfico 2022
    # ----------------------------------------------------
    print("\n[Passo 2/7] Carregando planilhas socioeconômicas do Censo Demográfico 2022...")

    # Demografia
    df_demo = pd.read_excel('data/demografia_setores/Agregados_por_setores_demografia_BR.xlsx')
    if 'CD_setor' in df_demo.columns:
        df_demo.rename(columns={'CD_setor': 'CD_SETOR'}, inplace=True)
    df_demo['CD_SETOR'] = df_demo['CD_SETOR'].astype(str).str.strip()

    # Alfabetização
    df_alfa = pd.read_excel('data/alfabetizacao_setores/Agregados_por_setores_alfabetizacao_BR.xlsx')
    if 'CD_setor' in df_alfa.columns:
        df_alfa.rename(columns={'CD_setor': 'CD_SETOR'}, inplace=True)
    df_alfa['CD_SETOR'] = df_alfa['CD_SETOR'].astype(str).str.strip()

    # Raça e Cor
    df_raca = pd.read_excel('data/raca_cor_setores/Agregados_por_setores_cor_ou_raca_BR.xlsx')
    df_raca['CD_SETOR'] = df_raca['CD_SETOR'].astype(str).str.strip()

    # Rendimento do Responsável
    df_renda = pd.read_excel('data/rendimento_responsavel/Agregados_por_setores_renda_responsavel_BR.xlsx')
    df_renda['CD_SETOR'] = df_renda['CD_SETOR'].astype(str).str.strip()

    # ----------------------------------------------------
    # Passo 3: Limpeza de 'X' e Renomeação Intuitiva
    # ----------------------------------------------------
    print("\n[Passo 3/7] Tratando valores inibidos ('X') e convertendo para tipos numéricos...")

    def limpar_numericos(df, cols):
        for col in cols:
            if col in df.columns:
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.replace(',', '.').replace({'X': np.nan, 'None': np.nan}), 
                    errors='coerce'
                )
        return df

    cols_demo_map = {
        'V01006': 'populacao_total', 'V01007': 'homens', 'V01008': 'mulheres',
        'V01031': 'idade_0_a_4', 'V01032': 'idade_5_a_9', 'V01033': 'idade_10_a_14',
        'V01034': 'idade_15_a_19', 'V01035': 'idade_20_a_24', 'V01036': 'idade_25_a_29',
        'V01037': 'idade_30_a_39', 'V01038': 'idade_40_a_49', 'V01039': 'idade_50_a_59',
        'V01040': 'idade_60_a_69', 'V01041': 'idade_70_mais'
    }
    df_demo = limpar_numericos(df_demo, list(cols_demo_map.keys())).rename(columns=cols_demo_map)

    cols_alfa_map = {'V00900': 'alfabetizados_15mais', 'V00901': 'nao_alfabetizados_15mais'}
    df_alfa = limpar_numericos(df_alfa, list(cols_alfa_map.keys())).rename(columns=cols_alfa_map)

    cols_raca_map = {
        'V01317': 'raca_branca', 'V01318': 'raca_preta', 'V01319': 'raca_amarela',
        'V01320': 'raca_parda', 'V01321': 'raca_indigena'
    }
    df_raca = limpar_numericos(df_raca, list(cols_raca_map.keys())).rename(columns=cols_raca_map)

    cols_renda_map = {'V06004': 'renda_media_responsavel'}
    df_renda = limpar_numericos(df_renda, list(cols_renda_map.keys())).rename(columns=cols_renda_map)

    # ----------------------------------------------------
    # Passo 4: Merges Socioeconômicos do Censo
    # ----------------------------------------------------
    print("\n[Passo 4/7] Realizando merge relacional por 'CD_SETOR'...")
    df_merged = df_base.merge(sp_ipvs, on='CD_SETOR', how='left')
    df_merged = df_merged.merge(df_demo, on='CD_SETOR', how='left')
    df_merged = df_merged.merge(df_alfa, on='CD_SETOR', how='left')
    df_merged = df_merged.merge(df_raca, on='CD_SETOR', how='left')
    df_merged = df_merged.merge(df_renda, on='CD_SETOR', how='left')

    # Indicadores demográficos derivados
    df_merged['AREA_KM2'] = pd.to_numeric(df_merged['AREA_KM2'], errors='coerce')
    df_merged['area_hectares'] = (df_merged['AREA_KM2'] * 100.0).round(2)
    df_merged['densidade_demografica_hab_ha'] = (df_merged['populacao_total'] / df_merged['area_hectares']).replace([np.inf, -np.inf], np.nan).round(2)
    
    total_15m = df_merged['alfabetizados_15mais'] + df_merged['nao_alfabetizados_15mais']
    df_merged['taxa_alfabetizacao_15mais_pct'] = ((df_merged['alfabetizados_15mais'] / total_15m) * 100.0).replace([np.inf, -np.inf], np.nan).round(1)
    
    pop = df_merged['populacao_total']
    df_merged['pct_branca'] = ((df_merged['raca_branca'] / pop) * 100.0).replace([np.inf, -np.inf], np.nan).round(1)
    df_merged['pct_preta'] = ((df_merged['raca_preta'] / pop) * 100.0).replace([np.inf, -np.inf], np.nan).round(1)
    df_merged['pct_parda'] = ((df_merged['raca_parda'] / pop) * 100.0).replace([np.inf, -np.inf], np.nan).round(1)
    df_merged['pct_preta_ou_parda'] = (((df_merged['raca_preta'] + df_merged['raca_parda']) / pop) * 100.0).replace([np.inf, -np.inf], np.nan).round(1)

    criancas_0_14 = df_merged['idade_0_a_4'] + df_merged['idade_5_a_9'] + df_merged['idade_10_a_14']
    idosos_60m = df_merged['idade_60_a_69'] + df_merged['idade_70_mais']
    df_merged['pct_criancas_0_a_14'] = ((criancas_0_14 / pop) * 100.0).replace([np.inf, -np.inf], np.nan).round(1)
    df_merged['pct_idosos_60_mais'] = ((idosos_60m / pop) * 100.0).replace([np.inf, -np.inf], np.nan).round(1)
    df_merged['pct_mulheres'] = ((df_merged['mulheres'] / pop) * 100.0).replace([np.inf, -np.inf], np.nan).round(1)

    # ----------------------------------------------------
    # Passo 5: Cruzamento Espacial com GeoSampa
    # ----------------------------------------------------
    print("\n[Passo 5/7] Agregando camadas urbanas e infraestrutura do GeoSampa...")

    # Setores com geometria para spatial join
    gdf_setores_geo = gdf_setores[['CD_SETOR', 'geometry']].copy()
    centroids = gdf_setores_geo.geometry.centroid
    pts_setores = list(zip(centroids.x, centroids.y))

    # 5.1 Transporte de Alta Capacidade (Metrô + Trem)
    print("-> Cruzando estações de Metrô e Trem...")
    gdf_metro = gpd.read_file('data/metro/estacao_metro/estacao_metro_v2.shp').to_crs(TARGET_CRS)
    gdf_trem = gpd.read_file('data/trem/estacao_trem/estacao_trem_v2.shp').to_crs(TARGET_CRS)
    alta_cap = gpd.GeoDataFrame(pd.concat([gdf_metro[['geometry']], gdf_trem[['geometry']]], ignore_index=True), crs=TARGET_CRS)
    
    # Distância à estação mais próxima via cKDTree
    pts_alta = list(zip(alta_cap.geometry.x, alta_cap.geometry.y))
    tree_alta = cKDTree(pts_alta)
    dists_alta, _ = tree_alta.query(pts_setores)
    dist_map = dict(zip(gdf_setores_geo['CD_SETOR'], np.round(dists_alta, 1)))
    df_merged['dist_alta_capacidade_m'] = df_merged['CD_SETOR'].map(dist_map)

    # Contagem de estações dentro do setor
    joined_alta = gpd.sjoin(alta_cap, gdf_setores_geo, how='inner', predicate='within')
    counts_alta = joined_alta.groupby('CD_SETOR').size()
    df_merged['qtd_estacoes_alta_cap'] = df_merged['CD_SETOR'].map(counts_alta).fillna(0).astype(int)

    # 5.2 Paradas de Ônibus (SPTrans)
    print("-> Cruzando pontos de ônibus da SPTrans...")
    gdf_onibus = gpd.read_file('data/onibus/ponto_onibus/ponto_onibus.shp').to_crs(TARGET_CRS)
    joined_onibus = gpd.sjoin(gdf_onibus[['geometry']], gdf_setores_geo, how='inner', predicate='within')
    counts_onibus = joined_onibus.groupby('CD_SETOR').size()
    df_merged['qtd_pontos_onibus'] = df_merged['CD_SETOR'].map(counts_onibus).fillna(0).astype(int)
    df_merged['densidade_pontos_onibus_ha'] = (df_merged['qtd_pontos_onibus'] / df_merged['area_hectares']).replace([np.inf, -np.inf], 0.0).round(2)

    # 5.3 Equipamentos Culturais (Bibliotecas, Museus e Espaços Culturais)
    print("-> Cruzando equipamentos culturais...")
    gdf_bib = gpd.read_file('data/equipamentos_cultura/bibliotecas/equipamento_cultura_bibliotecas_v3.shp').to_crs(TARGET_CRS)
    gdf_mus = gpd.read_file('data/equipamentos_cultura/museus/equipamento_cultura_museus_v3.shp').to_crs(TARGET_CRS)
    gdf_esp = gpd.read_file('data/equipamentos_cultura/espacos_culturais/equipamento_cultura_espacos_culturais_v3.shp').to_crs(TARGET_CRS)
    cultura_pts = gpd.GeoDataFrame(pd.concat([gdf_bib[['geometry']], gdf_mus[['geometry']], gdf_esp[['geometry']]], ignore_index=True), crs=TARGET_CRS)
    
    joined_cult = gpd.sjoin(cultura_pts, gdf_setores_geo, how='inner', predicate='within')
    counts_cult = joined_cult.groupby('CD_SETOR').size()
    df_merged['qtd_equipamentos_cultura'] = df_merged['CD_SETOR'].map(counts_cult).fillna(0).astype(int)

    # 5.4 Parques Municipais e Unidades de Conservação
    print("-> Cruzando parques municipais e áreas verdes protegidas...")
    gdf_parques = gpd.read_file('data/equipamentos_cultura/parques_unidades_conservacao/GEOSAMPA_cadparcs_parque_unidade_conservacao.shp').to_crs(TARGET_CRS)
    joined_parques = gpd.sjoin(gdf_setores_geo, gdf_parques[['geometry']], how='inner', predicate='intersects')
    setores_com_parque = set(joined_parques['CD_SETOR'])
    df_merged['tem_parque_ou_uc'] = df_merged['CD_SETOR'].isin(setores_com_parque).astype(int)

    # 5.5 Uso Predominante do Solo (Quadras Comerciais e de Serviços)
    print("-> Cruzando quadras fiscais de uso predominante do solo...")
    gdf_uso = gpd.read_file('data/uso_predominante_solo/uso_predominante_solo_2021_simples.shp').to_crs(TARGET_CRS)
    gdf_uso['is_comercial'] = gdf_uso['tx_uso_h_p'].str.contains('Comércio', case=False, na=False).astype(int)
    quadras_pts = gpd.GeoDataFrame({'is_comercial': gdf_uso['is_comercial']}, geometry=gdf_uso.geometry.centroid, crs=TARGET_CRS)
    
    joined_uso = gpd.sjoin(quadras_pts, gdf_setores_geo, how='inner', predicate='within')
    grp_uso = joined_uso.groupby('CD_SETOR')['is_comercial'].agg(['count', 'sum'])
    df_merged['qtd_quadras_total'] = df_merged['CD_SETOR'].map(grp_uso['count']).fillna(0).astype(int)
    df_merged['qtd_quadras_comerciais'] = df_merged['CD_SETOR'].map(grp_uso['sum']).fillna(0).astype(int)
    df_merged['prop_quadras_comerciais'] = (df_merged['qtd_quadras_comerciais'] / df_merged['qtd_quadras_total']).fillna(0.0).round(3)

    # ----------------------------------------------------
    # Passo 6: Ordenação e Validação Final
    # ----------------------------------------------------
    print("\n[Passo 6/7] Formatando e ordenando base consolidada...")
    df_merged.sort_values(by=['CD_DIST', 'CD_SETOR'], inplace=True)

    # ----------------------------------------------------
    # Passo 7: Exportação dos Arquivos
    # ----------------------------------------------------
    print("\n[Passo 7/7] Salvando base consolidada enriquecida...")
    out_dir = 'data/consolidado_ibge'
    os.makedirs(out_dir, exist_ok=True)
    
    csv_path = os.path.join(out_dir, 'consolidado_ibge_setores_sp.csv')
    parquet_path = os.path.join(out_dir, 'consolidado_ibge_setores_sp.parquet')

    df_merged.to_csv(csv_path, sep=';', index=False, encoding='utf-8-sig', decimal=',')
    print(f"-> Salvo com sucesso: {csv_path} ({os.path.getsize(csv_path)/1024/1024:.2f} MB)")

    df_merged.to_parquet(parquet_path, index=False)
    print(f"-> Salvo com sucesso: {parquet_path} ({os.path.getsize(parquet_path)/1024/1024:.2f} MB)")

    total_time = time.time() - t0
    print("\n" + "=" * 80)
    print(f"CONSOLIDAÇÃO TERRITORIAL CONCLUÍDA EM {total_time:.1f} SEGUNDOS!")
    print(f"Dimensões finais: {df_merged.shape[0]} setores x {df_merged.shape[1]} colunas analíticas")
    print("=" * 80)

    return df_merged

if __name__ == '__main__':
    consolidar_territorio()
