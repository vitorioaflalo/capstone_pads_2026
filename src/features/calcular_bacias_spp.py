# -*- coding: utf-8 -*-
"""
Módulo de Engenharia de Features Territoriais da Carteira da SPP.
Gera as Bacias de Demanda de 15 minutos a pé (isócronas calibradas com offset de borda)
e executa o Spatial Join com interpolação proporcional por área sobre os 27.301 setores
censitários do Censo 2022 / IPVS SEADE e camadas de infraestrutura do GeoSampa.

Outputs gerados:
1. artifacts/spatial/bacias_carteira_spp.geojson (Polígonos vetoriais das 106 bacias)
2. artifacts/spatial/features_carteira_spp.parquet (Dataset analítico para Modelagem / ML)
3. artifacts/spatial/features_carteira_spp.csv (Tabela legível para negócio / SPP)
"""

import os
import re
import time
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from scipy.spatial import cKDTree

TARGET_CRS = "EPSG:31983"
WALK_DISTANCE_M = 1000.0  # Raio equivalente a 15 min de caminhada urbana (~1.200m com circuidade 1.2)
OFFSET_THRESHOLD_M = 30.0  # Abaixo disso, o ativo é tratado como pontual puro

def carregar_carteira_spp(caminho_excel: str = "data/parcerias_lat_long.xlsx") -> gpd.GeoDataFrame:
    """Lê a carteira da SPP, valida geometrias e projeta para EPSG:31983."""
    print("-> [1/6] Lendo carteira de ativos da SPP...")
    df = pd.read_excel(caminho_excel)
    
    pts = []
    for val in df['geometry']:
        m = re.search(r'POINT\s*\(\s*([-\d\.]+)\s+([-\d\.]+)\s*\)', str(val))
        if m:
            lat, lon = float(m.group(1)), float(m.group(2))
            pts.append(Point(lon, lat))
        else:
            pts.append(None)
            
    gdf = gpd.GeoDataFrame(df, geometry=pts, crs="EPSG:4326").to_crs(TARGET_CRS)
    gdf['id_ativo'] = range(1, len(gdf) + 1)
    
    # Tratamento da área física declarada e raio equivalente
    gdf['area_declarada_m2'] = pd.to_numeric(gdf['ppp_area m2'], errors='coerce').fillna(0.0)
    gdf['r_offset_m'] = np.sqrt(gdf['area_declarada_m2'] / np.pi).round(2)
    
    # Coordenadas projetadas
    gdf['coord_x_utm23s'] = gdf.geometry.x.round(2)
    gdf['coord_y_utm23s'] = gdf.geometry.y.round(2)
    
    return gdf

def gerar_poligonos_bacias(gdf_spp: gpd.GeoDataFrame, walk_dist: float = WALK_DISTANCE_M) -> gpd.GeoDataFrame:
    """
    Constrói a geometria da bacia de demanda de 15 minutos:
    - Borda externa: R_offset + D_walk
    - Subtração da área interna se o ativo possuir dimensão territorial relevante (> 30m).
    """
    print(f"-> [2/6] Gerando geometrias das bacias de demanda (Walk Distance = {walk_dist}m)...")
    bacias = []
    bacias_outer = []
    for _, row in gdf_spp.iterrows():
        pt = row.geometry
        r_off = row['r_offset_m']
        poly_outer = pt.buffer(r_off + walk_dist)
        bacias_outer.append(poly_outer)
        
        if r_off > OFFSET_THRESHOLD_M:
            poly_inner = pt.buffer(r_off)
            poly_bacia = poly_outer.difference(poly_inner)
        else:
            poly_bacia = poly_outer
            
        bacias.append(poly_bacia)
        
    gdf_bacias = gdf_spp.copy()
    gdf_bacias['geometry_ponto'] = gdf_spp.geometry
    gdf_bacias['geometry_outer'] = bacias_outer
    gdf_bacias['geometry'] = bacias
    gdf_bacias['area_bacia_km2'] = (gdf_bacias.geometry.area / 1e6).round(4)
    gdf_bacias['area_bacia_ha'] = (gdf_bacias.geometry.area / 1e4).round(2)
    
    return gdf_bacias

def cruzar_socioeconomia_censo_ipvs(gdf_bacias: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Executa interpolação proporcional por área com os 27.301 setores censitários (IBGE Censo 2022 + IPVS 2022).
    """
    print("-> [3/6] Realizando overlay espacial e interpolação proporcional com Censo 2022 e IPVS...")
    
    # 1. Carrega dados tabulares consolidados
    df_censo = pd.read_parquet('data/consolidado_ibge/consolidado_ibge_setores_sp.parquet')
    df_censo['CD_SETOR'] = df_censo['CD_SETOR'].astype(str).str.strip()
    
    # 2. Carrega geometrias oficiais dos setores censitários
    gdf_setores = gpd.read_file('data/ipvs/IPVS_2022.shp')
    gdf_setores = gdf_setores[gdf_setores['CD_MUN'] == '3550308'].to_crs(TARGET_CRS)
    gdf_setores['CD_SETOR'] = gdf_setores['CD_SETOR'].astype(str).str.strip()
    gdf_setores['area_setor_orig_m2'] = gdf_setores.geometry.area
    
    cols_censo = [
        'CD_SETOR', 'C_IPVS', 'N_IPVS', 'populacao_total', 'renda_media_responsavel',
        'taxa_alfabetizacao_15mais_pct', 'pct_preta_ou_parda', 'pct_criancas_0_a_14',
        'pct_idosos_60_mais', 'pct_mulheres'
    ]
    gdf_setores = gdf_setores[['CD_SETOR', 'area_setor_orig_m2', 'geometry']].merge(
        df_censo[cols_censo], on='CD_SETOR', how='left'
    )
    
    # 3. Intersecção vetorial das bacias com a malha censitária
    cols_bacia_over = ['id_ativo', 'area_bacia_km2', 'geometry']
    overlay_df = gpd.overlay(gdf_setores, gdf_bacias[cols_bacia_over], how='intersection')
    
    # Fração territorial do setor contida na bacia
    overlay_df['area_inter_m2'] = overlay_df.geometry.area
    overlay_df['frac_area'] = (overlay_df['area_inter_m2'] / overlay_df['area_setor_orig_m2']).clip(upper=1.0)
    
    # Ponderação de população
    overlay_df['pop_inter'] = overlay_df['populacao_total'] * overlay_df['frac_area']
    overlay_df['renda_pond'] = overlay_df['renda_media_responsavel'] * overlay_df['pop_inter']
    overlay_df['ipvs_num'] = pd.to_numeric(overlay_df['C_IPVS'], errors='coerce')
    overlay_df['ipvs_pond'] = overlay_df['ipvs_num'] * overlay_df['pop_inter']
    
    # Ponderação demográfica adicional
    overlay_df['alfa_pond'] = overlay_df['taxa_alfabetizacao_15mais_pct'] * overlay_df['pop_inter']
    overlay_df['preta_parda_pond'] = overlay_df['pct_preta_ou_parda'] * overlay_df['pop_inter']
    overlay_df['idosos_pond'] = overlay_df['pct_idosos_60_mais'] * overlay_df['pop_inter']
    overlay_df['criancas_pond'] = overlay_df['pct_criancas_0_a_14'] * overlay_df['pop_inter']
    
    def _calc_stats(g):
        p_tot = g['pop_inter'].sum()
        area_cob_km2 = g['area_inter_m2'].sum() / 1e6
        
        mask_renda = g['renda_media_responsavel'].notna()
        pop_renda = g.loc[mask_renda, 'pop_inter'].sum()
        renda_med = (g.loc[mask_renda, 'renda_pond'].sum() / pop_renda) if pop_renda > 0 else np.nan
        
        mask_ipvs = g['ipvs_num'].notna()
        pop_ipvs = g.loc[mask_ipvs, 'pop_inter'].sum()
        ipvs_med = (g.loc[mask_ipvs, 'ipvs_pond'].sum() / pop_ipvs) if pop_ipvs > 0 else np.nan
        
        mode_vals = g['ipvs_num'].dropna().mode()
        ipvs_moda = mode_vals.iloc[0] if len(mode_vals) > 0 else np.nan
        
        # Correção do denominador (sigilo estatístico IBGE "X"/NaN):
        # Pondera exclusivamente pela população dos setores com informação válida na variável
        mask_alfa = g['taxa_alfabetizacao_15mais_pct'].notna()
        pop_alfa = g.loc[mask_alfa, 'pop_inter'].sum()
        alfa_med = (g.loc[mask_alfa, 'alfa_pond'].sum() / pop_alfa) if pop_alfa > 0 else np.nan
        
        mask_pp = g['pct_preta_ou_parda'].notna()
        pop_pp = g.loc[mask_pp, 'pop_inter'].sum()
        preta_parda = (g.loc[mask_pp, 'preta_parda_pond'].sum() / pop_pp) if pop_pp > 0 else np.nan
        
        mask_id = g['pct_idosos_60_mais'].notna()
        pop_id = g.loc[mask_id, 'pop_inter'].sum()
        idosos = (g.loc[mask_id, 'idosos_pond'].sum() / pop_id) if pop_id > 0 else np.nan
        
        mask_cr = g['pct_criancas_0_a_14'].notna()
        pop_cr = g.loc[mask_cr, 'pop_inter'].sum()
        criancas = (g.loc[mask_cr, 'criancas_pond'].sum() / pop_cr) if pop_cr > 0 else np.nan
        
        return pd.Series({
            'area_coberta_sp_km2': area_cob_km2,
            'populacao_15min': p_tot,
            'renda_media_15min': renda_med,
            'ipvs_medio_15min': ipvs_med,
            'ipvs_moda_15min': ipvs_moda,
            'taxa_alfabetizacao_15min': alfa_med,
            'pct_preta_ou_parda_15min': preta_parda,
            'pct_idosos_15min': idosos,
            'pct_criancas_15min': criancas,
            'qtd_setores_interceptados': len(g['CD_SETOR'].unique())
        })

    # Agrupamento por bacia do equipamento
    grp = overlay_df[['id_ativo', 'CD_SETOR', 'area_inter_m2', 'pop_inter',
                      'renda_media_responsavel', 'renda_pond', 'ipvs_num', 'ipvs_pond',
                      'taxa_alfabetizacao_15mais_pct', 'alfa_pond',
                      'pct_preta_ou_parda', 'preta_parda_pond',
                      'pct_idosos_60_mais', 'idosos_pond',
                      'pct_criancas_0_a_14', 'criancas_pond']].groupby('id_ativo', as_index=False).apply(_calc_stats)
    if 'id_ativo' not in grp.columns:
        grp = grp.reset_index()
    
    # Arredondamentos
    grp['area_coberta_sp_km2'] = grp['area_coberta_sp_km2'].round(4)
    grp['populacao_15min'] = grp['populacao_15min'].round(0).astype(int)
    grp['renda_media_15min'] = grp['renda_media_15min'].round(2)
    grp['ipvs_medio_15min'] = grp['ipvs_medio_15min'].round(2)
    grp['taxa_alfabetizacao_15min'] = grp['taxa_alfabetizacao_15min'].round(2)
    grp['pct_preta_ou_parda_15min'] = grp['pct_preta_ou_parda_15min'].round(2)
    grp['pct_idosos_15min'] = grp['pct_idosos_15min'].round(2)
    grp['pct_criancas_15min'] = grp['pct_criancas_15min'].round(2)
    
    return grp

def cruzar_infraestrutura_geosampa(gdf_bacias: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Agrega camadas pontuais e poligonais do GeoSampa no interior de cada bacia de demanda.
    """
    print("-> [4/6] Agregando camadas de transporte, uso do solo e cultura do GeoSampa...")
    
    res_df = pd.DataFrame({'id_ativo': gdf_bacias['id_ativo']})
    
    # 1. Metrô e Trem (Alta Capacidade)
    gdf_metro = gpd.read_file('data/metro/estacao_metro/estacao_metro_v2.shp').to_crs(TARGET_CRS)
    gdf_trem = gpd.read_file('data/trem/estacao_trem/estacao_trem_v2.shp').to_crs(TARGET_CRS)
    alta_cap = gpd.GeoDataFrame(
        pd.concat([gdf_metro[['geometry']], gdf_trem[['geometry']]], ignore_index=True),
        crs=TARGET_CRS
    )
    
    # 1.1 Contagem dentro do polígono externo completo (geometry_outer),
    # garantindo que estações, paradas ou equipamentos culturais situados dentro
    # do próprio ativo não sejam excluídos pelo recorte anelar interno.
    bacias_geom = gdf_bacias[['id_ativo', 'geometry']]
    bacias_outer_geom = gpd.GeoDataFrame(
        {'id_ativo': gdf_bacias['id_ativo']},
        geometry=gdf_bacias['geometry_outer'],
        crs=TARGET_CRS
    )
    join_alta = gpd.sjoin(alta_cap, bacias_outer_geom, how='inner', predicate='within')
    count_alta = join_alta.groupby('id_ativo').size()
    res_df['qtd_estacoes_alta_cap_15min'] = res_df['id_ativo'].map(count_alta).fillna(0).astype(int)
    
    # 1.2 Distância da estação mais próxima até a borda física do ativo (descontando r_offset_m)
    pts_spp = list(zip(gdf_bacias['geometry_ponto'].x, gdf_bacias['geometry_ponto'].y))
    pts_alta = list(zip(alta_cap.geometry.x, alta_cap.geometry.y))
    tree_alta = cKDTree(pts_alta)
    dists_alta_centroide, _ = tree_alta.query(pts_spp)
    dists_alta_borda = np.maximum(0.0, dists_alta_centroide - gdf_bacias['r_offset_m'].values)
    res_df['dist_estacao_alta_cap_m'] = np.round(dists_alta_borda, 1)
    
    # 2. Ônibus (SPTrans) — avaliado sobre bacias_outer_geom para incluir paradas internas aos Terminais
    gdf_onibus = gpd.read_file('data/onibus/ponto_onibus/ponto_onibus.shp').to_crs(TARGET_CRS)
    join_onibus = gpd.sjoin(gdf_onibus[['geometry']], bacias_outer_geom, how='inner', predicate='within')
    count_onibus = join_onibus.groupby('id_ativo').size()
    res_df['qtd_pontos_onibus_15min'] = res_df['id_ativo'].map(count_onibus).fillna(0).astype(int)
    
    # 3. Equipamentos Culturais (Bibliotecas, Museus, Teatros) — avaliado sobre bacias_outer_geom
    gdf_bib = gpd.read_file('data/equipamentos_cultura/bibliotecas/equipamento_cultura_bibliotecas_v3.shp').to_crs(TARGET_CRS)
    gdf_mus = gpd.read_file('data/equipamentos_cultura/museus/equipamento_cultura_museus_v3.shp').to_crs(TARGET_CRS)
    gdf_esp = gpd.read_file('data/equipamentos_cultura/espacos_culturais/equipamento_cultura_espacos_culturais_v3.shp').to_crs(TARGET_CRS)
    cultura_pts = gpd.GeoDataFrame(
        pd.concat([gdf_bib[['geometry']], gdf_mus[['geometry']], gdf_esp[['geometry']]], ignore_index=True),
        crs=TARGET_CRS
    )
    join_cult = gpd.sjoin(cultura_pts, bacias_outer_geom, how='inner', predicate='within')
    count_cult = join_cult.groupby('id_ativo').size()
    res_df['qtd_equipamentos_cultura_15min'] = res_df['id_ativo'].map(count_cult).fillna(0).astype(int)
    
    # 4. Uso Predominante do Solo (Quadras Comerciais e de Serviços)
    # A proporção comercial (prop_quadras_comerciais_15min) é calculada pela razão exata
    # entre a ÁREA (m²) das quadras de Comércio/Serviços e a ÁREA total (m²) das quadras fiscais
    # intersectadas na bacia (evitando distorção por tamanho heterogêneo de quarteirões).
    gdf_uso = gpd.read_file('data/uso_predominante_solo/uso_predominante_solo_2021_simples.shp').to_crs(TARGET_CRS)
    gdf_uso['is_comercial'] = gdf_uso['tx_uso_h_p'].str.contains('Comércio', case=False, na=False).astype(int)
    
    over_uso = gpd.overlay(gdf_uso[['is_comercial', 'geometry']], bacias_geom, how='intersection')
    over_uso['area_quadra_m2'] = over_uso.geometry.area
    over_uso['area_comercial_m2'] = over_uso['area_quadra_m2'] * over_uso['is_comercial']
    
    grp_uso = over_uso.groupby('id_ativo').agg(
        qtd_total=('is_comercial', 'count'),
        qtd_comercial=('is_comercial', 'sum'),
        area_total_m2=('area_quadra_m2', 'sum'),
        area_comercial_m2=('area_comercial_m2', 'sum')
    )
    res_df['qtd_quadras_total_15min'] = res_df['id_ativo'].map(grp_uso['qtd_total']).fillna(0).astype(int)
    res_df['qtd_quadras_comerciais_15min'] = res_df['id_ativo'].map(grp_uso['qtd_comercial']).fillna(0).astype(int)
    prop_area_com = (grp_uso['area_comercial_m2'] / grp_uso['area_total_m2'].replace(0, np.nan)).fillna(0.0)
    res_df['prop_quadras_comerciais_15min'] = res_df['id_ativo'].map(prop_area_com).fillna(0.0).round(4)
    
    return res_df

def executar_pipeline_bacias():
    """Função mestre que orquestra todo o cálculo das features da carteira SPP."""
    t0 = time.time()
    print("=" * 80)
    print("INICIANDO CÁLCULO DAS BACIAS DE DEMANDA E FEATURES SOCIOESPACIAIS (SPP)")
    print("=" * 80)
    
    os.makedirs('artifacts/spatial', exist_ok=True)
    os.makedirs('artifacts/models', exist_ok=True)
    
    # 1. Carrega Carteira
    gdf_spp = carregar_carteira_spp()
    
    # 2. Gera Polígonos de Demanda (Bacias de 15 minutos com Offset)
    gdf_bacias = gerar_poligonos_bacias(gdf_spp)
    
    # 3. Interpolação Socioeconômica (Censo 2022 + IPVS 2022)
    df_socio = cruzar_socioeconomia_censo_ipvs(gdf_bacias)
    
    # 4. Infraestrutura Urbana (GeoSampa)
    df_infra = cruzar_infraestrutura_geosampa(gdf_bacias)
    
    # 5. Consolidação e Engenharia de Features Finais
    print("-> [5/6] Consolidando dataset mestre de features territoriais...")
    features = gdf_bacias[[
        'id_ativo', 'ppp', 'Parceria', 'ppp_conced', 'ppp_modali', 'ppp_conces',
        'ppp_invest', 'area_declarada_m2', 'r_offset_m', 'area_bacia_km2',
        'coord_x_utm23s', 'coord_y_utm23s', 'geometry'
    ]].copy()
    
    features = features.merge(df_socio, on='id_ativo', how='left')
    features = features.merge(df_infra, on='id_ativo', how='left')
    
    # Densidades derivadas usando a área efetivamente coberta em SP (corrige efeito de divisa municipal)
    area_efetiva = features['area_coberta_sp_km2'].replace(0, np.nan).fillna(features['area_bacia_km2'])
    features['densidade_demografica_hab_km2'] = (
        features['populacao_15min'] / area_efetiva
    ).round(1)
    features['densidade_pontos_onibus_km2'] = (
        features['qtd_pontos_onibus_15min'] / area_efetiva
    ).round(2)
    features['densidade_equip_cultura_km2'] = (
        features['qtd_equipamentos_cultura_15min'] / area_efetiva
    ).round(2)
    
    # 6. Exportação dos Produtos Finais
    print("-> [6/6] Exportando artefatos espaciais e tabulares...")
    
    # 6.1 GeoJSON vetorial com os polígonos das bacias
    geojson_path = "artifacts/spatial/bacias_carteira_spp.geojson"
    features.to_file(geojson_path, driver="GeoJSON")
    print(f"   [OK] GeoJSON gerado: {geojson_path}")
    
    # 6.2 Parquet tabular para o modelo de Machine Learning
    df_tabular = features.drop(columns=['geometry'])
    parquet_path = "artifacts/spatial/features_carteira_spp.parquet"
    df_tabular.to_parquet(parquet_path, index=False)
    print(f"   [OK] Parquet ML gerado: {parquet_path}")
    
    # 6.3 CSV formatado para visualização em Excel / Apresentação SPP
    csv_path = "artifacts/spatial/features_carteira_spp.csv"
    df_tabular.to_csv(csv_path, sep=";", decimal=",", index=False, encoding="utf-8-sig")
    print(f"   [OK] CSV de Negocio gerado: {csv_path}")
    
    duracao = time.time() - t0
    print("\n" + "=" * 80)
    print(f"PIPELINE DE BACIAS CONCLUÍDO COM SUCESSO EM {duracao:.2f} SEGUNDOS!")
    print(f"Ativos processados: {len(features)} equipamentos da carteira SPP")
    print(f"Total de variáveis analíticas extraídas: {features.shape[1]}")
    print("=" * 80)
    
    return features

if __name__ == '__main__':
    executar_pipeline_bacias()
