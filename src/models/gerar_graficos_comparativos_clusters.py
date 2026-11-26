# -*- coding: utf-8 -*-
"""
Gera os gráficos visuais comparativos entre K=4 e K=5:
1. fig09_clusters_pca_k4_vs_k5.png (Dispersão no espaço do PCA com polígonos convexos e centróides)
2. fig10_mapa_espacial_sao_paulo_k4_vs_k5.png (Mapa geográfico do município de São Paulo com os 106 ativos)
3. fig11_heatmap_perfis_centroides_k4_vs_k5.png (Heatmap das variáveis originais e padronizadas)
"""

import os
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import ConvexHull
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Carrega os dados
df = pd.read_parquet('artifacts/spatial/features_preparadas_carteira.parquet')
mask_fit = ~df.duplicated(subset=['coord_x_utm23s', 'coord_y_utm23s'], keep='first')
fit_indices = df[mask_fit].index
X_fit = df.loc[fit_indices, ['pca_dim_1', 'pca_dim_2', 'pca_dim_3']].values
X_all = df[['pca_dim_1', 'pca_dim_2', 'pca_dim_3']].values

# Ajusta K=4 e K=5
km4 = KMeans(n_clusters=4, init='k-means++', n_init=50, random_state=42).fit(X_fit)
pred_k4 = km4.predict(X_all)

km5 = KMeans(n_clusters=5, init='k-means++', n_init=50, random_state=42).fit(X_fit)
pred_k5 = km5.predict(X_all)

# Mapeia nomes intuitivos para K=4 baseando-se nas médias
# Identifica clusters de K=4:
# - Maior comércio: Centralidade (11)
# - Maior renda: Nobres (41)
# - Maior distância: Extremos (9)
# - Restante: Periferias Densas (45)
df['raw_k4'] = pred_k4
df['raw_k5'] = pred_k5

k4_means = df.groupby('raw_k4')[['prop_quadras_comerciais_15min', 'renda_media_15min', 'dist_estacao_alta_cap_m']].mean()
c_com_k4 = k4_means['prop_quadras_comerciais_15min'].idxmax()
c_ext_k4 = k4_means['dist_estacao_alta_cap_m'].idxmax()
k4_rem = [c for c in range(4) if c not in [c_com_k4, c_ext_k4]]
c_nob_k4 = k4_means.loc[k4_rem, 'renda_media_15min'].idxmax()
c_per_k4 = [c for c in k4_rem if c != c_nob_k4][0]

map_k4 = {
    c_com_k4: 'Centralidade Comercial (n=11)',
    c_nob_k4: 'Polos Nobres e Consolidados (n=41)',
    c_per_k4: 'Periferias Densas (n=45)',
    c_ext_k4: 'Extremos Desconectados (n=9)'
}
df['nome_cluster_k4'] = df['raw_k4'].map(map_k4)

# Mapeia nomes intuitivos para K=5:
k5_means = df.groupby('raw_k5')[['prop_quadras_comerciais_15min', 'renda_media_15min', 'dist_estacao_alta_cap_m']].mean()
c_com_k5 = k5_means['prop_quadras_comerciais_15min'].idxmax()
c_ext_k5 = k5_means['dist_estacao_alta_cap_m'].idxmax()
k5_rem = [c for c in range(5) if c not in [c_com_k5, c_ext_k5]]
k5_rem_sorted = k5_means.loc[k5_rem].sort_values('renda_media_15min', ascending=False).index.tolist()
c_nob_k5 = k5_rem_sorted[0]
c_mid_k5 = k5_rem_sorted[1]
c_per_k5 = k5_rem_sorted[2]

map_k5 = {
    c_com_k5: 'Centralidade Comercial (n=11)',
    c_nob_k5: 'Polos de Altíssima Renda (n=23)',
    c_mid_k5: 'Classe Média Consolidada (n=25)',
    c_per_k5: 'Periferias Densas (n=38)',
    c_ext_k5: 'Extremos Desconectados (n=9)'
}
df['nome_cluster_k5'] = df['raw_k5'].map(map_k5)

# Cores consistentes
cores_k4 = {
    'Centralidade Comercial (n=11)': '#e41a1c',       # Vermelho vibrante
    'Polos Nobres e Consolidados (n=41)': '#377eb8',  # Azul nobre
    'Periferias Densas (n=45)': '#4daf4a',            # Verde popular
    'Extremos Desconectados (n=9)': '#984ea3'         # Roxo isolado
}

cores_k5 = {
    'Centralidade Comercial (n=11)': '#e41a1c',       # Vermelho vibrante
    'Polos de Altíssima Renda (n=23)': '#377eb8',     # Azul nobre
    'Classe Média Consolidada (n=25)': '#ff7f00',     # Laranja classe média
    'Periferias Densas (n=38)': '#4daf4a',            # Verde popular
    'Extremos Desconectados (n=9)': '#984ea3'         # Roxo isolado
}

# =============================================================================
# FIGURA 9: Dispersão no Espaço do PCA (PC1 vs PC2) lado a lado
# =============================================================================
print("-> Gerando Figura 9: Comparativo no Espaço do PCA (K=4 vs K=5)...")
fig, axes = plt.subplots(1, 2, figsize=(20, 9))

# Painel K=4
ax = axes[0]
for nome, grp in df.groupby('nome_cluster_k4'):
    cor = cores_k4[nome]
    pts = grp[['pca_dim_1', 'pca_dim_2']].values
    ax.scatter(pts[:, 0], pts[:, 1], c=cor, label=nome, s=75, edgecolor='k', alpha=0.85, zorder=3)
    if len(pts) >= 3:
        try:
            hull = ConvexHull(pts)
            for simplex in hull.simplices:
                ax.plot(pts[simplex, 0], pts[simplex, 1], color=cor, linestyle='--', linewidth=1.5, alpha=0.6, zorder=2)
            ax.fill(pts[hull.vertices, 0], pts[hull.vertices, 1], color=cor, alpha=0.1, zorder=1)
        except:
            pass
    # Centróide
    c_x, c_y = pts.mean(axis=0)
    ax.scatter(c_x, c_y, c=cor, s=250, marker='X', edgecolor='black', linewidth=2, zorder=4)

ax.axhline(0, color='gray', linestyle=':', linewidth=0.8)
ax.axvline(0, color='gray', linestyle=':', linewidth=0.8)
ax.set_title('Cenário A: K = 4 Clusters (Espaço PCA PC1 x PC2)\nDavies-Bouldin: 0,871 (Mais compacto) | Silhueta: 0,384', fontsize=12, fontweight='bold')
ax.set_xlabel('PC1: Centralidade, Comércio e Riqueza (44,6%)', fontsize=11, fontweight='bold')
ax.set_ylabel('PC2: Demanda Popular e Ônibus (22,8%)', fontsize=11, fontweight='bold')
ax.legend(loc='upper right', frameon=True, fontsize=10)
ax.grid(True)

# Painel K=5
ax = axes[1]
for nome, grp in df.groupby('nome_cluster_k5'):
    cor = cores_k5[nome]
    pts = grp[['pca_dim_1', 'pca_dim_2']].values
    ax.scatter(pts[:, 0], pts[:, 1], c=cor, label=nome, s=75, edgecolor='k', alpha=0.85, zorder=3)
    if len(pts) >= 3:
        try:
            hull = ConvexHull(pts)
            for simplex in hull.simplices:
                ax.plot(pts[simplex, 0], pts[simplex, 1], color=cor, linestyle='--', linewidth=1.5, alpha=0.6, zorder=2)
            ax.fill(pts[hull.vertices, 0], pts[hull.vertices, 1], color=cor, alpha=0.1, zorder=1)
        except:
            pass
    # Centróide
    c_x, c_y = pts.mean(axis=0)
    ax.scatter(c_x, c_y, c=cor, s=250, marker='X', edgecolor='black', linewidth=2, zorder=4)

ax.axhline(0, color='gray', linestyle=':', linewidth=0.8)
ax.axvline(0, color='gray', linestyle=':', linewidth=0.8)
ax.set_title('Cenário B: K = 5 Clusters (Espaço PCA PC1 x PC2)\nSeparação da Classe Média (Laranja) da Alta Renda (Azul)', fontsize=12, fontweight='bold')
ax.set_xlabel('PC1: Centralidade, Comércio e Riqueza (44,6%)', fontsize=11, fontweight='bold')
ax.set_ylabel('PC2: Demanda Popular e Ônibus (22,8%)', fontsize=11, fontweight='bold')
ax.legend(loc='upper right', frameon=True, fontsize=10)
ax.grid(True)

plt.tight_layout()
fig9_path = 'artifacts/figures/fig09_clusters_pca_k4_vs_k5.png'
plt.savefig(fig9_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"   [OK] Salvo: {fig9_path}")

# =============================================================================
# FIGURA 10: Mapa Geográfico da Cidade de São Paulo (K=4 vs K=5)
# =============================================================================
print("-> Gerando Figura 10: Mapa Geográfico Espacial de São Paulo (K=4 vs K=5)...")
gdf_setores = gpd.read_file('data/ipvs/IPVS_2022.shp')
sp_boundary = gdf_setores[gdf_setores['CD_MUN'] == '3550308'].dissolve().to_crs('EPSG:31983')

gdf_pts = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df['coord_x_utm23s'], df['coord_y_utm23s']),
    crs='EPSG:31983'
)

fig, axes = plt.subplots(1, 2, figsize=(20, 12))

# Mapa K=4
ax = axes[0]
sp_boundary.plot(ax=ax, color='#f0f0f0', edgecolor='#888888', linewidth=1.2, zorder=1)
for nome, grp in gdf_pts.groupby('nome_cluster_k4'):
    cor = cores_k4[nome]
    grp.plot(ax=ax, color=cor, label=nome, markersize=80, edgecolor='k', linewidth=0.8, alpha=0.9, zorder=3)
ax.set_title('Mapa Geográfico da Carteira SPP: Cenário K = 4 Clusters\n4 Macrorregiões de Modelagem Contratual', fontsize=13, fontweight='bold')
ax.set_axis_off()
ax.legend(loc='lower left', frameon=True, fontsize=10)

# Mapa K=5
ax = axes[1]
sp_boundary.plot(ax=ax, color='#f0f0f0', edgecolor='#888888', linewidth=1.2, zorder=1)
for nome, grp in gdf_pts.groupby('nome_cluster_k5'):
    cor = cores_k5[nome]
    grp.plot(ax=ax, color=cor, label=nome, markersize=80, edgecolor='k', linewidth=0.8, alpha=0.9, zorder=3)
ax.set_title('Mapa Geográfico da Carteira SPP: Cenário K = 5 Clusters\nDetecção Espacial da Faixa de Classe Média (Laranja)', fontsize=13, fontweight='bold')
ax.set_axis_off()
ax.legend(loc='lower left', frameon=True, fontsize=10)

plt.tight_layout()
fig10_path = 'artifacts/figures/fig10_mapa_espacial_sao_paulo_k4_vs_k5.png'
plt.savefig(fig10_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"   [OK] Salvo: {fig10_path}")

# =============================================================================
# FIGURA 11: Heatmap de Impressão Digital dos Centróides (K=4 vs K=5)
# =============================================================================
print("-> Gerando Figura 11: Heatmap de Impressão Digital dos Centróides...")
feature_cols = [
    'densidade_demografica_hab_km2',
    'renda_media_15min',
    'ipvs_medio_15min',
    'dist_estacao_alta_cap_m',
    'densidade_pontos_onibus_km2',
    'prop_quadras_comerciais_15min',
    'densidade_equip_cultura_km2'
]
short_labels = [
    'Dens. Demográfica', 'Renda Média', 'IPVS Médio',
    'Dist. Trilhos', 'Dens. Ônibus', 'Prop. Comércio', 'Dens. Cultura'
]

# Normaliza com Z-score para colocar todos os centróides na mesma escala de calor (-2 a +2)
scaler = StandardScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df[feature_cols]), columns=short_labels)
df_scaled['cluster_k4'] = df['nome_cluster_k4']
df_scaled['cluster_k5'] = df['nome_cluster_k5']

heat_k4 = df_scaled.groupby('cluster_k4')[short_labels].mean()
heat_k5 = df_scaled.groupby('cluster_k5')[short_labels].mean()

fig, axes = plt.subplots(2, 1, figsize=(14, 10))

sns.heatmap(heat_k4, annot=True, fmt='.2f', cmap='vlag', vmin=-1.8, vmax=1.8, ax=axes[0], cbar_kws={'label': 'Z-Score Médio do Cluster'})
axes[0].set_title('Heatmap de Perfil dos Centróides: Cenário K = 4 Clusters (Valores Padronizados)', fontsize=12, fontweight='bold')
axes[0].set_ylabel('')

sns.heatmap(heat_k5, annot=True, fmt='.2f', cmap='vlag', vmin=-1.8, vmax=1.8, ax=axes[1], cbar_kws={'label': 'Z-Score Médio do Cluster'})
axes[1].set_title('Heatmap de Perfil dos Centróides: Cenário K = 5 Clusters (Desdobramento da Classe Média)', fontsize=12, fontweight='bold')
axes[1].set_ylabel('')

plt.tight_layout()
fig11_path = 'artifacts/figures/fig11_heatmap_perfis_centroides_k4_vs_k5.png'
plt.savefig(fig11_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"   [OK] Salvo: {fig11_path}")

print("-> Todos os gráficos comparativos foram gerados com sucesso!")
