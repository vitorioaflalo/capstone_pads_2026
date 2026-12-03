# -*- coding: utf-8 -*-
"""
Fase V2 — Validação Geográfica e Sensibilidade Espacial (MAUP, Moran, Regime A vs B, Polígono Real).

Outputs em `validacoes/v2_geografico_maup/`:
- tabelas/sensibilidade_raios_maup.csv
- tabelas/ativos_sensiveis_ao_raio.csv
- tabelas/moran_autocorrelacao.csv
- tabelas/treino_cidade_vs_carteira.csv
- tabelas/poligono_real_vs_circulo.csv
- figuras/comparativo_raios_e_regimes.png

Uso: $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; python validacoes/scripts/v2_validar_geografico_maup.py
"""

import os
import sys
import unicodedata
import difflib
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from validacoes.scripts.v3_validar_normalizacoes import DomainTransformV2  # noqa: E402
from src.features.calcular_bacias_spp import (  # noqa: E402
    TARGET_CRS,
    carregar_camadas,
    carregar_carteira_spp,
    calcular_features_bacias,
)

OUT_DIR = "validacoes/v2_geografico_maup"
TAB_DIR = os.path.join(OUT_DIR, "tabelas")
FIG_DIR = os.path.join(OUT_DIR, "figuras")
RAIOS = [500.0, 800.0, 1000.0, 1500.0]
BASE_R = 1000.0
K = 4
FEATS = [
    "densidade_demografica_hab_km2",
    "renda_media_15min",
    "prop_pop_alta_vulnerabilidade_15min",
    "dist_estacao_alta_cap_m",
    "densidade_pontos_onibus_km2",
    "prop_area_con_comercial_iptu_15min",
    "densidade_equip_cultura_km2",
]


def alinhar(y_ref, y_new, k=K):
    cost = np.zeros((k, k), dtype=int)
    for i in range(k):
        for j in range(k):
            cost[i, j] = -int(np.sum((y_ref == i) & (y_new == j)))
    r, c = linear_sum_assignment(cost)
    m = {c[i]: r[i] for i in range(len(r))}
    return np.array([m.get(int(v), int(v)) for v in y_new])


def tucker(a, b):
    return float(abs(np.dot(a, b)) / np.sqrt(np.dot(a, a) * np.dot(b, b)))


def ajustar_pipeline(X_fit, n_pcs=3):
    dt = DomainTransformV2(FEATS)
    sc = StandardScaler()
    Z = sc.fit_transform(dt.fit_transform(X_fit))
    pca = PCA(n_components=n_pcs, random_state=42).fit(Z)
    E = pca.transform(Z)
    km = KMeans(n_clusters=K, n_init=20, random_state=42).fit(E)
    return dt, sc, pca, km, Z, E


def projetar(modelo, X):
    dt, sc, pca, km, _, _ = modelo
    E = pca.transform(sc.transform(dt.transform(X)))
    return E, km.predict(E)


def moran_knn(vals, coords, k=5, n_perm=999, seed=42):
    """I de Moran global (pesos kNN k=5 padronizados por linha) + p-valor por permutação."""
    n = len(vals)
    tree = cKDTree(coords)
    _, idx = tree.query(coords, k=k + 1)
    W = np.zeros((n, n))
    for i in range(n):
        for j in idx[i, 1:]:
            W[i, j] = 1.0 / k

    def _i(v):
        z = v - v.mean()
        return float((n / W.sum()) * (z @ W @ z) / (z @ z))

    obs = _i(vals)
    rng = np.random.default_rng(seed)
    perm = np.array([_i(rng.permutation(vals)) for _ in range(n_perm)])
    p = float((np.sum(np.abs(perm - perm.mean()) >= abs(obs - perm.mean())) + 1) / (n_perm + 1))
    return obs, float(-1.0 / (n - 1)), p


def norm_txt(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    for w in ["parque", "municipal", "do ", "da ", "de ", "dos ", "das "]:
        s = s.replace(w, " ")
    return " ".join(s.split())


def main():
    os.makedirs(TAB_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    print("-> Carregando camadas e carteira...")
    camadas = carregar_camadas()
    gdf = carregar_carteira_spp()
    uniq = ~gdf.duplicated(subset=["coord_x_utm23s", "coord_y_utm23s"], keep="first").values
    nomes = gdf["ppp"].values

    # ------------------------------------------------------------------ V2.1 MAUP
    feats_r, modelos_r, lbl_r, E_r = {}, {}, {}, {}
    for r in RAIOS:
        print(f"-> [V2.1] Raio {r:.0f} m ...")
        f = calcular_features_bacias(gdf, camadas, walk_dist=r)
        feats_r[r] = f
        X = f[FEATS].values
        modelos_r[r] = ajustar_pipeline(X[uniq])
        E_r[r], lbl_r[r] = projetar(modelos_r[r], X)

    base_lbl = lbl_r[BASE_R]
    base_load = modelos_r[BASE_R][2].components_
    rows, sens = [], {}
    for r in RAIOS:
        dt, sc, pca, km, Z, E = modelos_r[r]
        aligned = alinhar(base_lbl, lbl_r[r])
        tuck = [tucker(pca.components_[i], base_load[i]) for i in range(3)]
        trocas = np.where(aligned != base_lbl)[0]
        sens[r] = (aligned, trocas)
        rows.append(
            {
                "raio_m": int(r),
                "pve_3pcs": round(float(pca.explained_variance_ratio_.sum()), 4),
                "silhueta_k4": round(float(silhouette_score(E, km.labels_)), 4),
                "tucker_pc1": round(tuck[0], 4),
                "tucker_pc2": round(tuck[1], 4),
                "tucker_pc3": round(tuck[2], 4),
                "tucker_medio": round(float(np.mean(tuck)), 4),
                "ari_vs_1000m": round(float(adjusted_rand_score(base_lbl, lbl_r[r])), 4),
                "n_ativos_trocados_vs_1000m": int(len(trocas)),
            }
        )
    df_maup = pd.DataFrame(rows)
    df_maup.to_csv(os.path.join(TAB_DIR, "sensibilidade_raios_maup.csv"), index=False)

    rows = []
    for r in RAIOS:
        if r == BASE_R:
            continue
        aligned, trocas = sens[r]
        for i in trocas:
            rows.append(
                {
                    "raio_m": int(r),
                    "id_ativo": int(gdf["id_ativo"].iloc[i]),
                    "ativo": nomes[i],
                    "cluster_1000m": int(base_lbl[i]),
                    "cluster_no_raio": int(aligned[i]),
                }
            )
    df_sens = pd.DataFrame(rows)
    if len(df_sens):
        resumo = df_sens.groupby(["id_ativo", "ativo"]).agg(
            raios_em_que_troca=("raio_m", lambda s: ",".join(map(str, s))),
            n_raios=("raio_m", "count"),
        ).reset_index().sort_values(["n_raios", "id_ativo"], ascending=[False, True])
        df_sens = df_sens.merge(resumo[["id_ativo", "n_raios"]], on="id_ativo").sort_values(
            ["n_raios", "id_ativo", "raio_m"], ascending=[False, True, True]
        )
    df_sens.to_csv(os.path.join(TAB_DIR, "ativos_sensiveis_ao_raio.csv"), index=False)

    # ------------------------------------------------------------------ V2.2 Moran
    print("-> [V2.2] Moran e Regime A vs B ...")
    coords = gdf.loc[uniq, ["coord_x_utm23s", "coord_y_utm23s"]].values
    dt, sc, pca, km, Z, E = modelos_r[BASE_R]
    mor = []
    for j in range(3):
        o, e, p = moran_knn(E[:, j], coords)
        mor.append({"variavel": f"PC{j + 1}", "tipo": "PC", "I_moran": round(o, 4), "E_I": round(e, 4), "p_perm": round(p, 4)})
    for j, c in enumerate(FEATS):
        o, e, p = moran_knn(Z[:, j], coords)
        mor.append({"variavel": c, "tipo": "feature (transformada+Z)", "I_moran": round(o, 4), "E_I": round(e, 4), "p_perm": round(p, 4)})
    pd.DataFrame(mor).to_csv(os.path.join(TAB_DIR, "moran_autocorrelacao.csv"), index=False)

    # Regime B: grade regular 2 km sobre área urbanizada (pop > 0), mesma regra de avaliar_modelos_cluster
    setores = camadas["setores"]
    urban_union = setores[setores["populacao_total"] > 0].geometry.union_all()
    esp = 2000.0
    minx, miny, maxx, maxy = urban_union.bounds
    pts = [
        Point(x, y)
        for x in np.arange(minx + esp / 2, maxx, esp)
        for y in np.arange(miny + esp / 2, maxy, esp)
        if urban_union.contains(Point(x, y))
    ]
    gdf_grid = gpd.GeoDataFrame(
        {"id_ativo": range(1, len(pts) + 1), "area_declarada_m2": 0.0, "r_offset_m": 0.0},
        geometry=pts,
        crs=TARGET_CRS,
    )
    print(f"   Grade: {len(gdf_grid)} pontos")
    f_grid = calcular_features_bacias(gdf_grid, camadas, walk_dist=BASE_R)
    f_grid = f_grid.dropna(subset=FEATS)
    modelo_b = ajustar_pipeline(f_grid[FEATS].values)
    E_b, lbl_b_raw = projetar(modelo_b, feats_r[BASE_R][FEATS].values)
    lbl_b = alinhar(base_lbl, lbl_b_raw)
    load_b = modelo_b[2].components_
    tuck_b = [tucker(load_b[i], base_load[i]) for i in range(3)]
    d2_b = ((modelo_b[0].transform(feats_r[BASE_R][FEATS].values)))  # placeholder para manter transformação
    df_reg = pd.DataFrame(
        {
            "id_ativo": gdf["id_ativo"].values,
            "ativo": nomes,
            "cluster_regime_A_carteira": base_lbl,
            "cluster_regime_B_grade_sp": lbl_b,
            "muda_de_cluster": (base_lbl != lbl_b).astype(int),
            "pc1_A": E_r[BASE_R][:, 0].round(4),
            "pc1_B": E_b[:, 0].round(4),
            "pc2_A": E_r[BASE_R][:, 1].round(4),
            "pc2_B": E_b[:, 1].round(4),
        }
    )
    df_reg.to_csv(os.path.join(TAB_DIR, "treino_cidade_vs_carteira.csv"), index=False)
    ari_ab = float(adjusted_rand_score(base_lbl, lbl_b))
    pd.DataFrame(
        [
            {
                "n_grade": len(f_grid),
                "pve_3pcs_regime_B": round(float(modelo_b[2].explained_variance_ratio_.sum()), 4),
                "tucker_pc1": round(tuck_b[0], 4),
                "tucker_pc2": round(tuck_b[1], 4),
                "tucker_pc3": round(tuck_b[2], 4),
                "ari_A_vs_B": round(ari_ab, 4),
                "n_ativos_trocados": int(df_reg["muda_de_cluster"].sum()),
            }
        ]
    ).to_csv(os.path.join(TAB_DIR, "treino_cidade_vs_carteira_resumo.csv"), index=False)

    # ------------------------------------------------------------------ V2.3 Polígono real
    print("-> [V2.3] Polígono real vs círculo ...")
    parques = gpd.read_file("data/equipamentos_cultura/parques_unidades_conservacao/GEOSAMPA_cadparcs_parque_unidade_conservacao.shp").to_crs(TARGET_CRS)
    parques["_n"] = parques["nm_area"].map(norm_txt)
    nomes_norm = parques["_n"].tolist()
    sel_idx, sel_poly, sel_nome = [], [], []
    for i, nome in enumerate(nomes):
        if not str(gdf["Parceria"].iloc[i]).lower().__contains__("parque") and "ibirapuera" not in nome.lower() and "praça" not in nome.lower():
            continue
        n = norm_txt(nome)
        m = difflib.get_close_matches(n, nomes_norm, n=1, cutoff=0.80)
        if m:
            polys = parques[parques["_n"] == m[0]].geometry
            sel_idx.append(i)
            sel_poly.append(polys.union_all())
            sel_nome.append((nome, parques.loc[polys.index[0], "nm_area"]))
    for i, nome in enumerate(nomes):
        if "ibirapuera" in nome.lower() and i not in sel_idx:
            m = parques[parques["_n"].str.contains("ibirapuera")]
            if len(m):
                sel_idx.append(i)
                sel_poly.append(m.geometry.union_all())
                sel_nome.append((nome, m["nm_area"].iloc[0]))
    # prioriza os maiores (grandes glebas), no máx. 8
    areas = np.array([p.area for p in sel_poly])
    ordem = np.argsort(-areas)[:8]
    sel_idx = [sel_idx[o] for o in ordem]
    sel_poly = [sel_poly[o] for o in ordem]
    sel_nome = [sel_nome[o] for o in ordem]

    sub = gdf.iloc[sel_idx].copy().reset_index(drop=True)
    sub["id_ativo"] = range(1, len(sub) + 1)
    f_circ = calcular_features_bacias(sub, camadas, walk_dist=BASE_R)
    sub_p = sub.copy()
    sub_p["geometry_fisica"] = sel_poly
    f_poly = calcular_features_bacias(sub_p, camadas, walk_dist=BASE_R)
    rows = []
    for j, (nm, nm_pol) in enumerate(sel_nome):
        for c in FEATS:
            vc, vp = float(f_circ[c].iloc[j]), float(f_poly[c].iloc[j])
            rows.append(
                {
                    "ativo": nm,
                    "poligono_cadparcs": nm_pol,
                    "area_declarada_m2": float(sub["area_declarada_m2"].iloc[j]),
                    "area_poligono_m2": round(sel_poly[j].area, 1),
                    "variavel": c,
                    "circulo": vc,
                    "poligono_real": vp,
                    "desvio_pct": round(100 * (vp - vc) / vc, 2) if vc != 0 else np.nan,
                }
            )
    df_pol = pd.DataFrame(rows)
    df_pol.to_csv(os.path.join(TAB_DIR, "poligono_real_vs_circulo.csv"), index=False)

    # ------------------------------------------------------------------ Figura
    fig, ax = plt.subplots(2, 2, figsize=(16, 13))
    a = ax[0, 0]
    a.plot(df_maup["raio_m"], df_maup["ari_vs_1000m"], "o-", label="ARI vs 1.000 m")
    a.plot(df_maup["raio_m"], df_maup["tucker_medio"], "s-", label="Tucker médio (PC1-3)")
    a.plot(df_maup["raio_m"], df_maup["silhueta_k4"], "^-", label="Silhueta K=4")
    a.plot(df_maup["raio_m"], df_maup["pve_3pcs"], "d-", label="PVE 3 PCs")
    a.set_xlabel("Raio da bacia (m)")
    a.set_title("Estabilidade por raio (MAUP)")
    a.legend()
    a.grid(alpha=0.3)
    b = ax[0, 1]
    b.bar([str(int(r)) for r in RAIOS], [len(sens[r][1]) for r in RAIOS], color="#377eb8")
    b.set_title("Ativos que trocam de cluster vs 1.000 m")
    b.set_xlabel("Raio (m)")
    cores = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]
    gx, gy = gdf["coord_x_utm23s"].values, gdf["coord_y_utm23s"].values
    for k_, (lab, ttl) in enumerate([(base_lbl, "Regime A — treino na carteira (105 pts)"), (lbl_b, f"Regime B — treino na grade SP ({len(f_grid)} pts)")]):
        m = ax[1, k_]
        for pol in getattr(urban_union, "geoms", [urban_union]):
            xs, ys = pol.exterior.xy
            m.plot(xs, ys, color="#bbbbbb", lw=0.6)
        m.scatter(gx, gy, c=[cores[int(v)] for v in lab], s=45, edgecolor="k", linewidth=0.5)
        m.set_title(ttl)
        m.set_aspect("equal")
        m.set_axis_off()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "comparativo_raios_e_regimes.png"), dpi=150)
    plt.close()

    print("\n=== MAUP ===")
    print(df_maup.to_string(index=False))
    print("\n=== Moran ===")
    print(pd.DataFrame(mor).to_string(index=False))
    print(f"\n=== Regime A vs B === ARI={ari_ab:.4f} | trocados={int(df_reg['muda_de_cluster'].sum())} | tucker={np.round(tuck_b, 3)} | grade={len(f_grid)}")
    print("\n=== Polígono real (desvio % médio por variável) ===")
    print(df_pol.groupby("variavel")["desvio_pct"].agg(["mean", lambda s: s.abs().max()]).round(2))
    print("ativos controle:", [n[0] for n in sel_nome])
    print("sensíveis:\n", df_sens.drop_duplicates("id_ativo")[["id_ativo", "ativo", "n_raios"]].to_string(index=False) if len(df_sens) else "nenhum")


if __name__ == "__main__":
    main()
