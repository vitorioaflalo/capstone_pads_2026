# -*- coding: utf-8 -*-
"""
Treino e batismo semântico CENTRALIZADOS (V6.2) — fonte única para notebooks, gráficos e `model_bundle.pkl`.

Decisões vencedoras aplicadas (resumos V3–V5):
- V3: `DomainTransform v2` (ônibus linear) + `StandardScaler`
- V4: PCA com 3 componentes (PVE 81,0%; 4 PCs dão partição idêntica)
- V5: K-Means K=4 (K=5 mantido como cenário secundário), GMM parcimonioso `tied` K=4 (menor BIC em K=4),
      K-Medoids (PAM, euclidiana) K=4 para ativos-âncora. DBSCAN/HDBSCAN descartados.

CLI: python -m src.models.clustering   (gera artifacts/models/model_bundle.pkl)
"""

import os

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.transformers import DomainTransform, OutOfDistributionDetector

BUNDLE_PATH = "artifacts/models/model_bundle.pkl"
BUNDLE_VERSION = "2.0.0"
FEATURE_COLS = [
    "densidade_demografica_hab_km2",
    "renda_media_15min",
    "prop_pop_alta_vulnerabilidade_15min",
    "dist_estacao_alta_cap_m",
    "densidade_pontos_onibus_km2",
    "prop_area_con_comercial_iptu_15min",
    "densidade_equip_cultura_km2",
]
N_PCS = 3
K_FINAL = 4
GMM_COVARIANCE = "tied"
SEED = 42
_COLS_NOMEACAO = ["prop_area_con_comercial_iptu_15min", "renda_media_15min", "dist_estacao_alta_cap_m"]


def mascara_coordenadas_unicas(df: pd.DataFrame) -> pd.Series:
    """True na primeira ocorrência de cada coordenada (105 únicas; evita peso duplo, ex.: Tendal da Lapa)."""
    return ~df.duplicated(subset=["coord_x_utm23s", "coord_y_utm23s"], keep="first")


def nomear_clusters(df: pd.DataFrame, labels, k: int) -> dict:
    """Batismo semântico determinístico (K=4 ou K=5) a partir das médias brutas por cluster."""
    d = df[_COLS_NOMEACAO].copy()
    d["_c"] = np.asarray(labels)
    m = d.groupby("_c")[_COLS_NOMEACAO].mean()
    c_com = m["prop_area_con_comercial_iptu_15min"].idxmax()
    c_ext = m["dist_estacao_alta_cap_m"].idxmax()
    rem = [c for c in range(k) if c not in (c_com, c_ext)]
    if k == 4:
        c_nob = m.loc[rem, "renda_media_15min"].idxmax()
        c_per = [c for c in rem if c != c_nob][0]
        return {
            c_com: "Centralidade Comercial e Conectividade",
            c_nob: "Polos Consolidados de Alta Renda",
            c_per: "Periferias Urbanas Densas",
            c_ext: "Extremos Desconectados e Mananciais",
        }
    if k == 5:
        r = m.loc[rem].sort_values("renda_media_15min", ascending=False).index.tolist()
        return {
            c_com: "Centralidade Comercial e Conectividade",
            r[0]: "Polos de Altíssima Renda",
            r[1]: "Bairros de Classe Média Consolidada",
            r[2]: "Periferias Urbanas Densas",
            c_ext: "Extremos Desconectados e Mananciais",
        }
    raise ValueError("Batismo semântico definido apenas para K=4 e K=5.")


def treinar_gmm_parcimonioso(X_fit: np.ndarray, k: int = K_FINAL, covariance_type: str = GMM_COVARIANCE):
    return GaussianMixture(
        n_components=k, covariance_type=covariance_type, n_init=30, random_state=SEED
    ).fit(X_fit)


def pam_kmedoids(X: np.ndarray, k: int, metric: str = "euclidean", max_iter: int = 100):
    """PAM determinístico (n pequeno). Retorna (labels, índices dos medoides, custo)."""
    D = cdist(X, X, metric="cityblock" if metric == "l1" else "euclidean")
    n = len(X)
    medoids = [int(np.argmin(D.sum(axis=1)))]
    for _ in range(1, k):
        medoids.append(int(np.argmax(D[:, medoids].min(axis=1))))
    medoids = np.array(medoids, dtype=int)
    for _ in range(max_iter):
        labels = np.argmin(D[:, medoids], axis=1)
        new = medoids.copy()
        for c in range(k):
            idx = np.where(labels == c)[0]
            if len(idx):
                new[c] = idx[int(np.argmin(D[np.ix_(idx, idx)].sum(axis=1)))]
        if np.array_equal(new, medoids):
            break
        medoids = new
    labels = np.argmin(D[:, medoids], axis=1)
    return labels, medoids, float(np.sum(D[np.arange(n), medoids[labels]]))


def treinar_modelos(df: pd.DataFrame) -> dict:
    """Treina o pipeline completo sobre as coordenadas únicas e prediz os 106 ativos."""
    mask = mascara_coordenadas_unicas(df).values
    X_raw = df[FEATURE_COLS].values

    pipe = Pipeline([("dom", DomainTransform(FEATURE_COLS)), ("sc", StandardScaler())])
    Z_fit = pipe.fit_transform(X_raw[mask])
    Z_all = pipe.transform(X_raw)
    ood = OutOfDistributionDetector(alpha_warn=0.01, alpha_alert=0.001).fit(Z_fit)
    pca = PCA(n_components=N_PCS, random_state=SEED).fit(Z_fit)
    E_fit, E_all = pca.transform(Z_fit), pca.transform(Z_all)

    km4 = KMeans(n_clusters=4, init="k-means++", n_init=50, random_state=SEED).fit(E_fit)
    km5 = KMeans(n_clusters=5, init="k-means++", n_init=50, random_state=SEED).fit(E_fit)
    gmm = treinar_gmm_parcimonioso(E_fit)
    _, med_idx_fit, _ = pam_kmedoids(E_fit, K_FINAL, "euclidean")
    med_idx_all = np.where(mask)[0][med_idx_fit]

    return dict(
        mask=mask, pipe=pipe, ood=ood, pca=pca, km4=km4, km5=km5, gmm=gmm,
        Z_all=Z_all, E_all=E_all, E_fit=E_fit, medoid_idx=med_idx_all,
    )


def construir_bundle(df: pd.DataFrame, caminho: str = BUNDLE_PATH) -> dict:
    """Empacota tudo o que o Streamlit precisa para inferir um terreno simulado."""
    m = treinar_modelos(df)
    lbl4 = m["km4"].predict(m["E_all"])
    nomes = nomear_clusters(df, lbl4, 4)

    # Alinha componentes do GMM aos clusters do K-Means (máxima sobreposição)
    gmm_lbl = m["gmm"].predict(m["E_all"])
    cost = -np.array([[np.sum((lbl4 == i) & (gmm_lbl == j)) for j in range(K_FINAL)] for i in range(K_FINAL)])
    r, c = linear_sum_assignment(cost)
    gmm_order = np.zeros(K_FINAL, dtype=int)
    gmm_order[r] = c  # gmm_order[cluster_kmeans] = componente GMM

    d2, pv, st = m["ood"].predict_status(m["Z_all"])
    ref = df[["id_ativo", "ppp", "Parceria", "ppp_modali", "coord_x_utm23s", "coord_y_utm23s"]].copy()
    ref["cluster_k4"] = lbl4
    ref["nome_k4"] = ref["cluster_k4"].map(nomes)
    ref["is_unico"] = m["mask"]
    ref["ood_d2"], ref["ood_status"] = d2, st
    for i in range(N_PCS):
        ref[f"pca_dim_{i + 1}"] = m["E_all"][:, i]
    for col in FEATURE_COLS:
        ref[col] = df[col].values

    bundle = {
        "versao": BUNDLE_VERSION,
        "feature_cols": list(FEATURE_COLS),
        "preprocessor": m["pipe"],
        "pca": m["pca"],
        "kmeans": m["km4"],
        "kmeans_k5_secundario": m["km5"],
        "cluster_names": {int(k): v for k, v in nomes.items()},
        "gmm": m["gmm"],
        "gmm_covariance": GMM_COVARIANCE,
        "gmm_order": gmm_order,
        "kmedoids_anchor_idx": m["medoid_idx"],
        "kmedoids_anchors": ref.iloc[m["medoid_idx"]][["id_ativo", "ppp", "cluster_k4"]].to_dict("records"),
        "ood": m["ood"],
        "referencia": ref.reset_index(drop=True),
        "decisoes": {
            "normalizacao": "DomainTransform v2 + StandardScaler (V3)",
            "n_pcs": N_PCS,
            "k": K_FINAL,
            "gmm": f"{GMM_COVARIANCE} K=4 (V5)",
            "kmedoids": "PAM euclidiana K=4 (V5)",
        },
    }
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    joblib.dump(bundle, caminho)
    return bundle


if __name__ == "__main__":
    df_in = pd.read_parquet("artifacts/spatial/features_carteira_spp.parquet")
    b = construir_bundle(df_in)
    print(f"[OK] {BUNDLE_PATH} v{b['versao']} | clusters: {b['cluster_names']}")
    print("Âncoras K-Medoids:", b["kmedoids_anchors"])
