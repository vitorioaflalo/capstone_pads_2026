# -*- coding: utf-8 -*-
"""
Motor de inferência do Produto 2 (Streamlit) sobre `artifacts/models/model_bundle.pkl`.

    bundle = carregar_bundle()
    res = inferir_features(bundle, {coluna: valor, ...})          # a partir das 7 features
    res = inferir_ponto(bundle, lat, lon, area_m2=0.0)            # extrai features + infere
"""

import joblib
import numpy as np
import pandas as pd

from src.models.clustering import BUNDLE_PATH, N_PCS


def carregar_bundle(caminho: str = BUNDLE_PATH) -> dict:
    return joblib.load(caminho)


def inferir_features(bundle: dict, features, top_n: int = 3) -> dict:
    """Cluster K-Means, probabilidades GMM, status OOD e `top_n` ativos reais mais parecidos."""
    cols = bundle["feature_cols"]
    if isinstance(features, dict) or isinstance(features, pd.Series):
        x = np.array([[float(features[c]) for c in cols]])
    else:
        x = np.asarray(features, dtype=float).reshape(1, -1)

    z = bundle["preprocessor"].transform(x)
    e = bundle["pca"].transform(z)
    cl = int(bundle["kmeans"].predict(e)[0])

    gp = bundle["gmm"].predict_proba(e)[0]
    gp_por_cluster = gp[bundle["gmm_order"]]  # alinhado aos rótulos do K-Means
    d2, pv, st = bundle["ood"].predict_status(z)

    ref = bundle["referencia"]
    ref_u = ref[ref["is_unico"]]
    pc_cols = [f"pca_dim_{i + 1}" for i in range(N_PCS)]
    dist = np.linalg.norm(ref_u[pc_cols].values - e[0], axis=1)
    viz = ref_u.iloc[np.argsort(dist)[:top_n]][["id_ativo", "ppp", "Parceria", "nome_k4"]].copy()
    viz["distancia_pca"] = np.sort(dist)[:top_n].round(4)

    return {
        "cluster": cl,
        "nome_cluster": bundle["cluster_names"][cl],
        "gmm_probabilidades": {bundle["cluster_names"][i]: float(p) for i, p in enumerate(gp_por_cluster)},
        "gmm_prob_cluster": float(gp_por_cluster[cl]),
        "gmm_prob_max": float(gp.max()),
        "fronteira": bool(gp.max() < 0.70),
        "pcs": e[0].tolist(),
        "ood_d2": float(d2[0]),
        "ood_p_valor": float(pv[0]),
        "ood_status": st[0],
        "vizinhos_reais": viz.to_dict("records"),
    }


def inferir_ponto(bundle: dict, lat: float, lon: float, area_m2: float = 0.0, camadas=None, top_n: int = 3) -> dict:
    """Extrai as features do terreno via `extrair_features_ponto` e infere."""
    from src.features.calcular_bacias_spp import extrair_features_ponto

    feats = extrair_features_ponto(lat, lon, area_m2, camadas)
    out = inferir_features(bundle, feats[bundle["feature_cols"]], top_n=top_n)
    out["features"] = {c: float(feats[c]) for c in bundle["feature_cols"]}
    return out
