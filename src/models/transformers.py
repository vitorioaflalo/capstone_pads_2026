# -*- coding: utf-8 -*-
"""
Transformadores e utilitários estatísticos reutilizáveis (Treino e Inferência / Streamlit).

Mantido em módulo importável dedicado (`src.models.transformers`) para garantir
serialização e desserialização determinística via `joblib` no Produto 2 (Streamlit).
"""

import numpy as np
from scipy import stats
from scipy.spatial.distance import mahalanobis
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import NearestNeighbors


class DomainTransform(BaseEstimator, TransformerMixin):
    """
    Transformação determinística e monotônica por domínio urbano:
    - Variáveis multiplicativas / cauda longa positiva: log1p(clip >= 0)
      (v2 / Fase V3: `densidade_pontos_onibus_km2` foi REMOVIDA de LOG1P_COLS e permanece
       linear; o log1p a sobre-transformava, levando o skew de +0,16 para -0,96)
    - Variáveis de distância ou proporções [0, 1] com zeros: sqrt(clip >= 0)
    - Variáveis aproximadamente simétricas: identidade

    Substitui PowerTransformer(Yeo-Johnson) livre para evitar estimação de lambdas
    negativos extremos (ex.: lambda = -3.78), que causavam saturação assintótica
    ao extrapolar novos terrenos fora da amostra de treino.
    """

    LOG1P_COLS = frozenset(
        {
            "renda_media_15min",
            "densidade_equip_cultura_km2",
            "valor_m2_terreno_iptu_15min",
        }
    )
    SQRT_COLS = frozenset(
        {
            "dist_estacao_alta_cap_m",
            "prop_quadras_comerciais_15min",
            "prop_area_con_comercial_iptu_15min",
            "prop_pop_alta_vulnerabilidade_15min",
            "prop_pop_vuln_media_alta_15min",
        }
    )

    def __init__(self, feature_names):
        self.feature_names = list(feature_names)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float).copy()
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        for j, col in enumerate(self.feature_names):
            if col in self.LOG1P_COLS:
                X_arr[:, j] = np.log1p(np.clip(X_arr[:, j], 0.0, None))
            elif col in self.SQRT_COLS:
                X_arr[:, j] = np.sqrt(np.clip(X_arr[:, j], 0.0, None))
        return X_arr


class OutOfDistributionDetector:
    """
    Detector multivariado de extrapolação (Out-of-Distribution) baseado na
    Distância de Mahalanobis Quadrática (D_M^2) no espaço padronizado/transformado.
    Permite alertar o analista no Produto 2 (Streamlit) quando um novo terreno
    cai fora do domínio estatístico da carteira de treinamento.
    """

    def __init__(self, alpha_warn: float = 0.01, alpha_alert: float = 0.001):
        self.alpha_warn = alpha_warn
        self.alpha_alert = alpha_alert
        self.mean_ = None
        self.inv_cov_ = None
        self.df_ = None
        self.crit_warn_ = None
        self.crit_alert_ = None

    def fit(self, X):
        X_arr = np.asarray(X, dtype=float)
        self.df_ = X_arr.shape[1]
        self.mean_ = np.mean(X_arr, axis=0)
        cov = np.cov(X_arr, rowvar=False)
        self.inv_cov_ = np.linalg.pinv(cov)
        self.crit_warn_ = float(stats.chi2.ppf(1.0 - self.alpha_warn, df=self.df_))
        self.crit_alert_ = float(stats.chi2.ppf(1.0 - self.alpha_alert, df=self.df_))
        return self

    def score_mahalanobis_sq(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        return np.array(
            [mahalanobis(row, self.mean_, self.inv_cov_) ** 2 for row in X_arr],
            dtype=float,
        )

    def predict_status(self, X):
        d2 = self.score_mahalanobis_sq(X)
        p_vals = 1.0 - stats.chi2.cdf(d2, df=self.df_)
        statuses = []
        for val in d2:
            if val >= self.crit_alert_:
                statuses.append("FORA_DO_DOMINIO")
            elif val >= self.crit_warn_:
                statuses.append("LIMITE_ESTATISTICO")
            else:
                statuses.append("DENTRO_DO_DOMINIO")
        return d2, p_vals, statuses


def calcular_hopkins_corrigido(X, n_iter: int = 100, seed: int = 42):
    """
    Calcula a Estatística de Hopkins com a formulação formal de potência d
    (Cross & Jain, 1982; Wright, 2022):
        H = sum(u_i^d) / (sum(u_i^d) + sum(w_i^d))

    Deve ser aplicada preferencialmente no espaço ortogonal do PCA (ex.: PC1..PC3)
    para evitar inflação artificial por amostragem em hipercubo de variáveis correlacionadas.
    """
    rng = np.random.default_rng(seed)
    X_arr = np.asarray(X, dtype=float)
    n, d = X_arr.shape
    m = max(1, int(0.2 * n))
    nbrs = NearestNeighbors(n_neighbors=2).fit(X_arr)
    mins, maxs = X_arr.min(axis=0), X_arr.max(axis=0)

    h_list = []
    for _ in range(n_iter):
        U = rng.uniform(mins, maxs, size=(m, d))
        u_dists, _ = nbrs.kneighbors(U, n_neighbors=1)
        u_d = u_dists[:, 0] ** d

        rand_idx = rng.choice(n, size=m, replace=False)
        w_dists, _ = nbrs.kneighbors(X_arr[rand_idx], n_neighbors=2)
        w_d = w_dists[:, 1] ** d

        denom = np.sum(u_d) + np.sum(w_d)
        h_list.append(float(np.sum(u_d) / denom) if denom > 0 else 0.5)

    return float(np.mean(h_list)), float(np.std(h_list))
