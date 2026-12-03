# -*- coding: utf-8 -*-
"""
Testes automatizados do pipeline de Machine Learning (Pré-processamento, PCA, K-Means, GMM e OOD).
Compatível com `python -m unittest discover -s tests -v` e `pytest`.
"""

import os
import unittest
import joblib
import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.models.clustering import (
    BUNDLE_PATH,
    mascara_coordenadas_unicas,
    nomear_clusters,
    pam_kmedoids,
)
from src.models.inference import carregar_bundle, inferir_features
from src.models.transformers import DomainTransform, calcular_hopkins_corrigido

FEATURE_COLS = [
    "densidade_demografica_hab_km2",
    "renda_media_15min",
    "prop_pop_alta_vulnerabilidade_15min",
    "dist_estacao_alta_cap_m",
    "densidade_pontos_onibus_km2",
    "prop_area_con_comercial_iptu_15min",
    "densidade_equip_cultura_km2",
]


class TestMLPipeline(unittest.TestCase):
    def test_modelos_serializados_existem_e_carregam(self):
        for fname in [
            "artifacts/models/preprocessor_pipeline.pkl",
            "artifacts/models/ood_detector.pkl",
            "artifacts/models/pca_preliminar.pkl",
            "artifacts/models/kmeans_k4.pkl",
            "artifacts/models/kmeans_k5.pkl",
            "artifacts/models/gmm_k4.pkl",
        ]:
            self.assertTrue(os.path.exists(fname), f"Modelo ausente: {fname}")
            obj = joblib.load(fname)
            self.assertIsNotNone(obj)

    def test_deduplicacao_espacial_e_vif_controlado(self):
        df = pd.read_parquet("artifacts/spatial/features_preparadas_carteira.parquet")
        pipe = joblib.load("artifacts/models/preprocessor_pipeline.pkl")
        mask_fit = ~df.duplicated(subset=["coord_x_utm23s", "coord_y_utm23s"], keep="first")
        self.assertEqual(int(mask_fit.sum()), 105)
        self.assertEqual(len(df), 106)

        X_tr = pipe.transform(df.loc[mask_fit, FEATURE_COLS].values)
        vifs = [variance_inflation_factor(X_tr, i) for i in range(len(FEATURE_COLS))]
        self.assertLess(max(vifs), 5.0, f"VIF acima de 5.0 detectado: {max(vifs):.2f}")

    def test_sem_saturacao_assintotica_na_extrapolacao(self):
        df = pd.read_parquet("artifacts/spatial/features_preparadas_carteira.parquet")
        pipe = joblib.load("artifacts/models/preprocessor_pipeline.pkl")
        med = df[FEATURE_COLS].median().values

        # Testando prop_area_con_comercial_iptu_15min (índice 5): 0.60 -> 0.95 deve crescer > 1.0 Z
        r1 = med.copy()
        r1[5] = 0.60
        r2 = med.copy()
        r2[5] = 0.95
        z1 = pipe.transform([r1])[0, 5]
        z2 = pipe.transform([r2])[0, 5]
        self.assertGreater(z2 - z1, 1.0, "Saturação assintótica detectada na extrapolação comercial")

        # Testando densidade_equip_cultura_km2 (índice 6): 6.0 -> 20.0 deve crescer > 1.0 Z
        c1 = med.copy()
        c1[6] = 6.0
        c2 = med.copy()
        c2[6] = 20.0
        zc1 = pipe.transform([c1])[0, 6]
        zc2 = pipe.transform([c2])[0, 6]
        self.assertGreater(zc2 - zc1, 1.0, "Saturação assintótica detectada na extrapolação cultural")

    def test_pca_variancia_e_hopkins_corrigido(self):
        df = pd.read_parquet("artifacts/spatial/features_preparadas_carteira.parquet")
        pca = joblib.load("artifacts/models/pca_preliminar.pkl")
        pve3 = pca.explained_variance_ratio_[:3].sum()
        self.assertGreaterEqual(pve3, 0.80, f"PVE em 3 PCs abaixo de 80%: {pve3:.3f}")

        mask_fit = ~df.duplicated(subset=["coord_x_utm23s", "coord_y_utm23s"], keep="first")
        Z3 = df.loc[mask_fit, ["pca_dim_1", "pca_dim_2", "pca_dim_3"]].values
        h_mean, _ = calcular_hopkins_corrigido(Z3, n_iter=50, seed=42)
        self.assertGreater(h_mean, 0.70, f"Hopkins corrigido abaixo de 0.70: {h_mean:.3f}")

    def test_detector_ood_identifica_ponto_extremo(self):
        df = pd.read_parquet("artifacts/spatial/features_preparadas_carteira.parquet")
        pipe = joblib.load("artifacts/models/preprocessor_pipeline.pkl")
        ood = joblib.load("artifacts/models/ood_detector.pkl")

        ponto_tipico = df[FEATURE_COLS].median().values
        ponto_extremo = np.array([100.0, 50000.0, 0.95, 25000.0, 0.1, 0.99, 50.0])

        _, _, status_tip = ood.predict_status(pipe.transform([ponto_tipico]))
        _, _, status_ext = ood.predict_status(pipe.transform([ponto_extremo]))
        self.assertEqual(status_tip[0], "DENTRO_DO_DOMINIO")
        self.assertEqual(status_ext[0], "FORA_DO_DOMINIO")

    def test_produto1_clusterizado_e_probabilidades_gmm(self):
        df_c = pd.read_parquet("artifacts/spatial/features_clusterizadas_spp.parquet")
        self.assertEqual(len(df_c), 106)
        self.assertEqual(df_c["cluster_k4"].nunique(), 4)
        self.assertEqual(df_c["cluster_k5"].nunique(), 5)
        self.assertTrue((df_c["gmm4_prob_max"] > 0.0).all() and (df_c["gmm4_prob_max"] <= 1.0).all())
        # Coordenadas idênticas (Tendal da Lapa Áreas 11 e 12) devem receber o mesmo cluster
        tendal = df_c[df_c["ppp"].str.contains("Tendal da Lapa", case=False, na=False)]
        if len(tendal) >= 2:
            self.assertEqual(tendal["cluster_k4"].nunique(), 1)
            self.assertEqual(tendal["cluster_k5"].nunique(), 1)


class TestDomainTransformV2(unittest.TestCase):
    def test_onibus_fora_de_log1p_e_skew_controlado(self):
        self.assertNotIn("densidade_pontos_onibus_km2", DomainTransform.LOG1P_COLS)
        df = pd.read_parquet("artifacts/spatial/features_carteira_spp.parquet")
        df = df[mascara_coordenadas_unicas(df)]
        Xt = DomainTransform(FEATURE_COLS).transform(df[FEATURE_COLS].values)
        j = FEATURE_COLS.index("densidade_pontos_onibus_km2")
        sk = float(pd.Series(Xt[:, j]).skew())
        self.assertGreaterEqual(sk, -0.3)
        self.assertLessEqual(sk, 0.3)

    def test_transformacao_monotonica_e_nao_negativa(self):
        dt = DomainTransform(FEATURE_COLS)
        a = dt.transform(np.array([[100, 1000, 0.1, 500, 5, 0.2, 1]], dtype=float))
        b = dt.transform(np.array([[200, 2000, 0.2, 900, 10, 0.4, 2]], dtype=float))
        self.assertTrue((b > a).all())

    def test_kmedoids_retorna_ancoras_validas(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(0, 0.1, (20, 3)), rng.normal(5, 0.1, (20, 3))])
        labels, med, _ = pam_kmedoids(X, 2)
        self.assertEqual(len(set(med.tolist())), 2)
        self.assertEqual(len(set(labels[:20])), 1)
        self.assertEqual(len(set(labels[20:])), 1)


class TestModelBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = carregar_bundle(BUNDLE_PATH)
        cls.ref = cls.bundle["referencia"]

    def test_conteudo_do_bundle(self):
        for chave in [
            "feature_cols", "preprocessor", "pca", "kmeans", "gmm", "gmm_order",
            "kmedoids_anchors", "ood", "referencia", "cluster_names",
        ]:
            self.assertIn(chave, self.bundle)
        self.assertEqual(self.bundle["feature_cols"], FEATURE_COLS)
        self.assertEqual(self.bundle["pca"].n_components_, 3)
        self.assertEqual(self.bundle["kmeans"].n_clusters, 4)
        self.assertEqual(self.bundle["gmm"].covariance_type, "tied")
        self.assertEqual(len(self.bundle["kmedoids_anchors"]), 4)
        self.assertEqual(len(self.ref), 106)

    def test_inferencia_ponta_a_ponta_reproduz_carteira(self):
        for i in [0, 20, 63, 94, 105]:
            row = self.ref.iloc[i]
            res = inferir_features(self.bundle, row[FEATURE_COLS])
            self.assertEqual(res["cluster"], int(row["cluster_k4"]))
            self.assertEqual(res["nome_cluster"], row["nome_k4"])
            self.assertAlmostEqual(sum(res["gmm_probabilidades"].values()), 1.0, places=6)
            self.assertEqual(len(res["vizinhos_reais"]), 3)
            self.assertAlmostEqual(res["vizinhos_reais"][0]["distancia_pca"], 0.0, places=3)
            self.assertEqual(res["ood_status"], row["ood_status"])

    def test_inferencia_status_ood_e_vizinhos_ordenados(self):
        extremo = dict(zip(FEATURE_COLS, [100.0, 50000.0, 0.95, 25000.0, 0.1, 0.99, 50.0]))
        res = inferir_features(self.bundle, extremo)
        self.assertEqual(res["ood_status"], "FORA_DO_DOMINIO")
        d = [v["distancia_pca"] for v in res["vizinhos_reais"]]
        self.assertEqual(d, sorted(d))
        self.assertIn(res["cluster"], range(4))

    def test_nomes_semanticos_unicos_e_coerentes_com_bundle(self):
        nomes = nomear_clusters(self.ref, self.ref["cluster_k4"].values, 4)
        self.assertEqual(len(set(nomes.values())), 4)
        self.assertEqual({int(k): v for k, v in nomes.items()}, self.bundle["cluster_names"])


if __name__ == "__main__":
    unittest.main()
