# -*- coding: utf-8 -*-
"""
Testes automatizados de integridade espacial e engenharia de features (P4.2).
Compatível com `python -m unittest discover -s tests -v` e `pytest`.
"""

import os
import unittest
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, Polygon

import re

from src.etl.load_spatial import filtrar_operando
from src.features.calcular_bacias_spp import (
    TARGET_CRS,
    carregar_camadas,
    deduplicar_pontos_espaciais,
    extrair_features_ponto,
)
from src.features.spatial_aggregation import compute_commercial_ratio

PARQUET_PATH = "artifacts/spatial/features_carteira_spp.parquet"
GEOJSON_PATH = "artifacts/spatial/bacias_carteira_spp.geojson"


class TestSpatialPipeline(unittest.TestCase):
    def test_artefatos_espaciais_existem(self):
        self.assertTrue(os.path.exists(PARQUET_PATH), f"Ausente: {PARQUET_PATH}")
        self.assertTrue(os.path.exists(GEOJSON_PATH), f"Ausente: {GEOJSON_PATH}")

    def test_crs_e_completude_bacias(self):
        gdf = gpd.read_file(GEOJSON_PATH)
        self.assertEqual(len(gdf), 106)
        self.assertIsNotNone(gdf.crs)
        self.assertEqual(gdf.crs.to_string(), TARGET_CRS)
        self.assertTrue(gdf.geometry.notna().all())
        self.assertTrue(gdf.geometry.is_valid.all())

    def test_consistencia_areas_e_denominadores(self):
        df = pd.read_parquet(PARQUET_PATH)
        self.assertEqual(len(df), 106)
        # Área coberta em SP nunca excede área geométrica da bacia (tolerância numérica)
        self.assertTrue((df["area_coberta_sp_km2"] <= df["area_bacia_km2"] + 1e-2).all())
        self.assertTrue((df["area_outer_coberta_sp_km2"] <= df["area_outer_km2"] + 1e-2).all())
        self.assertTrue((df["area_outer_coberta_sp_km2"] >= df["area_coberta_sp_km2"] - 1e-2).all())

        cols_pos = [
            "densidade_demografica_hab_km2",
            "renda_media_15min",
            "dist_estacao_alta_cap_m",
            "densidade_pontos_onibus_km2",
            "densidade_equip_cultura_km2",
            "prop_quadras_comerciais_15min",
            "prop_area_con_comercial_iptu_15min",
            "valor_m2_terreno_iptu_15min",
            "prop_pop_alta_vulnerabilidade_15min",
        ]
        for col in cols_pos:
            self.assertIn(col, df.columns)
            self.assertTrue(df[col].notna().all(), f"NaN encontrado em {col}")
            self.assertTrue(np.isfinite(df[col]).all(), f"Valor não finito em {col}")
            self.assertTrue((df[col] >= 0).all(), f"Valor negativo em {col}")

    def test_proporcoes_no_intervalo_unitario(self):
        df = pd.read_parquet(PARQUET_PATH)
        for col in [
            "prop_quadras_comerciais_15min",
            "prop_area_con_comercial_iptu_15min",
            "prop_pop_alta_vulnerabilidade_15min",
            "prop_pop_vuln_media_alta_15min",
        ]:
            self.assertTrue((df[col] >= 0.0).all() and (df[col] <= 1.0).all(), f"Fora de [0,1]: {col}")

    def test_neutralizacao_endogeneidade_terminais(self):
        df = pd.read_parquet(PARQUET_PATH)
        is_term = df["Parceria"].str.contains("Terminal", case=False, na=False)
        diff_entorno = abs(
            df.loc[is_term, "densidade_pontos_onibus_km2"].mean()
            - df.loc[~is_term, "densidade_pontos_onibus_km2"].mean()
        )
        # Após deduplicação <35m e anel estrito, diferença média deve ser < 1.5 paradas/km²
        self.assertLess(diff_entorno, 1.5)

    def test_deduplicacao_pontos_espaciais(self):
        pts = gpd.GeoDataFrame(
            geometry=[Point(0, 0), Point(10, 0), Point(0, 10), Point(200, 0)],
            crs=TARGET_CRS,
        )
        dedup = deduplicar_pontos_espaciais(pts, raio_m=35.0)
        self.assertEqual(len(dedup), 2)

    def test_compute_commercial_ratio_overlay_por_area(self):
        q_com = Polygon([(0, 0), (30, 0), (30, 10), (0, 10)])
        q_res = Polygon([(30, 0), (40, 0), (40, 10), (30, 10)])
        quadras = gpd.GeoDataFrame(
            {"tx_uso_h_p": ["Comércio e Serviço Horizontal", "Residencial Horizontal"]},
            geometry=[q_com, q_res],
            crs=TARGET_CRS,
        )
        terr = gpd.GeoDataFrame(
            geometry=[Polygon([(0, 0), (40, 0), (40, 10), (0, 10)])],
            crs=TARGET_CRS,
        )
        ratio = compute_commercial_ratio(quadras, terr)
        self.assertAlmostEqual(ratio.iloc[0], 0.75, places=4)


class TestParidadePontoUnico(unittest.TestCase):
    """`extrair_features_ponto` deve reproduzir o batch da carteira com erro < 1e-4."""

    AMOSTRA_IDS = [4, 20, 28, 84, 95, 106]  # gleba grande, Tendal, área zero, terminal...

    @classmethod
    def setUpClass(cls):
        cls.camadas = carregar_camadas()
        cls.batch = pd.read_parquet(PARQUET_PATH)
        xl = pd.read_excel("data/parcerias_lat_long.xlsx")
        cls.latlon = []
        for v in xl["geometry"]:
            m = re.search(r"POINT\s*\(\s*([-\d\.]+)\s+([-\d\.]+)\s*\)", str(v))
            cls.latlon.append((float(m.group(1)), float(m.group(2))))

    def test_paridade_exata_com_batch(self):
        for aid in self.AMOSTRA_IDS:
            lat, lon = self.latlon[aid - 1]
            ref = self.batch[self.batch["id_ativo"] == aid].iloc[0]
            s = extrair_features_ponto(lat, lon, float(ref["area_declarada_m2"]), self.camadas)
            for col in s.index:
                if col in self.batch.columns and col != "id_ativo":
                    self.assertAlmostEqual(float(s[col]), float(ref[col]), delta=1e-4, msg=f"id={aid} col={col}")

    def test_filtro_defensivo_operando(self):
        g = gpd.GeoDataFrame(
            {"tx_situaca": ["Operando", "EM OBRAS", "OPERANDO", "Projetada"]},
            geometry=[Point(i, i) for i in range(4)],
            crs=TARGET_CRS,
        )
        self.assertEqual(len(filtrar_operando(g)), 2)
        g2 = g.drop(columns="tx_situaca")
        self.assertEqual(len(filtrar_operando(g2)), 4)


if __name__ == "__main__":
    unittest.main()
