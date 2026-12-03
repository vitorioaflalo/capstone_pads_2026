# -*- coding: utf-8 -*-
"""
Fase V6.1 — Paridade numérica entre `extrair_features_ponto()` e o batch `features_carteira_spp.parquet`.

Outputs em `validacoes/v6_paridade_e_testes/tabelas/`:
- paridade_ponto_unico_vs_batch.csv (10 ativos de amostra, linha a linha)
- paridade_batch_refatorado_vs_parquet.csv (resumo: batch refatorado vs parquet vigente, 106 ativos)
"""

import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.features.calcular_bacias_spp import (  # noqa: E402
    calcular_features_bacias,
    carregar_camadas,
    carregar_carteira_spp,
    extrair_features_ponto,
)

OUT = "validacoes/v6_paridade_e_testes/tabelas"
SAMPLE_IDS = [1, 4, 20, 28, 31, 54, 64, 84, 95, 106]  # inclui área zero (84), Tendal (28), terminais, parques, grandes glebas
TOL = 1e-4


def latlon_do_excel(caminho="data/parcerias_lat_long.xlsx"):
    df = pd.read_excel(caminho)
    out = []
    for v in df["geometry"]:
        m = re.search(r"POINT\s*\(\s*([-\d\.]+)\s+([-\d\.]+)\s*\)", str(v))
        out.append((float(m.group(1)), float(m.group(2))))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    parquet = pd.read_parquet("artifacts/spatial/features_carteira_spp.parquet")
    camadas = carregar_camadas()
    gdf = carregar_carteira_spp()

    # 1) Batch refatorado vs parquet vigente
    batch = calcular_features_bacias(gdf, camadas)
    comuns = [c for c in batch.columns if c in parquet.columns and c != "id_ativo" and pd.api.types.is_numeric_dtype(batch[c])]
    b = batch.set_index("id_ativo")[comuns]
    p = parquet.set_index("id_ativo").loc[b.index, comuns]
    diff = (b.astype(float) - p.astype(float)).abs()
    resumo = pd.DataFrame({"coluna": comuns, "max_abs_diff": diff.max().values, "n_ativos_acima_tol": (diff > TOL).sum().values})
    resumo.to_csv(os.path.join(OUT, "paridade_batch_refatorado_vs_parquet.csv"), index=False)
    print(f"Batch refatorado vs parquet: max diff global = {diff.max().max():.3e} em {len(comuns)} colunas")

    # 2) Ponto único vs batch (parquet) — 10 ativos
    ll = latlon_do_excel()
    rows = []
    for aid in SAMPLE_IDS:
        lat, lon = ll[aid - 1]
        area = float(parquet.loc[parquet["id_ativo"] == aid, "area_declarada_m2"].iloc[0])
        s = extrair_features_ponto(lat, lon, area, camadas)
        ref = parquet[parquet["id_ativo"] == aid].iloc[0]
        for c in comuns:
            rows.append(
                {
                    "id_ativo": aid,
                    "ativo": ref["ppp"],
                    "coluna": c,
                    "ponto_unico": float(s[c]),
                    "batch": float(ref[c]),
                    "abs_diff": abs(float(s[c]) - float(ref[c])),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "paridade_ponto_unico_vs_batch.csv"), index=False)
    print(f"Ponto único vs batch: erro máximo = {df['abs_diff'].max():.3e} (tolerância {TOL})")
    assert df["abs_diff"].max() < TOL, "Paridade violada"
    print("[OK] Paridade < 1e-4 em 10 ativos.")


if __name__ == "__main__":
    main()
