# -*- coding: utf-8 -*-
"""
Agrega o Cadastro Imobiliário Fiscal de São Paulo (IPTU 2026 — ~3,92 milhões de imóveis)
por Setor-Quadra fiscal (cd_setor_q, 6 dígitos iniciais do Número do Contribuinte),
permitindo cruzamento direto com as quadras fiscais do GeoSampa.

Outputs gerados:
- artifacts/spatial/iptu_2026_por_quadra.parquet
"""

import os
import time
import numpy as np
import pandas as pd

USOS_COMERCIAIS_SERVICOS = {
    "Escritório/consultório em condomínio (unidade autônoma)",
    "Loja",
    "Loja e residência (predominância comercial)",
    "Flat de uso comercial (semelhante a hotel)",
    "Loja em edifício em condomínio (unidade autônoma)",
    "Prédio de escritório ou consultório, não em condomínio, com ou sem lojas",
    "Outras edificações de uso comercial, com utilização múltipla",
    "Oficina",
    "Hotel, pensão ou hospedaria",
    "Outras edificações de uso de serviço, com utilização múltipla",
    "Posto de serviço",
    "Cinema, teatro, casa de diversão, clube ou congênere",
    "Estação radioemissora, de televisão ou empresa jornalística",
    "Prédio de escritório, não em condomínio, de uso misto (apartamentos e escritórios e/ou consultórios) com ou sem loja (predominância comercial)",
    "Não residencial",
}


def agregar_iptu_por_quadra(
    caminho_csv: str = "data/iptu/IPTU_2026.csv",
    caminho_saida: str = "artifacts/spatial/iptu_2026_por_quadra.parquet",
) -> pd.DataFrame:
    t0 = time.time()
    print("=" * 80)
    print("AGREGANDO IPTU 2026 POR SETOR-QUADRA FISCAL (cd_setor_q)")
    print("=" * 80)

    usecols = [
        "NUMERO DO CONTRIBUINTE",
        "FRACAO IDEAL",
        "AREA DO TERRENO",
        "AREA CONSTRUIDA",
        "VALOR DO M2 DO TERRENO",
        "TIPO DE USO DO IMOVEL",
    ]

    acc_frames = []
    chunks = pd.read_csv(
        caminho_csv,
        sep=";",
        encoding="utf-8",
        usecols=usecols,
        chunksize=500_000,
        low_memory=False,
    )

    total_rows = 0
    for idx, ch in enumerate(chunks, start=1):
        total_rows += len(ch)
        ch["cd_setor_q"] = ch["NUMERO DO CONTRIBUINTE"].astype(str).str.slice(0, 6).str.zfill(6)

        frac = pd.to_numeric(ch["FRACAO IDEAL"], errors="coerce").fillna(1.0)
        frac = np.where(frac > 0, frac, 1.0)
        area_ter = pd.to_numeric(ch["AREA DO TERRENO"], errors="coerce").fillna(0.0).clip(lower=0.0)
        area_con = pd.to_numeric(ch["AREA CONSTRUIDA"], errors="coerce").fillna(0.0).clip(lower=0.0)
        val_m2 = pd.to_numeric(ch["VALOR DO M2 DO TERRENO"], errors="coerce").fillna(0.0).clip(lower=0.0)

        area_ter_efet = area_ter * frac
        is_com = ch["TIPO DE USO DO IMOVEL"].isin(USOS_COMERCIAIS_SERVICOS)

        tmp = pd.DataFrame(
            {
                "cd_setor_q": ch["cd_setor_q"],
                "area_ter_efet": area_ter_efet,
                "val_ter_pond": val_m2 * area_ter_efet,
                "area_ter_val_ok": np.where(val_m2 > 0, area_ter_efet, 0.0),
                "area_con_total": area_con,
                "area_con_com": np.where(is_com, area_con, 0.0),
                "qtd_imoveis": 1,
            }
        )
        grp = tmp.groupby("cd_setor_q", as_index=False).sum()
        acc_frames.append(grp)
        print(f"-> Chunk {idx} processado ({total_rows:,} imóveis acumulados)...")

    df_all = pd.concat(acc_frames, ignore_index=True).groupby("cd_setor_q", as_index=False).sum()

    df_all["valor_m2_terreno_iptu"] = (
        df_all["val_ter_pond"] / df_all["area_ter_val_ok"].replace(0, np.nan)
    ).round(2)
    df_all["prop_area_con_comercial_iptu"] = (
        df_all["area_con_com"] / df_all["area_con_total"].replace(0, np.nan)
    ).fillna(0.0).clip(0.0, 1.0).round(4)

    out_cols = [
        "cd_setor_q",
        "qtd_imoveis",
        "area_ter_efet",
        "area_con_total",
        "area_con_com",
        "valor_m2_terreno_iptu",
        "prop_area_con_comercial_iptu",
    ]
    df_out = df_all[out_cols].copy()

    os.makedirs(os.path.dirname(caminho_saida), exist_ok=True)
    df_out.to_parquet(caminho_saida, index=False)

    print(f"[OK] Salvo: {caminho_saida}")
    print(f"     Quadras fiscais agregadas: {len(df_out):,}")
    print(f"     Mediana valor m² terreno: R$ {df_out['valor_m2_terreno_iptu'].median():,.2f}")
    print(f"     Tempo total: {time.time() - t0:.1f}s")
    return df_out


if __name__ == "__main__":
    agregar_iptu_por_quadra()
