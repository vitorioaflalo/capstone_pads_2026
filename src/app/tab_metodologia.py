# -*- coding: utf-8 -*-
"""
Aba 3 — Metodologia (Apresentação Executiva Interativa + Guia do Produto).

Projetada para apresentar o projeto diretamente dentro do Streamlit, com foco
no problema de negócio, no produto entregue e no valor prático para a São Paulo
Parcerias, mantendo o detalhamento técnico acessível sob demanda.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.app.data_loader import (
    CLUSTER_COLORS_K4,
    CLUSTER_ORDER_K4,
    SPP_BLUE,
    SPP_BLUE_SOFT,
    SPP_ORANGE,
    SPP_ORANGE_SOFT,
    formatar_valor,
    get_carteira_completa,
)
from src.app.pdf_export import markdown_file_to_pdf_bytes

SLIDES = [
    ("1 · Contexto e Problema", "Contextualização e Problema"),
    ("2 · Produto", "O Que Esta Aplicação Entrega"),
    ("3 · Como Funciona", "Do Endereço ao Perfil Territorial"),
    ("4 · 4 Perfis", "Resultados e Validação"),
    ("5 · Valor SPP", "Aplicações no Dia a Dia"),
    ("6 · Futuro", "Uso Responsável e Próximos Passos"),
]
SLIDE_LABELS = [s[0] for s in SLIDES]

PERFIL_RESUMO_EXECUTIVO = {
    "Centro Comercial": (
        "Coração comercial e cultural da cidade, com altíssimo acesso a metrô e trem "
        "e maior valor do solo."
    ),
    "Regiões de Alta Renda": (
        "Bairros consolidados de maior poder aquisitivo, baixíssima vulnerabilidade "
        "e forte histórico de concessões."
    ),
    "Periferias Densas": (
        "Regiões muito populosas, fortemente apoiadas em ônibus, mais distantes "
        "dos trilhos e com predomínio de PPPs."
    ),
    "Extremos do Município": (
        "Áreas mais afastadas, menor densidade, maior vulnerabilidade social e "
        "maior dependência de contraprestação pública."
    ),
}


def _header_capitulo(kicker: str, titulo: str, subtitulo: str = "") -> None:
    sub_html = f'<div class="pres-subtitle">{subtitulo}</div>' if subtitulo else ""
    st.markdown(
        f"""
        <div class="pres-kicker">{kicker}</div>
        <div class="pres-title">{titulo}</div>
        {sub_html}
        """,
        unsafe_allow_html=True,
    )


def _kpi_card_html(valor: str, label: str, sub: str, cor_borda: str = SPP_ORANGE) -> str:
    return (
        f'<div class="pres-kpi-box" style="border-top-color:{cor_borda}; height:100%; '
        f'display:flex; flex-direction:column; justify-content:flex-start;">'
        f'<div class="pres-kpi-num">{valor}</div>'
        f'<div class="pres-kpi-label">{label}</div>'
        f'<div class="pres-kpi-sub">{sub}</div>'
        f'</div>'
    )


def _chart_amplitude_tipologias(df: pd.DataFrame) -> go.Figure:
    """Gráfico de amplitude (mínimo → máximo) da renda média do entorno por tipologia."""
    ordem_tip = [
        "Parque",
        "Terminal de Ônibus",
        "Cemitério",
        "CEU",
        "Cultural / Outros",
        "Mercado Municipal",
    ]
    presentes = [t for t in ordem_tip if t in set(df["tipologia"].unique())]
    resumo = (
        df[df["tipologia"].isin(presentes)]
        .groupby("tipologia", as_index=False)
        .agg(
            n=("id_ativo", "count"),
            r_min=("renda_media_15min", "min"),
            r_max=("renda_media_15min", "max"),
            r_med=("renda_media_15min", "median"),
        )
    )
    resumo["ordem"] = resumo["tipologia"].map({t: i for i, t in enumerate(presentes)})
    resumo = resumo.sort_values("ordem", ascending=False)

    fig = go.Figure()

    # Linhas conectando mínimo e máximo de cada tipologia
    for _, row in resumo.iterrows():
        label_y = f"{row['tipologia']} ({int(row['n'])})"
        razao = row["r_max"] / row["r_min"] if row["r_min"] > 0 else 1.0
        fig.add_trace(
            go.Scatter(
                x=[row["r_min"], row["r_max"]],
                y=[label_y, label_y],
                mode="lines",
                line=dict(color="#CBD5E1", width=5),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        # Rótulo da amplitude à direita
        fig.add_annotation(
            x=row["r_max"],
            y=label_y,
            text=f"  {razao:.1f}×",
            xanchor="left",
            showarrow=False,
            font=dict(size=12, color=SPP_ORANGE, family="Fira Sans"),
        )

    # Pontos individuais de cada ativo (para dar vida ao gráfico no hover)
    map_label = {r["tipologia"]: f"{r['tipologia']} ({int(r['n'])})" for _, r in resumo.iterrows()}
    df_pts = df[df["tipologia"].isin(presentes)].copy()
    df_pts["label_y"] = df_pts["tipologia"].map(map_label)
    fig.add_trace(
        go.Scatter(
            x=df_pts["renda_media_15min"],
            y=df_pts["label_y"],
            mode="markers",
            name="Ativos da carteira",
            marker=dict(size=8, color=SPP_BLUE, opacity=0.45, line=dict(color="#FFFFFF", width=0.8)),
            customdata=df_pts[["ppp", "nome_k4", "ppp_modali"]].values,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Renda média (15 min): R$ %{x:,.0f}<br>"
                "Perfil: %{customdata[1]}<br>"
                "Modalidade: %{customdata[2]}<extra></extra>"
            ),
        )
    )

    # Extremos destacados (mínimo azul / máximo laranja)
    y_labels = [f"{r['tipologia']} ({int(r['n'])})" for _, r in resumo.iterrows()]
    fig.add_trace(
        go.Scatter(
            x=resumo["r_min"],
            y=y_labels,
            mode="markers",
            name="Entorno de menor renda",
            marker=dict(size=12, color=SPP_BLUE, line=dict(color="#FFFFFF", width=1.8)),
            hovertemplate="Menor renda no grupo: <b>R$ %{x:,.0f}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=resumo["r_max"],
            y=y_labels,
            mode="markers",
            name="Entorno de maior renda",
            marker=dict(size=12, color=SPP_ORANGE, line=dict(color="#FFFFFF", width=1.8)),
            hovertemplate="Maior renda no grupo: <b>R$ %{x:,.0f}</b><extra></extra>",
        )
    )

    max_x = float(resumo["r_max"].max()) * 1.15
    fig.update_layout(
        height=315,
        margin=dict(l=10, r=35, t=28, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Fira Sans, sans-serif", size=12.5, color="#1E293B"),
        xaxis=dict(
            title="Renda média domiciliar no entorno de 15 min a pé (R$)",
            tickprefix="R$ ",
            separatethousands=True,
            range=[0, max_x],
            gridcolor="#E2E8F0",
            zeroline=False,
        ),
        yaxis=dict(title="", showgrid=False),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11.5),
        ),
    )
    return fig


def _chart_iptu_por_perfil(df: pd.DataFrame) -> go.Figure:
    """Barras de Valor Venal m² (IPTU 2026) por perfil territorial — validação externa."""
    res = (
        df.groupby("nome_k4", as_index=False)["valor_m2_terreno_iptu_15min"]
        .mean()
        .set_index("nome_k4")
        .reindex(CLUSTER_ORDER_K4)
        .reset_index()
    )
    cores = [CLUSTER_COLORS_K4[c] for c in res["nome_k4"]]
    labels_x = [
        "Centro<br>Comercial",
        "Regiões de<br>Alta Renda",
        "Periferias<br>Densas",
        "Extremos do<br>Município",
    ]
    textos = [formatar_valor(v, "brl_m2") for v in res["valor_m2_terreno_iptu_15min"]]

    fig = go.Figure(
        go.Bar(
            x=labels_x,
            y=res["valor_m2_terreno_iptu_15min"],
            marker_color=cores,
            text=textos,
            textposition="outside",
            textfont=dict(size=12, color="#0F172A", family="Fira Sans"),
            hovertemplate="<b>%{x}</b><br>Valor médio IPTU 2026: R$ %{y:,.0f}/m²<extra></extra>",
        )
    )
    fig.update_layout(
        height=275,
        margin=dict(l=10, r=10, t=30, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Fira Sans, sans-serif", size=12, color="#1E293B"),
        yaxis=dict(
            title="Valor venal médio (R$/m²)",
            tickprefix="R$ ",
            range=[0, float(res["valor_m2_terreno_iptu_15min"].max()) * 1.22],
            gridcolor="#E2E8F0",
        ),
        xaxis=dict(title="", showgrid=False),
        showlegend=False,
    )
    return fig


def _chart_modalidade_por_perfil(df: pd.DataFrame) -> go.Figure:
    """Barras horizontais 100% empilhadas de Modalidade Contratual por Perfil (validação externa)."""
    def _grupo_mod(m: str) -> str:
        s = str(m or "")
        if "Concessão" in s:
            return "Concessão Comum"
        if "PPP" in s or "MROSC" in s:
            return "PPP / MROSC"
        return "TPU"

    tmp = df.copy()
    tmp["mod_grupo"] = tmp["ppp_modali"].apply(_grupo_mod)

    ordem_rev = list(reversed(CLUSTER_ORDER_K4))
    ct = (
        pd.crosstab(tmp["nome_k4"], tmp["mod_grupo"], normalize="index")
        .reindex(ordem_rev)
        .fillna(0.0)
        * 100.0
    )

    series_cfg = [
        ("Concessão Comum", SPP_BLUE),
        ("PPP / MROSC", SPP_ORANGE),
        ("TPU", "#94A3B8"),
    ]
    fig = go.Figure()
    for nome_mod, cor in series_cfg:
        vals = ct[nome_mod] if nome_mod in ct.columns else pd.Series(0.0, index=ct.index)
        fig.add_trace(
            go.Bar(
                y=ct.index,
                x=vals,
                name=nome_mod,
                orientation="h",
                marker_color=cor,
                text=[f"{v:.0f}%" if v >= 12 else "" for v in vals],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#FFFFFF", size=12, family="Fira Sans"),
                hovertemplate=f"<b>%{{y}}</b><br>{nome_mod}: %{{x:.1f}}%<extra></extra>",
            )
        )

    fig.update_layout(
        barmode="stack",
        height=285,
        margin=dict(l=10, r=28, t=34, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Fira Sans, sans-serif", size=12, color="#1E293B"),
        xaxis=dict(
            title="% dos ativos",
            range=[0, 102],
            tickvals=[0, 25, 50, 75, 100],
            ticksuffix="%",
            gridcolor="#E2E8F0",
        ),
        yaxis=dict(title="", showgrid=False),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11.5),
        ),
    )
    return fig


# ── Renderização de cada Capítulo da Apresentação ─────────────────────────────


def _slide_1_problema(df: pd.DataFrame) -> None:
    _header_capitulo(
        "01 · Contextualização e Problema",
        "Equipamentos do mesmo tipo vivem em cidades diferentes",
    )
    st.markdown(
        """
        <ul class="pres-subtitle" style="margin-top:-0.4rem; padding-left:1.25rem; line-height:1.55;">
            <li style="margin-bottom:0.35rem;">
                A São Paulo Parcerias S.A. (SPP) é uma sociedade de economia mista vinculada à Secretaria
                de Governo Municipal, responsável por estruturar e implementar concessões, PPPs e outras
                parcerias público-privadas para viabilizar políticas públicas na cidade.
            </li>
            <li>
                Na carteira gerida pela companhia, olhar apenas para o tipo de equipamento (parque,
                terminal, cemitério ou CEU) esconde enormes diferenças no entorno, que afetam diretamente
                demanda, potencial de receita e desenho contratual.
            </li>
        </ul>
        """,
        unsafe_allow_html=True,
    )

    kpis_html = "".join(
        [
            _kpi_card_html(f"{len(df)}", "Ativos mapeados", f"{df['Parceria'].nunique()} parcerias na carteira SPP", SPP_ORANGE),
            _kpi_card_html("4 bases", "Fontes públicas oficiais", "Censo 2022, IPVS, IPTU 2026 e GeoSampa", SPP_BLUE),
            _kpi_card_html("15 min", "Entorno caminhável (1 km)", "Raio padronizado ao redor de cada ativo", SPP_ORANGE),
            _kpi_card_html("4 perfis", "Leitura objetiva + Simulador", "Classificação da carteira e de novos terrenos", SPP_BLUE),
        ]
    )
    st.markdown(
        f'<div style="display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:12px; align-items:stretch;">'
        f'{kpis_html}</div>',
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown(
        '<div class="spp-section-label-blue">Variação da renda média no entorno dentro da mesma tipologia</div>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(_chart_amplitude_tipologias(df), width="stretch", config={"displayModeBar": False})

    st.markdown(
        """
        <div class="pres-callout">
            Por que este produto existe: Auxílio no diagnóstico territorial do entorno dos equipamentos
            geridos pela SPP e na consecução de novos projetos públicos.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    with st.expander("Sobre a São Paulo Parcerias S.A.", expanded=False):
        st.markdown(
            """
            A SP Parcerias S.A. (CNPJ 11.702.587/0001-05) é uma sociedade de economia mista integrante da
            Administração Pública Indireta do Município de São Paulo, vinculada à Secretaria de Governo
            Municipal (SGM). Sua equipe multidisciplinar reúne advogados, arquitetos, engenheiros, cientistas
            políticos, economistas, contadores, gestores e administradores públicos.

            Missão: "Apoiar a viabilização de políticas públicas por meio de parcerias e inovação em
            contratações, com foco em soluções eficazes e no interesse público".

            Visão: "Ser referência nacional na estruturação de projetos e no apoio à gestão de parcerias,
            com atuação inovadora, produção de inteligência e disseminação de boas práticas."

            Valores: Ética, integridade e transparência; Foco em pessoas; Excelência técnica aliada à inovação
            e ao aprendizado contínuo; Compromisso com o interesse público; Promoção de inclusão social,
            desenvolvimento econômico e sustentabilidade.

            Competências e atribuições definidas por lei (Leis Municipais nº 14.517/2007 e nº 16.665/2017):
            - I - viabilizar e garantir a implementação do Programa Municipal de Parcerias Público-Privadas e do Plano Municipal de Desestatização (PMD);
            - II - gerir os ativos a ela transferidos pelo Município ou adquiridos a qualquer título;
            - III - atuar em outras atividades relacionadas ao Programa Municipal de PPPs e ao PMD;
            - IV - estruturar projetos de infraestrutura, concessões, PPPs, desestatização e outros projetos de interesse público, fornecendo subsídios técnicos e auxiliando na implementação;
            - V - auxiliar o Poder Executivo na promoção do desenvolvimento econômico e social da Cidade de São Paulo e na mobilização de ativos do Município;
            - VI - auxiliar órgãos e entidades da Administração Pública de outros entes federativos e particulares na formulação e implementação de projetos de infraestrutura, concessões, PPPs e parcerias em geral;
            - VII - atuar em outras atividades relacionadas com as finalidades previstas acima.
            """
        )


def _slide_2_produto(df: pd.DataFrame) -> None:
    _header_capitulo(
        "02 · O Produto",
        "Uma ferramenta única com duas frentes complementares",
        (
            "Tudo o que construímos está pronto para uso direto neste aplicativo, unindo "
            "o diagnóstico da carteira atual e a avaliação sob demanda de novos terrenos."
        ),
    )

    st.markdown(
        f"""
        <div style="display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:16px; align-items:stretch;">
            <div class="pres-product-card" style="border-top:5px solid {SPP_BLUE};">
                <div class="pres-badge" style="background:{SPP_BLUE_SOFT}; color:{SPP_BLUE};">
                    Aba 1 · Mapa da Carteira
                </div>
                <div style="font-size:1.22rem; font-weight:800; color:{SPP_BLUE}; margin-bottom:0.35rem;">
                    Diagnóstico interativo do portfólio SPP
                </div>
                <div style="font-size:0.93rem; color:#475569; line-height:1.45;">
                    Organiza os {len(df)} ativos em 4 perfis territoriais
                    claros e comparáveis no mapa de São Paulo.
                </div>
                <ul class="pres-list">
                    <li>Filtros combinados: perfil territorial, tipologia, parceria, equipamento e modalidade contratual.</li>
                    <li>Visualização espacial: mapa vetorial ou satélite, com opção de ligar as bacias de 15 min a pé.</li>
                    <li>Comparativos instantâneos: renda, vulnerabilidade, valor do solo (IPTU 2026) e acesso a trilhos.</li>
                    <li>Exportação pronta: baixe a tabela filtrada ou o resumo por perfil em CSV.</li>
                </ul>
            </div>
            <div class="pres-product-card" style="border-top:5px solid {SPP_ORANGE};">
                <div class="pres-badge" style="background:{SPP_ORANGE_SOFT}; color:{SPP_ORANGE};">
                    Aba 2 · Simulador de Terreno
                </div>
                <div style="font-size:1.22rem; font-weight:800; color:{SPP_ORANGE}; margin-bottom:0.35rem;">
                    Avaliação instantânea de novos projetos
                </div>
                <div style="font-size:0.93rem; color:#475569; line-height:1.45;">
                    Permite clicar em qualquer ponto da cidade (e informar a área do terreno) para enquadrá-lo
                    na mesma régua da carteira.
                </div>
                <ul class="pres-list">
                    <li>Revela em qual dos 4 perfis o novo terreno se encaixa.</li>
                    <li>3 pares reais mais parecidos: aponta projetos existentes da SPP com entorno semelhante como referência.</li>
                    <li>Diagnóstico do entorno: compara os indicadores do terreno com a média da carteira e do seu perfil.</li>
                    <li>Alertas automáticos: avisa quando o terreno foge do padrão histórico ou encosta na divisa municipal.</li>
                </ul>
            </div>
        </div>
        <div style="display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:12px; align-items:stretch; margin-top:8px;">
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:11px; padding:0.8rem 1rem;">
                <div style="font-size:0.88rem; font-weight:700; color:{SPP_BLUE};">Mesma régua do início ao fim</div>
                <div style="font-size:0.84rem; color:#475569; margin-top:0.2rem; line-height:1.4;">
                    A carteira e o simulador usam exatamente as mesmas bases e critérios, garantindo comparabilidade real.
                </div>
            </div>
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:11px; padding:0.8rem 1rem;">
                <div style="font-size:0.88rem; font-weight:700; color:{SPP_ORANGE};">Facilidade de acesso e interpretação</div>
                <div style="font-size:0.84rem; color:#475569; margin-top:0.2rem; line-height:1.4;">
                    Linguagem clara, leitura visual e navegação direta, sem depender de planilhas ou código para usar.
                </div>
            </div>
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:11px; padding:0.8rem 1rem;">
                <div style="font-size:0.88rem; font-weight:700; color:{SPP_BLUE};">Aberto e auditável</div>
                <div style="font-size:0.84rem; color:#475569; margin-top:0.2rem; line-height:1.4;">
                    Baseado 100% em dados públicos oficiais, com relatórios completos exportáveis em PDF e CSV.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _slide_3_como_funciona(df: pd.DataFrame) -> None:
    _header_capitulo(
        "03 · Como Funciona",
        "Do endereço ao perfil territorial em quatro etapas",
        (
            "Em quatro passos automáticos, o produto transforma um endereço e a área do terreno "
            "em um diagnóstico territorial comparável com toda a carteira da SPP."
        ),
    )

    etapas = [
        (
            "01",
            "Recorte de 15 min a pé",
            "Medimos o entorno de 1 km ao redor do ativo. Em parques e grandes terrenos, o cálculo parte da borda (anel), sem contar o miolo vazio.",
            SPP_ORANGE,
        ),
        (
            "02",
            "4 Bases Públicas",
            "Integramos Censo 2022, IPVS/SEADE, IPTU 2026 (3,92M imóveis) e GeoSampa em 7 indicadores de entorno.",
            SPP_BLUE,
        ),
        (
            "03",
            "4 Perfis Objetivos",
            "Um modelo estatístico agrupa os ativos por semelhança real de vizinhança, sem divisões manuais ou subjetivas.",
            SPP_ORANGE,
        ),
        (
            "04",
            "Simulação + Alerta",
            "Novos terrenos entram na mesma régua, recebem seus 3 pares mais parecidos e disparam alerta se fugirem do padrão.",
            SPP_BLUE,
        ),
    ]
    etapas_html = "".join(
        f'<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-top:4px solid {cor}; '
        f'border-radius:12px; padding:0.95rem 1rem; height:100%; '
        f'display:flex; flex-direction:column; justify-content:flex-start;">'
        f'<div style="font-size:0.74rem; font-weight:700; color:{cor}; text-transform:uppercase; letter-spacing:0.06em;">Passo {num}</div>'
        f'<div style="font-size:1.0rem; font-weight:700; color:#0F172A; margin:0.22rem 0 0.35rem 0;">{tit}</div>'
        f'<div style="font-size:0.86rem; color:#475569; line-height:1.45;">{desc}</div>'
        f'</div>'
        for num, tit, desc, cor in etapas
    )
    st.markdown(
        f'<div style="display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:12px; align-items:stretch;">'
        f'{etapas_html}</div>',
        unsafe_allow_html=True,
    )

    st.write("")
    c_pilares, c_gleba = st.columns([1.12, 1.0], gap="large")

    with c_pilares:
        st.markdown(
            '<div class="spp-section-label-blue">O que o produto mede em cada terreno (4 pilares · 7 indicadores)</div>',
            unsafe_allow_html=True,
        )
        pilares = [
            ("Demografia", "Quantas pessoas moram por km² no entorno (Censo IBGE 2022).", SPP_BLUE),
            ("Socioeconomia", "Renda média domiciliar e proporção de moradores em alta vulnerabilidade (IPVS/SEADE).", SPP_ORANGE),
            ("Mobilidade", "Distância até metrô ou trem operando e oferta de pontos de ônibus no entorno (sem dupla contagem em terminais).", SPP_BLUE),
            ("Comércio e Cultura", "Presença de área construída comercial (IPTU 2026) e equipamentos culturais (GeoSampa).", SPP_ORANGE),
        ]
        for tit, txt, cor in pilares:
            st.markdown(
                f"""
                <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-left:4px solid {cor};
                            border-radius:9px; padding:0.68rem 0.9rem; margin-bottom:0.55rem;">
                    <span style="font-size:0.9rem; font-weight:700; color:#0F172A;">{tit}:</span>
                    <span style="font-size:0.88rem; color:#475569;"> {txt}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown(
            """
            <div class="pres-callout-orange" style="margin-top:0.5rem; padding:0.75rem 1rem; font-size:0.88rem;">
                Separação entre criação e validação: o valor do m² no IPTU e o tipo de contrato
                (Concessão, PPP ou MROSC) não entram na formação dos perfis; eles são analisados
                depois para checar se os grupos fazem sentido econômico e contratual na prática.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_gleba:
        st.markdown(
            '<div class="spp-section-label-blue">Observação: grandes terrenos</div>',
            unsafe_allow_html=True,
        )
        img_gleba = Path("grandes_glebas.jpeg")
        if img_gleba.exists():
            st.image(str(img_gleba), width="stretch")
            st.caption(
                "Em grandes terrenos, o entorno de 1 km é medido a partir da borda "
                "do imóvel, garantindo leitura fiel da vizinhança real."
            )
        else:
            st.info(
                "Em grandes terrenos, a bacia de 1 km é projetada em anel "
                "a partir da borda do ativo, excluindo o interior desabitado."
            )

    with st.expander("Detalhamento Técnico", expanded=False):
        st.markdown(
            """
            - Padronização dos indicadores: os 7 indicadores têm escalas e distribuições muito diferentes (de R$ de renda a metros até o metrô). Aplicamos ajustes de escala para suavizar extremos e colocamos tudo na mesma régua estatística (média zero e mesmo peso), garantindo que nenhuma variável domine o cálculo apenas pela sua unidade de medida.
            - Controle de redundância e duplicatas: mantivemos apenas variáveis complementares entre si (sem duplicar informações como renda e valor do m² no treino) e ajustamos o modelo nas localizações únicas da carteira para não dar peso dobrado a um mesmo endereço.
            - Tratamento de vieses espaciais: paradas de ônibus muito próximas entre si (como baias dentro de terminais) são consolidadas, e terrenos na divisa municipal têm suas densidades calculadas apenas sobre a área dentro de São Paulo.
            - Agrupamento, comparação e segurança: os 7 indicadores são sintetizados em 3 eixos principais (que preservam mais de 80% da informação original), onde formamos os 4 perfis, buscamos os 3 ativos mais parecidos e verificamos se um novo terreno foge do padrão conhecido da carteira. Os testes completos de estabilidade estão disponíveis em Docs (PDF) no topo desta aba.
            """
        )


def _slide_4_perfis(df: pd.DataFrame) -> None:
    _header_capitulo(
        "04 · Os 4 Perfis e Validação",
        "Quatro realidades urbanas confirmadas pelo mercado e pelos contratos",
        (
            "Os 4 perfis foram formados apenas com base nas características urbanas do entorno "
            "(demografia, renda, vulnerabilidade, mobilidade, comércio e cultura)."
        ),
    )

    # 4 cards com métricas ao vivo da carteira em CSS Grid (altura 100% uniforme)
    cards_perfis = []
    for nome in CLUSTER_ORDER_K4:
        sub = df[df["nome_k4"] == nome]
        cor = CLUSTER_COLORS_K4[nome]
        renda_str = formatar_valor(sub["renda_media_15min"].mean(), "brl")
        vuln_str = formatar_valor(sub["prop_pop_alta_vulnerabilidade_15min"].mean(), "pct1")
        trilho_str = formatar_valor(sub["dist_estacao_alta_cap_m"].mean(), "meters")
        com_str = formatar_valor(sub["prop_area_con_comercial_iptu_15min"].mean(), "pct1")

        cards_perfis.append(
            f'<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-top:5px solid {cor}; '
            f'border-radius:12px; padding:0.9rem 0.95rem; height:100%; '
            f'display:flex; flex-direction:column; justify-content:space-between;">'
            f'<div>'
            f'<div style="display:flex; justify-content:space-between; align-items:baseline; gap:6px;">'
            f'<div style="font-size:0.95rem; font-weight:800; color:{cor}; line-height:1.2;">{nome}</div>'
            f'<div style="font-size:0.76rem; font-weight:700; color:#64748B; white-space:nowrap;">{len(sub)} ativos</div>'
            f'</div>'
            f'<div style="font-size:0.81rem; color:#475569; line-height:1.4; margin:0.42rem 0 0.65rem 0;">'
            f'{PERFIL_RESUMO_EXECUTIVO[nome]}'
            f'</div>'
            f'</div>'
            f'<div style="border-top:1px solid #F1F5F9; padding-top:0.5rem; font-size:0.79rem; color:#1E293B; line-height:1.55;">'
            f'Renda: {renda_str} &nbsp;·&nbsp; Vuln.: {vuln_str}<br>'
            f'Comércio: {com_str} &nbsp;·&nbsp; Trilhos: {trilho_str}'
            f'</div>'
            f'</div>'
        )
    st.markdown(
        f'<div style="display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:12px; align-items:stretch;">'
        f'{"".join(cards_perfis)}</div>',
        unsafe_allow_html=True,
    )

    st.write("")
    g1, g2 = st.columns(2, gap="large")
    with g1:
        st.markdown(
            '<div class="spp-section-label-blue">Valor do Solo (IPTU 2026) por perfil territorial</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(_chart_iptu_por_perfil(df), width="stretch", config={"displayModeBar": False})
    with g2:
        st.markdown(
            '<div class="spp-section-label-blue">Modalidade Contratual por perfil territorial</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(_chart_modalidade_por_perfil(df), width="stretch", config={"displayModeBar": False})

    st.markdown(
        """
        <div class="pres-callout" style="margin-top:0.25rem;">
            Interpretação: em Regiões de Alta Renda, 60% dos ativos
            são Concessões Comuns. Já em Periferias Densas e Extremos do Município,
            mais de 73% dos ativos dependem de PPP ou MROSC, mostrando que os perfis capturam
            dinâmicas econômicas reais da cidade.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _slide_5_valor_spp(df: pd.DataFrame) -> None:
    _header_capitulo(
        "05 · Valor na Prática",
        "Como o produto apoia decisões no dia a dia da São Paulo Parcerias",
    )

    casos = [
        (
            "01 · Triagem inicial de novos terrenos",
            "Enquadramento",
            (
                "A equipe simula um novo endereço no mapa e já entende o perfil socioeconômico do entorno, "
                "antecipando potencial de receita acessória ou necessidade de contraprestação pública."
            ),
            SPP_ORANGE,
        ),
        (
            "02 · Benchmarking com projetos reais",
            "Os 3 pares mais semelhantes da SPP",
            (
                "O simulador traz automaticamente os 3 ativos existentes na carteira com entorno mais parecido, "
                "acelerando comparações de premissas e contratos."
            ),
            SPP_BLUE,
        ),
        (
            "03 · Desenho de lotes equilibrados",
            "Subsídio cruzado com base em dados",
            (
                "Ao estruturar concessões em lote (como parques, terminais ou cemitérios), os perfis ajudam "
                "a combinar ativos de alto potencial econômico com ativos em áreas mais vulneráveis."
            ),
            SPP_BLUE,
        ),
        (
            "04 · Visão estratégica do portfólio",
            "Onde estamos e onde podemos atuar",
            (
                "No Mapa da Carteira, gestores visualizam rapidamente concentrações regionais, cobertura por "
                "modalidade e oportunidades para expandir parcerias em regiões menos atendidas."
            ),
            SPP_ORANGE,
        ),
    ]

    casos_html = "".join(
        f'<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-left:5px solid {cor}; '
        f'border-radius:12px; padding:1.05rem 1.2rem; height:100%; '
        f'display:flex; flex-direction:column; justify-content:flex-start;">'
        f'<div style="font-size:0.76rem; font-weight:700; color:{cor}; text-transform:uppercase; letter-spacing:0.05em;">{tag}</div>'
        f'<div style="font-size:1.08rem; font-weight:800; color:#0F172A; margin:0.2rem 0 0.38rem 0;">{tit}</div>'
        f'<div style="font-size:0.90rem; color:#475569; line-height:1.5;">{texto}</div>'
        f'</div>'
        for tag, tit, texto, cor in casos
    )
    st.markdown(
        f'<div style="display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:14px; align-items:stretch;">'
        f'{casos_html}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="pres-callout-orange" style="margin-top:0.35rem;">
            Roteiro rápido para ver ao vivo nas outras abas:<br>
            • Na aba Mapa da Carteira, filtre por Parques ou Terminais de Ônibus para ver como a mesma tipologia se espalha pelos 4 perfis.<br>
            • Na aba Simulador de Terreno, clique livremente no mapa para ver a classificação e os 3 pares reais em tempo real.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _slide_6_cuidados_futuro(df: pd.DataFrame) -> None:
    _header_capitulo(
        "06 · Cuidados e Próximos Passos",
        "Uso responsável hoje e caminhos para evoluir o produto",
    )

    c_lim, c_next = st.columns([1.15, 1.0], gap="large")

    with c_lim:
        st.markdown(
            '<div class="spp-section-label-blue">Cuidados no uso (e como o produto já ajuda)</div>',
            unsafe_allow_html=True,
        )
        cuidados = [
            (
                "Entorno não define o contrato sozinho",
                "Os perfis retratam apenas a vizinhança. A escolha do modelo contratual deve sempre combinar esse diagnóstico com tipologia, porte físico e estudo de viabilidade (EVTEA).",
            ),
            (
                "Perfis calibrados na carteira SPP",
                "A régua compara novos terrenos com o histórico dos 106 ativos da SPP. Quando um local foge muito desse padrão, o Simulador dispara um alerta automático de atipicidade.",
            ),
            (
                "Raio linear vs. barreiras da cidade",
                "A distância de 1 km em linha reta não desvia de rios, rodovias ou linhas férreas. Para grandes terrenos, o produto já utiliza medição em anel a partir da borda.",
            ),
            (
                "Moradores vs. público circulante",
                "O Censo mede apenas moradores (população noturna), sem contar quem circula de dia para trabalhar ou estudar. A área comercial do IPTU e a oferta de transporte dão sinais indiretos desses polos de movimento, mas não substituem dados diretos de fluxo diurno.",
            ),
        ]
        for tit, desc in cuidados:
            st.markdown(
                f"""
                <div style="background:#FFF6EB; border:1px solid #FCD9B6; border-left:4px solid {SPP_ORANGE};
                            border-radius:10px; padding:0.78rem 0.95rem; margin-bottom:0.62rem;">
                    <div style="font-size:0.92rem; font-weight:700; color:#9A3412; margin-bottom:0.2rem;">
                        {tit}
                    </div>
                    <div style="font-size:0.85rem; color:#7C2D12; line-height:1.45;">
                        {desc}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with c_next:
        st.markdown(
            '<div class="spp-section-label-blue">Próximos passos</div>',
            unsafe_allow_html=True,
        )
        passos = [
            (
                "1 · Caminhada real na malha viária",
                "Trocar o raio em linha reta por áreas de caminhada reais, considerando ruas, travessias, rios e barreiras físicas.",
            ),
            (
                "2 · Fluxo diurno e mobilidade real",
                "Incorporar dados da Pesquisa Origem-Destino (OD) e bilhetagem para medir com ainda mais precisão a população flutuante.",
            ),
            (
                "3 · Publicação interna e ciclo anual",
                "Hospedar a ferramenta no ambiente interno da SPP com atualização anual automática do IPTU e de novos ativos da carteira.",
            ),
        ]
        for tit, desc in passos:
            st.markdown(
                f"""
                <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-left:4px solid {SPP_BLUE};
                            border-radius:10px; padding:0.82rem 0.98rem; margin-bottom:0.65rem;">
                    <div style="font-size:0.94rem; font-weight:700; color:{SPP_BLUE}; margin-bottom:0.2rem;">
                        {tit}
                    </div>
                    <div style="font-size:0.86rem; color:#475569; line-height:1.45;">
                        {desc}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
            <div style="background:linear-gradient(135deg, {SPP_BLUE} 0%, #003A50 100%);
                        color:#FFFFFF; border-radius:12px; padding:1.05rem 1.2rem; margin-top:0.35rem;">
                <div style="font-size:0.74rem; font-weight:700; letter-spacing:0.08em;
                            text-transform:uppercase; color:#FCD9B6;">
                    Capstone Insper · São Paulo Parcerias
                </div>
                <div style="font-size:1.18rem; font-weight:800; margin:0.25rem 0 0.25rem 0;">
                    Obrigado! Vamos explorar o produto ao vivo?
                </div>
                <div style="font-size:0.86rem; color:rgba(255,255,255,0.88); line-height:1.45;">
                    Vitório Aflalo · 2026 &nbsp;|&nbsp; Use as abas Mapa da Carteira e
                    Simulador de Terreno acima para navegar nos dados.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


SLIDE_RENDERERS = [
    _slide_1_problema,
    _slide_2_produto,
    _slide_3_como_funciona,
    _slide_4_perfis,
    _slide_5_valor_spp,
    _slide_6_cuidados_futuro,
]


# ── Controle da Apresentação (isolado em @st.fragment para navegação rápida) ──


def _init_pres_state() -> None:
    st.session_state.setdefault("pres_slide_idx", 0)
    st.session_state.setdefault("pres_nav_pill", SLIDE_LABELS[0])
    st.session_state.setdefault("pres_modo", "Por etapa")


def _ir_para_slide(idx: int) -> None:
    idx_clamped = max(0, min(len(SLIDES) - 1, idx))
    st.session_state["pres_slide_idx"] = idx_clamped
    st.session_state["pres_nav_pill"] = SLIDE_LABELS[idx_clamped]


def _sync_from_pill() -> None:
    val = st.session_state.get("pres_nav_pill")
    if val in SLIDE_LABELS:
        st.session_state["pres_slide_idx"] = SLIDE_LABELS.index(val)
    else:
        # Impede desmarcar o capítulo ativo ao clicar duas vezes no mesmo botão
        st.session_state["pres_nav_pill"] = SLIDE_LABELS[st.session_state["pres_slide_idx"]]


def _render_popover_documentacao() -> None:
    with st.popover("Docs (PDF)", width="stretch"):
        st.caption(
            "Para quem quiser consultar o detalhamento técnico completo, tabelas e validações estatísticas:"
        )
        pdf_met = markdown_file_to_pdf_bytes("README.md", "Metodologia Completa (README)")
        if pdf_met:
            st.download_button(
                label="Baixar Metodologia Completa (PDF)",
                data=pdf_met,
                file_name="Metodologia_Caracterizacao_Territorial_SPP.pdf",
                mime="application/pdf",
                width="stretch",
            )
        pdf_out = markdown_file_to_pdf_bytes("OUTPUTS.md", "Catálogo de Outputs e Validações")
        if pdf_out:
            st.download_button(
                label="Baixar Catálogo de Outputs (PDF)",
                data=pdf_out,
                file_name="Outputs_Caracterizacao_Territorial_SPP.pdf",
                mime="application/pdf",
                width="stretch",
            )


@st.fragment
def _render_apresentacao_fragment(df: pd.DataFrame) -> None:
    _init_pres_state()

    # ── Barra superior: modo de visualização + acesso discreto aos PDFs ───────
    top_l, top_m, top_r = st.columns([2.0, 1.5, 0.9], gap="small", vertical_alignment="center")
    with top_l:
        st.markdown(
            '<div class="spp-section-label" style="margin:0;">Apresentação do Produto e Metodologia</div>',
            unsafe_allow_html=True,
        )
    with top_m:
        modo = st.segmented_control(
            "Modo de leitura",
            options=["Por etapa", "Página única"],
            default="Por etapa",
            key="pres_modo",
            label_visibility="collapsed",
            width="stretch",
        )
        if modo is None:
            modo = "Por etapa"
    with top_r:
        _render_popover_documentacao()

    if modo == "Página única":
        for idx, render_fn in enumerate(SLIDE_RENDERERS):
            with st.container(border=True):
                render_fn(df)
            if idx < len(SLIDE_RENDERERS) - 1:
                st.write("")
        return

    # ── Modo Apresentação (passo a passo) ─────────────────────────────────────
    idx = int(st.session_state["pres_slide_idx"])
    # Garante sincronia do pill ao voltar do modo "Página única"
    if st.session_state.get("pres_nav_pill") != SLIDE_LABELS[idx]:
        st.session_state["pres_nav_pill"] = SLIDE_LABELS[idx]

    st.segmented_control(
        "Capítulos da apresentação",
        options=SLIDE_LABELS,
        key="pres_nav_pill",
        on_change=_sync_from_pill,
        label_visibility="collapsed",
        width="stretch",
    )

    pct_progresso = int(((idx + 1) / len(SLIDES)) * 100)
    st.markdown(
        f'<div class="pres-progress-track">'
        f'<div class="pres-progress-fill" style="width:{pct_progresso}%;"></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Palco principal do capítulo atual
    with st.container(border=True):
        SLIDE_RENDERERS[idx](df)

    # Barra inferior de navegação (Anterior · Contador · Próximo)
    nav_l, nav_c, nav_r = st.columns([1.0, 2.2, 1.0], gap="medium", vertical_alignment="center")
    with nav_l:
        st.button(
            "← Anterior",
            on_click=_ir_para_slide,
            args=(idx - 1,),
            disabled=(idx == 0),
            width="stretch",
            key="pres_btn_prev",
        )
    with nav_c:
        prox_titulo = SLIDES[idx + 1][1] if idx < len(SLIDES) - 1 else "Demonstração nas Abas 1 e 2"
        st.markdown(
            f"""
            <div style="text-align:center; font-size:0.86rem; color:#64748B;">
                <strong style="color:{SPP_BLUE};">Etapa {idx + 1} de {len(SLIDES)}</strong>
                &nbsp;·&nbsp; A seguir: <em>{prox_titulo}</em>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with nav_r:
        st.button(
            "Próximo →" if idx < len(SLIDES) - 1 else "Voltar ao início ↺",
            type="primary",
            on_click=_ir_para_slide,
            args=(idx + 1 if idx < len(SLIDES) - 1 else 0,),
            width="stretch",
            key="pres_btn_next",
        )


def render_tab_metodologia() -> None:
    df, _ = get_carteira_completa()
    _render_apresentacao_fragment(df)
