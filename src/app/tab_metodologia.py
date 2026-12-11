# -*- coding: utf-8 -*-
"""Aba 3 — Metodologia e Limitações (Guia Executivo SPP + Exportação PDF)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.app.data_loader import SPP_BLUE, SPP_ORANGE
from src.app.pdf_export import markdown_file_to_pdf_bytes


def _step_card(num: str, titulo: str, texto: str, accent: str) -> None:
    st.markdown(
        f"""
        <div style="background:#FFFFFF; border:1px solid #E5E7EB; border-top:4px solid {accent};
                    border-radius:12px; padding:0.95rem 1rem; height:100%;">
            <div style="font-size:0.74rem; font-weight:700; color:{accent}; text-transform:uppercase;
                        letter-spacing:0.05em;">
                Etapa {num}
            </div>
            <div style="font-size:1.0rem; font-weight:700; color:#111827; margin:0.2rem 0 0.35rem 0;">
                {titulo}
            </div>
            <div style="font-size:0.86rem; color:#4B5563; line-height:1.45;">
                {texto}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _limit_card(titulo: str, texto: str) -> None:
    st.markdown(
        f"""
        <div style="background:#FFF6EB; border:1px solid #FCD9B6; border-left:4px solid {SPP_ORANGE};
                    border-radius:10px; padding:0.95rem 1.05rem; margin-bottom:0.75rem;">
            <div style="font-size:0.94rem; font-weight:700; color:#9A3412; margin-bottom:0.32rem;">
                {titulo}
            </div>
            <div style="font-size:0.86rem; color:#7C2D12; line-height:1.5;">
                {texto}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tab_metodologia() -> None:
    # ── Cabeçalho da aba + Downloads em PDF (Documentação Completa) ───────────
    h_left, h_pdf1, h_pdf2 = st.columns([2.2, 1.0, 1.0], gap="small")
    with h_left:
        st.markdown('<div class="spp-section-label">Arquitetura do Pipeline</div>', unsafe_allow_html=True)
    with h_pdf1:
        pdf_met = markdown_file_to_pdf_bytes("README.md", "Metodologia Completa (README)")
        if pdf_met:
            st.download_button(
                label="Baixar Metodologia (PDF)",
                data=pdf_met,
                file_name="Metodologia_Caracterizacao_Territorial_SPP.pdf",
                mime="application/pdf",
                width="stretch",
            )
    with h_pdf2:
        pdf_out = markdown_file_to_pdf_bytes("OUTPUTS.md", "Catálogo de Outputs e Validações")
        if pdf_out:
            st.download_button(
                label="Baixar Catálogo de Outputs (PDF)",
                data=pdf_out,
                file_name="Outputs_Caracterizacao_Territorial_SPP.pdf",
                mime="application/pdf",
                width="stretch",
            )

    # ── 1. Fluxo do Pipeline ──────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        _step_card(
            "01",
            "Bacia de 15 min",
            "Raio calibrado de 1.000 m (ou geometria em anel para grandes glebas) em SIRGAS 2000 / UTM 23S.",
            SPP_ORANGE,
        )
    with c2:
        _step_card(
            "02",
            "7 Variáveis Intensivas",
            "Censo 2022, IPVS SEADE, GeoSampa, SPTrans e IPTU 2026 com transformações monotônicas + Z-Score.",
            SPP_BLUE,
        )
    with c3:
        _step_card(
            "03",
            "PCA (3 Componentes)",
            "Retém 81,06% da variância total, eliminando ruído residual e colinearidade (Hopkins H = 0,872).",
            SPP_ORANGE,
        )
    with c4:
        _step_card(
            "04",
            "Clusterização + OOD",
            "K-Means (4 perfis), busca dos 3 ativos mais semelhantes no espaço PCA e alerta Mahalanobis.",
            SPP_BLUE,
        )

    st.write("")

    sub_mod, sub_lim = st.tabs(["Modelo, Variáveis e Perfis", "Limitações e Boas Práticas de Uso"])

    with sub_mod:
        with st.container(border=True):
            st.markdown('<div class="spp-section-label-blue">Premissas Espaciais e Tratamento de Vieses</div>', unsafe_allow_html=True)
            st.markdown(
                """
                - **Bacia de 15 minutos a pé (`1.000 m`):** equivale a 1.200 m na malha viária (velocidade média de 4,8 km/h) ajustados por um fator de sinuosidade viária de 1,2. A estabilidade do raio foi validada via análise de sensibilidade MAUP (800 m a 1.500 m com congruência de Tucker ≥ 0,97 e ARI até 0,932).
                - **Geometria em anel para grandes glebas:** em terrenos amplos (como o Parque do Ibirapuera ou grandes cemitérios), um círculo a partir do centro cobriria o próprio interior desabitado do equipamento. Quando o raio equivalente ($R_{\\text{offset}} = \\sqrt{\\text{Área}/\\pi}$) supera **30 m**, a bacia é projetada a partir da borda ($R_{\\text{offset}} + 1.000\\text{ m}$) subtraindo o miolo interno.
                - **Prevenção de endogeneidade (terminais e cultura):** como 36 dos 106 ativos são terminais de ônibus (cujas baias internas aparecem como até 48 pontos no shapefile da SPTrans), paradas a menos de **35 m** entre si são deduplicadas em um único centróide, e contagens de ônibus/cultura são feitas no anel externo estrito — neutralizando artificialismos entre terminais e demais equipamentos.
                - **Interpolação proporcional por área e divisa municipal:** setores censitários e quadras fiscais são ponderados pela fração exata de área intersectada. Em terrenos próximos à divisa de São Paulo, todas as densidades dividem as contagens estritamente pela área efetivamente coberta dentro do município, evitando subestimação artificial.
                - **Deduplicação espacial no treino (`105 → 106`):** dois ativos da carteira (*Tendal da Lapa — Áreas 11 e 12*) compartilham exatamente a mesma coordenada; o ajuste (`.fit()`) é feito nas 105 localizações únicas para não dobrar o peso daquele endereço, e a classificação é aplicada normalmente a todos os 106 ativos.
                """
            )

        col_var, col_mod = st.columns([1.25, 1.0], gap="medium")
        with col_var:
            with st.container(border=True):
                st.markdown('<div class="spp-section-label-blue">As 7 Variáveis do Modelo e Pré-Processamento</div>', unsafe_allow_html=True)
                df_vars = pd.DataFrame(
                    [
                        ("Demografia", "Densidade Demográfica", "Censo 2022", "Linear + Z-Score", 1.35),
                        ("Socioeconomia", "Renda Média Domiciliar", "Censo 2022", "log1p + Z-Score", 4.93),
                        ("Socioeconomia", "% População em Vulnerabilidade", "SEADE (IPVS 5–6)", "sqrt + Z-Score", 4.60),
                        ("Mobilidade", "Distância a Metrô / Trem", "GeoSampa (OPERANDO)", "sqrt + Z-Score", 1.76),
                        ("Mobilidade", "Densidade de Paradas de Ônibus", "SPTrans (dedup. 35m)", "Linear + Z-Score", 2.21),
                        ("Uso do Solo", "Área Construída Comercial", "IPTU 2026 (3,92M imóveis)", "sqrt + Z-Score", 3.59),
                        ("Cultura", "Densidade de Equip. Culturais", "GeoSampa", "log1p + Z-Score", 2.73),
                    ],
                    columns=["Pilar", "Variável", "Fonte", "Transformação", "VIF"],
                )
                st.dataframe(df_vars, width="stretch", hide_index=True)
                st.caption(
                    "**Por que essas transformações?** Funções monotônicas fixas (`log1p` e `sqrt`) reduzem a "
                    "assimetria de caudas longas sem sofrer saturação ao simular novos terrenos. Todos os VIFs "
                    "ficam abaixo de 5,0 (baixa redundância). O **Valor Venal m² (IPTU 2026)** foi mantido fora "
                    "do treino (evitando VIF = 16,2 com renda) e atua como referência externa de mercado."
                )

        with col_mod:
            with st.container(border=True):
                st.markdown('<div class="spp-section-label-blue">Modelos Ativos no Aplicativo</div>', unsafe_allow_html=True)
                df_mods = pd.DataFrame(
                    [
                        (
                            "PCA (3 Componentes) + Vizinhos",
                            "Redução e Similaridade",
                            "Sintetiza as 7 variáveis em 3 eixos ortogonais (81,1% da variância) e calcula os 3 ativos mais semelhantes ao terreno simulado.",
                        ),
                        (
                            "K-Means (4 Perfis)",
                            "Agrupamento Principal",
                            "Define os 4 perfis territoriais da carteira SPP e classifica novos terrenos (Silhueta 0,393; Bootstrap ARI 0,815).",
                        ),
                        (
                            "Detector OOD (Mahalanobis)",
                            "Segurança / Extrapolação",
                            "Compara D² frente a χ²₇ (p < 0,01 atenção; p < 0,001 fora do domínio) para alertar terrenos fora do histórico da carteira.",
                        ),
                    ],
                    columns=["Componente", "Papel", "Função no Aplicativo"],
                )
                st.dataframe(df_mods, width="stretch", hide_index=True)
                st.markdown(
                    """
                    <div style="font-size:0.82rem; color:#4B5563; line-height:1.45; margin-top:0.35rem;">
                    <strong>Eixos do PCA (81,06% da variância):</strong><br>
                    • <strong>PC1 (47,7%):</strong> centralidade econômica, comércio, cultura, renda e acesso a trilhos.<br>
                    • <strong>PC2 (20,6%):</strong> adensamento demográfico e ônibus vs. renda média.<br>
                    • <strong>PC3 (12,7%):</strong> bairros residenciais densos vs. polos comerciais/culturais.<br><br>
                    <em>Validações adicionais (V1–V7):</em> algoritmos alternativos (GMM, K-Medoids, Ward, DBSCAN,
                    HDBSCAN e t-SNE) e testes de estabilidade confirmaram o gradiente contínuo da cidade e a
                    escolha dos 4 perfis operacionais (detalhes completos no PDF de Metodologia acima).
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with st.container(border=True):
            st.markdown('<div class="spp-section-label-blue">Perfis Territoriais e Validação Externa</div>', unsafe_allow_html=True)
            df_perfis = pd.DataFrame(
                [
                    ("Centralidade Comercial e Conectividade", 11, "R$ 4.938", "7,0%", "55,3%", "266 m", "R$ 7.781", "27,3%", "63,6%"),
                    ("Polos Consolidados de Alta Renda", 40, "R$ 9.287", "2,2%", "23,9%", "689 m", "R$ 6.120", "60,0%", "30,0%"),
                    ("Periferias Urbanas Densas", 40, "R$ 2.997", "22,1%", "12,8%", "2.172 m", "R$ 1.181", "25,0%", "75,0%"),
                    ("Extremos Desconectados e Mananciais", 15, "R$ 2.757", "43,2%", "14,7%", "3.061 m", "R$ 986", "26,7%", "73,3%"),
                ],
                columns=[
                    "Cluster Territorial",
                    "Ativos",
                    "Renda Média",
                    "% Vulnerab.",
                    "Comércio IPTU",
                    "Dist. Trilhos",
                    "Valor m² IPTU",
                    "Concessão Comum",
                    "PPP / MROSC",
                ],
            )
            st.dataframe(df_perfis, width="stretch", hide_index=True)
            st.caption(
                "As colunas **Valor m² IPTU**, **Concessão Comum** e **PPP / MROSC** não participam do treinamento "
                "e atuam como validação externa (*post-hoc*): há associação estatisticamente significativa entre o "
                "perfil territorial e a modalidade contratual (Cramér's V = 0,277; p = 0,0038)."
            )

    with sub_lim:
        l1, l2 = st.columns(2, gap="medium")
        with l1:
            _limit_card(
                "1. Clusters relativos à carteira SPP (Regime de Treino)",
                "O modelo foi ajustado sobre os 105 endereços únicos da carteira SPP para permitir benchmarking "
                "direto com o portfólio existente (treinar em uma grade regular da cidade inteira gera partição "
                "distinta, ARI = 0,388, diluindo o centro expandido). Por isso, quando um novo terreno foge "
                "muito do histórico conhecido, o Simulador dispara automaticamente o alerta OOD (Mahalanobis).",
            )
            _limit_card(
                "3. Buffer radial vs. barreiras físicas e polígonos irregulares",
                "Bacias euclidianas de 1.000 m não modelam barreiras físicas reais (rios Tietê e Pinheiros, "
                "represas, rodovias e linhas férreas) nem contornos irregulares de grandes parques. Em amostra "
                "de controle com 5 parques oficiais (GeoSampa), o desvio médio do círculo equivalente ficou entre "
                "3% e 7% nas variáveis principais (chegando a -17% em contagens esparsas de cultura).",
            )
        with l2:
            _limit_card(
                "2. Tamanho amostral e continuidade espacial do território",
                "A base representa o universo analisado da carteira (105 coordenadas únicas), com sobreposição "
                "parcial de bacias e forte autocorrelação espacial (Índice I de Moran até 0,82). O território "
                "paulistano varia de forma gradual do centro às periferias — terrenos próximos às fronteiras entre "
                "perfis devem ser avaliados também pela tabela de indicadores e pelos 3 ativos mais semelhantes.",
            )
            _limit_card(
                "4. População residente vs. população flutuante",
                "O Censo IBGE 2022 mede exclusivamente população residente (noturna). Em polos corporativos, "
                "centros comerciais e grandes terminais, a demanda diurna real é significativamente maior; no modelo, "
                "essa dinâmica flutuante é aproximada pela proporção de área construída comercial (IPTU 2026) "
                "e pela densidade de transporte público.",
            )

        with st.container(border=True):
            st.markdown('<div class="spp-section-label-blue">Boas Práticas de Uso na São Paulo Parcerias</div>', unsafe_allow_html=True)
            st.markdown(
                """
                - **Contexto territorial ≠ recomendação automática de contrato:** os 4 perfis caracterizam exclusivamente o **entorno urbano** e devem ser combinados com a **tipologia**, o **porte físico do terreno** e a modelagem econômico-financeira (EVTEA).
                - **Como interpretar o alerta Out-of-Distribution (Mahalanobis):** *No domínio* ($p \\ge 0,01$) indica terreno alinhado ao histórico da carteira; *Limite* ($p < 0,01$) e *Fora do domínio* ($p < 0,001$) sinalizam combinação incomum de indicadores que exige leitura técnica aprofundada.
                - **Aplicações recomendadas:** triagem preliminar de projetos (potencial de receita acessória vs. dependência de contraprestação), estruturação de lotes com subsídio cruzado (*bundling*), definição de grupos de pares (*peer groups*) e identificação de lacunas territoriais na carteira.
                - **Documentação completa:** utilize os botões **Baixar Metodologia (PDF)** e **Baixar Catálogo de Outputs (PDF)** no topo desta aba para consultar todas as validações estatísticas (V1 a V7) e tabelas completas do estudo.
                """
            )
