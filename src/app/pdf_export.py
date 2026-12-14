# -*- coding: utf-8 -*-
"""Conversor leve de Markdown (.md) para PDF estilizado (identidade SPP) via ReportLab."""

from __future__ import annotations

import io
import re
from pathlib import Path
from xml.sax.saxutils import escape

import streamlit as st

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        HRFlowable,
        Paragraph,
        Preformatted,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    _REPORTLAB_OK = True
    SPP_ORANGE_RL = colors.HexColor("#F08200")
    SPP_BLUE_RL = colors.HexColor("#00506E")
    TEXT_DARK_RL = colors.HexColor("#111827")
    TEXT_MUTED_RL = colors.HexColor("#4B5563")
    ROW_ALT_RL = colors.HexColor("#F6F7F9")
    BORDER_RL = colors.HexColor("#D1D5DB")
except ImportError:
    _REPORTLAB_OK = False


def _clean_latex_and_md(text: str) -> str:
    """Limpa marcações LaTeX e Markdown inline para XML seguro do ReportLab Paragraph."""
    # Remove links markdown [texto](url) -> texto
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Substituições comuns de LaTeX por Unicode legível
    repls = [
        (r"\text{m}^2", "m²"),
        (r"\text{km}^2", "km²"),
        (r"\text{hab/km}^2", "hab/km²"),
        (r"\text{paradas/km}^2", "paradas/km²"),
        (r"\text{equip/km}^2", "equip/km²"),
        (r"\text{m}", "m"),
        (r"\text{PC}_1", "PC1"),
        (r"\text{PC}_2", "PC2"),
        (r"\text{PC}_3", "PC3"),
        (r"\text{PC}_4", "PC4"),
        (r"\text{PC}_7", "PC7"),
        (r"\text{walk}", "walk"),
        (r"\text{offset}", "offset"),
        (r"\text{borda}", "borda"),
        (r"\text{centróide}", "centróide"),
        (r"\text{Área Declarada}", "Área Declarada"),
        (r"\text{Área}", "Área"),
        (r"\ge", "≥"),
        (r"\le", "≤"),
        (r"\pm", "±"),
        (r"\pi", "π"),
        (r"\chi^2_7", "χ²₇"),
        (r"\lambda_1", "λ₁"),
        (r"\lambda_2", "λ₂"),
        (r"\lambda_3", "λ₃"),
        (r"\lambda", "λ"),
        (r"\sigma^2", "σ²"),
        (r"\phi", "φ"),
        (r"\cap", "∩"),
        (r"\sum", "Σ"),
        (r"\sqrt", "√"),
        (r"\ln", "ln"),
        (r"\;", " "),
        (r"R\$", "R$"),
        (r"\$", "$"),
    ]
    for old, new in repls:
        text = text.replace(old, new)
    text = text.replace("$$", "").replace("$", "")
    text = re.sub(r"\\text\{([^}]*)\}", r"\1", text)
    text = text.replace("{", "").replace("}", "")

    # Escapa XML antes de reintroduzir tags seguras <b>, <i>, <font>
    text = escape(text)
    # Código inline `...`
    text = re.sub(r"`([^`]+)`", r"<font name='Courier' size='8.5'>\1</font>", text)
    # Negrito **...**
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    # Itálico *...*
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)
    return text.strip()


def _parse_md_table(lines: list[str], styles: dict) -> Table | None:
    rows = []
    for ln in lines:
        stripped = ln.strip().strip("|")
        cells = [c.strip() for c in stripped.split("|")]
        # Ignora linha separadora :--- | :---:
        if all(re.fullmatch(r"[:\-\s]+", c or "-") for c in cells):
            continue
        rows.append(cells)

    if not rows:
        return None

    n_cols = max(len(r) for r in rows)
    norm_rows = []
    for r_idx, r in enumerate(rows):
        padded = r + [""] * (n_cols - len(r))
        st_cell = styles["th"] if r_idx == 0 else styles["td"]
        norm_rows.append([Paragraph(_clean_latex_and_md(c), st_cell) for c in padded])

    avail_w = A4[0] - 32 * mm
    col_w = avail_w / n_cols
    tbl = Table(norm_rows, colWidths=[col_w] * n_cols, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), SPP_BLUE_RL),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT_RL]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER_RL),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


@st.cache_data(show_spinner=False)
def markdown_file_to_pdf_bytes(md_path: str, doc_title: str) -> bytes | None:
    """Converte um arquivo Markdown do repositório em bytes PDF estilizados (padrão SPP)."""
    if not _REPORTLAB_OK:
        return None
    p = Path(md_path)
    if not p.exists():
        return None

    raw = p.read_text(encoding="utf-8")
    buf = io.BytesIO()

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title=doc_title,
    )

    base = getSampleStyleSheet()
    styles = {
        "h1": ParagraphStyle(
            "SPP_H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=SPP_BLUE_RL,
            spaceBefore=8,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "SPP_H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            textColor=SPP_ORANGE_RL,
            spaceBefore=12,
            spaceAfter=5,
        ),
        "h3": ParagraphStyle(
            "SPP_H3",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            textColor=SPP_BLUE_RL,
            spaceBefore=8,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "SPP_Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13.2,
            textColor=TEXT_DARK_RL,
            spaceAfter=4,
        ),
        "bullet": ParagraphStyle(
            "SPP_Bullet",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.0,
            leading=13.0,
            leftIndent=12,
            bulletIndent=4,
            textColor=TEXT_DARK_RL,
            spaceAfter=3,
        ),
        "code": ParagraphStyle(
            "SPP_Code",
            parent=base["Code"],
            fontName="Courier",
            fontSize=7.5,
            leading=10,
            backColor=ROW_ALT_RL,
            borderPadding=5,
            textColor=TEXT_DARK_RL,
            spaceAfter=6,
        ),
        "th": ParagraphStyle(
            "SPP_TH",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=9.5,
            textColor=colors.white,
        ),
        "td": ParagraphStyle(
            "SPP_TD",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.3,
            leading=9.5,
            textColor=TEXT_DARK_RL,
        ),
    }

    story = []
    lines = raw.splitlines()
    i = 0
    in_code = False
    code_buf: list[str] = []

    while i < len(lines):
        ln = lines[i]

        # Blocos de código ```
        if ln.strip().startswith("```"):
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                story.append(Preformatted("\n".join(code_buf), styles["code"]))
            i += 1
            continue

        if in_code:
            code_buf.append(ln)
            i += 1
            continue

        s = ln.strip()
        if not s:
            i += 1
            continue

        # Ignora imagens markdown inline (ex.: ![...](...)) mantendo apenas o texto alternativo se houver
        if s.startswith("!["):
            alt = re.search(r"!\[([^\]]*)\]", s)
            if alt and alt.group(1):
                story.append(Paragraph(f"<i>Figura: {escape(alt.group(1))}</i>", styles["body"]))
            i += 1
            continue

        # Separador horizontal
        if re.fullmatch(r"-{3,}", s):
            story.append(Spacer(1, 3))
            story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER_RL))
            story.append(Spacer(1, 4))
            i += 1
            continue

        # Tabelas Markdown
        if s.startswith("|") and "|" in s[1:]:
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            tbl = _parse_md_table(tbl_lines, styles)
            if tbl is not None:
                story.append(Spacer(1, 3))
                story.append(tbl)
                story.append(Spacer(1, 6))
            continue

        # Cabeçalhos
        if s.startswith("### "):
            story.append(Paragraph(_clean_latex_and_md(s[4:]), styles["h3"]))
        elif s.startswith("## "):
            story.append(Paragraph(_clean_latex_and_md(s[3:]), styles["h2"]))
        elif s.startswith("# "):
            story.append(Paragraph(_clean_latex_and_md(s[2:]), styles["h1"]))
        # Listas com marcadores
        elif re.match(r"^[-*]\s+", s):
            item_txt = re.sub(r"^[-*]\s+", "", s)
            story.append(Paragraph(_clean_latex_and_md(item_txt), styles["bullet"], bulletText="•"))
        # Listas numeradas
        elif re.match(r"^\d+\.\s+", s):
            m_num = re.match(r"^(\d+\.)\s+(.*)", s)
            if m_num:
                story.append(
                    Paragraph(
                        f"<b>{escape(m_num.group(1))}</b> {_clean_latex_and_md(m_num.group(2))}",
                        styles["bullet"],
                    )
                )
        else:
            story.append(Paragraph(_clean_latex_and_md(s), styles["body"]))

        i += 1

    def _on_page(canvas, doc_obj):
        canvas.saveState()
        # Faixa fina superior Laranja São Paulo
        canvas.setFillColor(SPP_ORANGE_RL)
        canvas.rect(0, A4[1] - 6 * mm, A4[0], 6 * mm, fill=1, stroke=0)
        canvas.setFont("Helvetica-Bold", 7.5)
        canvas.setFillColor(colors.white)
        canvas.drawString(16 * mm, A4[1] - 4.3 * mm, f"SÃO PAULO PARCERIAS S.A. · {doc_title}")
        # Rodapé
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(TEXT_MUTED_RL)
        canvas.drawString(16 * mm, 10 * mm, "Capstone Insper · Caracterização Territorial da Carteira SPP")
        canvas.drawRightString(A4[0] - 16 * mm, 10 * mm, f"Página {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    return buf.getvalue()
