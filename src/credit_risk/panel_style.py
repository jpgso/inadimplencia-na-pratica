"""Aparência comum das páginas do painel (ADR-0005).

Uma regra de cor vale em todas as páginas: laranja é o que o modelo prevê, azul é o que de fato
aconteceu, cinza é a referência de comparação. Quem aprende a regra numa página lê as outras.
"""

from dataclasses import dataclass
from html import escape

import altair as alt

OBSERVED, OBSERVED_SOFT = "#006fa6", "#a9cfe3"
PREDICTED, PREDICTED_SOFT = "#d9601a", "#f3b48f"
REFERENCE, NEUTRAL = "#66757f", "#dfe6ea"
INK, MUTED, GRID = "#10283a", "#51636e", "#e3eaee"
MONEY_RAMP = ["#fdf1ea", "#e8864d"]  # escura o bastante para comparar, clara para o texto em INK

PT_NUMBERS = {"decimal": ",", "thousands": ".", "grouping": [3], "currency": ["", ""]}

# O texto secundário padrão do Streamlit fica abaixo do contraste de 4,5:1 (WCAG AA).
CSS = f"""<style>
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{
  color: {MUTED}; opacity: 1;
}}
[data-testid="stCaptionContainer"] a {{ color: #00608f; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1180px; padding-top: 3.5rem; }}
[data-testid="stMarkdownContainer"] p {{ max-width: 75ch; }}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {{ max-width: none; }}
[data-testid="stMetricValue"] *, [data-testid="stMetricLabel"] * {{
  white-space: normal !important; overflow: visible !important;
}}
[data-testid="stHeading"] :is(h1, h2, h3) {{ text-wrap: balance; }}
</style>"""

COLOR_KEY = f"""<div style="font-size:.875rem;line-height:1.5;color:{INK}">
<p style="margin:0 0 .4rem;font-weight:600">Como ler as cores</p>
<div><span style="color:{PREDICTED}" aria-hidden="true">■</span> Laranja: o que o modelo prevê</div>
<div><span style="color:{OBSERVED}" aria-hidden="true">■</span> Azul: o que aconteceu</div>
<div><span style="color:{REFERENCE}" aria-hidden="true">■</span> Cinza: comparação</div>
</div>"""


@dataclass(frozen=True)
class Part:
    """Um pedaço de uma barra que soma 100%."""

    label: str
    share: float
    value: str
    color: str


def split_bar(parts: list[Part], title: str) -> str:
    """Barra dividida com a legenda em texto: funciona no celular e no leitor de tela."""
    if any(part.share < 0 for part in parts):
        raise ValueError("As partes da barra não podem ser negativas.")
    whole = sum(part.share for part in parts) or 1
    blocks = "".join(
        f'<span style="width:{100 * part.share / whole:.2f}%;background:{part.color}"></span>'
        for part in parts
        if part.share > 0
    )
    rows = "".join(
        f'<li style="display:flex;gap:.5rem;align-items:baseline;margin:0">'
        f'<span aria-hidden="true" style="flex:none;width:.7rem;height:.7rem;border-radius:2px;'
        f'background:{part.color}"></span><span><strong>{escape(part.value)}</strong> '
        f"{escape(part.label)}</span></li>"
        for part in parts
    )
    return (
        f'<div style="color:{INK};margin-bottom:.75rem">'
        f'<p style="margin:0 0 .5rem;font-weight:600">{escape(title)}</p>'
        f'<div aria-hidden="true" style="display:flex;gap:2px;height:28px;border-radius:4px;'
        f'overflow:hidden">{blocks}</div>'
        f'<ul style="list-style:none;margin:.6rem 0 0;padding:0;display:flex;flex-wrap:wrap;'
        f'gap:.25rem 1.5rem;line-height:1.45">{rows}</ul></div>'
    )


def finish(chart: alt.Chart | alt.LayerChart) -> alt.Chart | alt.LayerChart:
    """Números em português, grade discreta e texto com contraste, iguais em todos os gráficos."""
    return chart.configure(locale={"number": PT_NUMBERS}).configure_axis(
        gridColor=GRID,
        labelColor=MUTED,
        titleColor=MUTED,
        labelFontSize=12,
        titleFontSize=12,
        titleFontWeight="normal",
        domain=False,
        ticks=False,
    )
