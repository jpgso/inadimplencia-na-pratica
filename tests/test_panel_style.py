"""Aparência comum do painel: barra dividida, números em português e contraste do texto."""

import altair as alt
import pandas as pd
import pytest

from credit_risk import panel_style


def contrast(first: str, second: str) -> float:
    """Razão de contraste da WCAG entre duas cores hexadecimais."""

    def luminance(color: str) -> float:
        channels = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    low, high = sorted((luminance(first), luminance(second)))
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("background", ["#ffffff", "#eff4f7"])
@pytest.mark.parametrize("ink", [panel_style.INK, panel_style.MUTED])
def test_text_has_enough_contrast(ink, background):
    assert contrast(ink, background) >= 4.5


def test_text_is_readable_over_the_darkest_cell():
    assert contrast(panel_style.INK, panel_style.MONEY_RAMP[-1]) >= 4.5


@pytest.mark.parametrize(
    "color", [panel_style.OBSERVED, panel_style.PREDICTED, panel_style.REFERENCE]
)
def test_marks_are_visible_on_white(color):
    assert contrast(color, "#ffffff") >= 3


def test_split_bar_escapes_text_and_scales_to_the_whole():
    parts = [panel_style.Part("a <b>", 1, "1", "#000000"), panel_style.Part("c", 3, "3", "#ffffff")]
    html = panel_style.split_bar(parts, "T & U")
    assert "width:25.00%" in html
    assert "width:75.00%" in html
    assert "a &lt;b&gt;" in html
    assert "T &amp; U" in html


def test_split_bar_refuses_negative_parts_and_accepts_zero():
    zero = panel_style.Part("nada", 0, "0", "#000000")
    assert "nada" in panel_style.split_bar([zero], "Vazia")
    with pytest.raises(ValueError, match="negativas"):
        panel_style.split_bar([panel_style.Part("x", -1, "-1", "#000000")], "T")


def test_charts_use_decimal_comma():
    chart = alt.Chart(pd.DataFrame({"x": [1.5]})).mark_point().encode(x="x:Q")
    assert panel_style.finish(chart).to_dict()["config"]["locale"]["number"]["decimal"] == ","
