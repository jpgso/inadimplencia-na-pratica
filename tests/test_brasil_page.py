"""Página do Brasil: textos que seguem os números, arquivos coerentes e tela que abre."""

import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from credit_risk import PROJECT_ROOT, bcb, brasil_view, forecast


def make_table(slope=0.01) -> pd.DataFrame:
    series = {}
    for name, item in bcb.SERIES.items():
        index = pd.period_range(item.first_month, "2026-10", freq="M")
        wave = 0.2 * np.sin(np.arange(len(index)) / 5)
        series[name] = pd.Series(10 + slope * np.arange(len(index)) + wave, index=index, name=name)
    return bcb.to_table(series).round(2)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("brasil")
    table = make_table()
    table.to_csv(folder / "series.csv")
    names = (forecast.NAIVE, "damped_trend")
    with pytest.MonkeyPatch.context() as patch:  # só os rápidos: aqui se testa a tela
        patch.setattr(forecast, "MODELS", {name: forecast.MODELS[name] for name in names})
        forecast.run(table, folder / "previsao.json")
    return folder


@pytest.fixture
def data(files):
    return brasil_view.load(files / "series.csv", files / "previsao.json")


def test_missing_files_say_what_to_run(tmp_path):
    with pytest.raises(brasil_view.PanelDataError, match="just bcb"):
        brasil_view.load(tmp_path / "a.csv", tmp_path / "b.json")


def test_forecast_from_other_data_is_refused(files, tmp_path):
    table = make_table()
    table.loc["2015-06", "debt"] += 0.01  # uma revisão do passado, com o último valor igual
    table.to_csv(tmp_path / "series.csv")
    with pytest.raises(brasil_view.PanelDataError, match="outra versão"):
        brasil_view.load(tmp_path / "series.csv", files / "previsao.json")


def test_headline_follows_the_numbers():
    table = make_table()
    table.loc[table.index[-1], ["debt", "delinquency"]] = 90.0, 1.0
    assert "subiu, e o atraso caiu" in brasil_view.headline(table)


@pytest.mark.parametrize("wins", [True, False])
def test_summary_says_when_the_model_does_not_win(data, wins):
    item = data.forecast["series"]["debt"]
    item["beats_naive"] = wins
    text = brasil_view.forecast_summary(data, "debt")
    assert ("não ganhou" in text) is (not wins)
    assert ("ganhou da comparação" in text) is wins


def test_rule_note_keeps_the_scope_of_the_estimate():
    text = brasil_view.rule_note()
    assert "famílias e empresas" in text
    assert "junho de 2025" in text
    assert "70%" in text


def test_charts_are_valid(data):
    for name in bcb.SERIES:
        brasil_view.history_chart(data.table, name).to_dict()
    for name in forecast.FORECAST_SERIES:
        brasil_view.forecast_chart(data, name).to_dict()
        brasil_view.error_chart(data, name).to_dict()


@pytest.mark.parametrize(
    ("used", "says"),
    [(0.62, "incerteza real é maior"), (0.8, "como esperado"), (0.95, "mais larga")],
)
def test_cards_show_how_often_the_range_worked(data, used, says):
    """A faixa que falhou não pode ficar escondida no texto do método."""
    item = data.forecast["series"]["debt"]
    item["beats_naive"], item["evaluation"]["coverage_model"] = True, used
    cards = {
        label: (value, note) for label, value, note in brasil_view.forecast_cards(data, "debt")
    }
    value, note = cards["Meses que caíram na faixa"]
    assert value == f"{round(100 * used)}%"
    assert says in note


def test_page_opens_without_model(files, monkeypatch):
    monkeypatch.setattr(
        brasil_view.load, "__defaults__", (files / "series.csv", files / "previsao.json")
    )
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "painel.py"), default_timeout=60).run()
    assert not at.exception
    assert not at.error
    assert at.title[0].value == "A situação das famílias no Brasil"
    cards = len(brasil_view.forecast_cards(brasil_view.load(), "debt"))
    assert len(at.metric) == len(bcb.SERIES) + cards * len(forecast.FORECAST_SERIES)


def test_published_files_match_when_present():
    if not bcb.SERIES_PATH.is_file():
        pytest.skip("séries ainda não baixadas")
    published = brasil_view.load()
    result = json.loads(forecast.RESULT_PATH.read_text(encoding="utf-8"))
    assert published.forecast == result


def test_number_never_shows_negative_zero():
    assert brasil_view.number(-0.04) == "0,0"
    assert brasil_view.number(-0.06) == "-0,1"
