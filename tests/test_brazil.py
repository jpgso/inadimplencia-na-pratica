"""Séries do Banco Central e previsão de 12 meses, sem acesso à rede."""

import io
import json
import urllib.error
from http.client import IncompleteRead

import numpy as np
import pandas as pd
import pytest

from credit_risk import bcb, forecast


def answer(name: str, months: int = 30, **changes) -> str:
    index = pd.period_range(bcb.SERIES[name][1], periods=months, freq="M")
    rows = [{"data": f"01/{m:%m/%Y}", "valor": f"{5 + i / 10:.2f}"} for i, m in enumerate(index)]
    for position, value in changes.items():
        rows[int(position[1:])]["valor"] = value
    return json.dumps(rows)


def central_bank(url, timeout):
    name = next(n for n, (code, _) in bcb.SERIES.items() if f"sgs.{code}/" in url)
    return io.BytesIO(answer(name).encode())


def test_refresh_saves_a_table_that_loads_back(tmp_path):
    path = tmp_path / "series.csv"
    table = bcb.refresh(path, central_bank)
    pd.testing.assert_frame_equal(bcb.load_table(path), table, check_freq=False)
    assert table["delinquency"].first_valid_index() == pd.Period("2011-03", freq="M")


def test_one_bad_series_keeps_the_old_file(tmp_path):
    path = tmp_path / "series.csv"
    path.write_text("anterior")

    def opener(url, timeout):
        return io.BytesIO(b"[]") if "29034" in url else central_bank(url, timeout)

    with pytest.raises(bcb.SeriesError, match="29034"):
        bcb.refresh(path, opener)
    assert path.read_text() == "anterior"


ROWS = json.loads(answer("debt"))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("<html>", "inesperada"),
        (answer("debt", p3="130"), "0 a 100"),
        (answer("debt", p3="nan"), "0 a 100"),
        (json.dumps(ROWS[1:]), "começar em"),
        (json.dumps(ROWS[:4] + ROWS[5:]), "faltando"),
        (json.dumps(ROWS + ROWS[:1]), "repetidos"),
    ],
)
def test_bad_answers_are_refused(text, message):
    with pytest.raises(bcb.SeriesError, match=message):
        bcb.parse("debt", text)


class Dropped(io.BytesIO):
    def read(self, *args):
        raise IncompleteRead(b"[{")


@pytest.mark.parametrize("first", [Dropped(), io.BytesIO("indisponível".encode("latin-1"))])
def test_fetch_tries_again_after_a_broken_answer(first):
    answers = [first, io.BytesIO(b"[]")]
    assert bcb.fetch(21084, lambda url, timeout: answers.pop(0), wait=0) == "[]"


def test_fetch_gives_up_with_the_code_of_the_series():
    calls = []

    def opener(url, timeout):
        calls.append(url)
        raise urllib.error.URLError("fora do ar")

    with pytest.raises(bcb.SeriesError, match="21084"):
        bcb.fetch(21084, opener, wait=0)
    assert len(calls) == bcb.ATTEMPTS


def series(values, start="2011-03") -> pd.Series:
    return pd.Series(values, index=pd.period_range(start, periods=len(values), freq="M"))


@pytest.fixture(scope="module")
def walk() -> pd.Series:
    steps = np.random.default_rng(42).normal(0, 0.1, 185)
    return series(20 + np.cumsum(steps))


@pytest.mark.parametrize("model", forecast.MODELS)
def test_every_model_gives_twelve_valid_months(model, walk):
    values = forecast.predict(model, walk)
    assert values.shape == (12,) and ((values >= 0) & (values <= 100)).all()


def test_backtest_never_shows_the_future_to_the_model(monkeypatch, walk):
    seen = []

    def spy(train):
        seen.append(len(train))
        return np.zeros(forecast.HORIZON)

    monkeypatch.setattr(forecast, "MODELS", {"spy": spy})
    table = forecast.backtest(walk)
    assert (table["target"] > table["origin"]).all()
    assert [walk.index[n - 1] for n in seen] == list(table["origin"].drop_duplicates())
    assert table["target"].max() == walk.index[-1]
    # O erro de cada linha é o do mês certo: a previsão é zero, então o erro é o próprio valor.
    np.testing.assert_allclose(table["error"], walk[table["target"]])


def simple_models(monkeypatch, **others):
    naive = {forecast.NAIVE: forecast.MODELS[forecast.NAIVE]}
    monkeypatch.setattr(forecast, "MODELS", naive | others)


def test_choice_and_evaluation_share_no_month(monkeypatch, walk):
    simple_models(monkeypatch)
    selection, evaluation = forecast.split_backtest(forecast.backtest(walk))
    assert selection["target"].max() == forecast.EVALUATION_START - 1
    assert evaluation["target"].min() == forecast.EVALUATION_START


def test_the_choice_ignores_what_happens_after_2023(monkeypatch):
    # "late" só acerta depois de 2023, e a escolha não pode saber disso.
    data = series(np.r_[np.full(142, 10.0), np.full(43, 20.0)])
    assert data.index[142] == forecast.EVALUATION_START
    simple_models(
        monkeypatch, early=lambda train: np.full(12, 10.0), late=lambda train: np.full(12, 20.0)
    )
    result = forecast.analyse(data)
    assert result["chosen"] == "early" and result["main"] == forecast.NAIVE


def test_a_clear_trend_beats_the_last_value_and_noise_does_not(monkeypatch, walk):
    simple_models(monkeypatch, damped_trend=forecast.MODELS["damped_trend"])
    noise = np.random.default_rng(42).normal(0, 0.1, 185)
    trend = forecast.analyse(series(5 + 0.2 * np.arange(185) + noise))
    assert trend["main"] == "damped_trend"
    assert trend["evaluation"]["advantage"]["interval"][0] > 0
    assert (np.array(trend["low"]) <= trend["value"]).all()
    assert (np.array(trend["high"]) >= trend["value"]).all()
    random = forecast.analyse(walk)
    assert random["main"] == forecast.NAIVE
    assert random["months"][0] == str(walk.index[-1] + 1)


def test_the_band_never_narrows_with_time(monkeypatch, walk):
    simple_models(monkeypatch)
    widths = forecast.interval_widths(forecast.backtest(walk), forecast.NAIVE)
    assert len(widths) == 12 and (np.diff(widths) >= 0).all()
