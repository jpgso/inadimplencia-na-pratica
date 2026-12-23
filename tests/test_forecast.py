"""Previsão de 12 meses: nada do futuro entra no ajuste nem na escolha do modelo."""

import numpy as np
import pandas as pd
import pytest

from credit_risk import forecast


def make_series(values, start="2011-03"):
    return pd.Series(values, index=pd.period_range(start, periods=len(values), freq="M"))


@pytest.fixture(scope="module")
def noisy():
    rng = np.random.default_rng(42)
    return make_series(20 + np.cumsum(rng.normal(0, 0.1, 185)))


@pytest.mark.parametrize("model", list(forecast.MODELS))
def test_every_model_returns_twelve_valid_values(model, noisy):
    values = forecast.predict(model, noisy)
    assert values.shape == (12,)
    assert ((values >= 0) & (values <= 100)).all()


def test_backtest_never_shows_the_future_to_the_model(monkeypatch, noisy):
    seen = []

    def spy(train):
        seen.append(train.index[-1])
        return np.zeros(forecast.HORIZON)

    monkeypatch.setitem(forecast.MODELS, "spy", spy)
    table = forecast.backtest(noisy, ("spy",))
    assert (table["target"] > table["origin"]).all()
    assert seen == list(table["origin"].drop_duplicates())
    assert table.groupby("origin").size().eq(12).all()
    assert table["target"].max() == noisy.index[-1]


def test_changing_the_future_does_not_change_earlier_predictions(noisy):
    changed = noisy.copy()
    changed.iloc[150:] += 30
    models = (forecast.NAIVE, "damped_trend")
    before, after = (forecast.backtest(s, models) for s in (noisy, changed))
    early = before["origin"] < noisy.index[150]
    np.testing.assert_allclose(before.loc[early, "predicted"], after.loc[early, "predicted"])


def test_selection_and_evaluation_share_no_target_month(noisy):
    selection, evaluation = forecast.split_backtest(forecast.backtest(noisy, (forecast.NAIVE,)))
    assert selection["target"].max() == forecast.EVALUATION_START - 1
    assert evaluation["target"].min() == forecast.EVALUATION_START


def test_choice_ignores_the_evaluation_period(monkeypatch):
    # "late" só é bom depois de EVALUATION_START; a escolha não pode saber disso.
    series = make_series(np.r_[np.full(142, 10.0), np.full(43, 20.0)])
    assert series.index[142] == forecast.EVALUATION_START
    monkeypatch.setattr(
        forecast,
        "MODELS",
        {
            forecast.NAIVE: lambda t: np.full(12, t.iloc[-1]),
            "early": lambda t: np.full(12, 10.0),
            "late": lambda t: np.full(12, 20.0),
        },
    )
    result = forecast.analyse(series)
    assert result["chosen"] == "early"
    assert result["main"] == forecast.NAIVE
    assert result["beats_naive"] is False


@pytest.fixture
def fast_models(monkeypatch):
    names = (forecast.NAIVE, "damped_trend")
    monkeypatch.setattr(forecast, "MODELS", {n: forecast.MODELS[n] for n in names})


def test_random_walk_falls_back_to_the_last_value(noisy, fast_models):
    result = forecast.analyse(noisy)
    assert result["evaluation"]["gain"] < forecast.MIN_GAIN
    assert result["main"] == forecast.NAIVE


def test_clear_trend_beats_the_last_value(fast_models):
    noise = np.random.default_rng(42).normal(0, 0.1, 185)
    result = forecast.analyse(make_series(5 + 0.2 * np.arange(185) + noise))
    assert result["beats_naive"]
    assert result["months"][0] == str(pd.Period("2011-03", freq="M") + 185)
    band = result["forecasts"][result["main"]]
    assert all(
        lo <= v <= hi for lo, v, hi in zip(band["low"], band["value"], band["high"], strict=True)
    )


def test_interval_never_narrows_with_the_horizon(noisy):
    widths = forecast.interval_widths(forecast.backtest(noisy, (forecast.NAIVE,)), forecast.NAIVE)
    assert (np.diff(widths) >= 0).all()


def test_short_series_is_refused():
    with pytest.raises(ValueError, match="curta"):
        forecast.analyse(make_series(np.linspace(5, 6, 80)))
