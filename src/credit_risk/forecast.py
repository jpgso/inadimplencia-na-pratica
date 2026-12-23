"""Previsão de 12 meses das séries do Banco Central, com validação no tempo (ADR-0009).

Vence o modelo de menor erro médio nas previsões que terminam antes de 2023. De 2023 em diante, ele
enfrenta "repetir o último valor" e só vira a previsão principal se errar pelo menos 5% menos.

As séries são as publicadas hoje. O Banco Central revisa o passado, então o erro medido é um pouco
menor do que seria ao vivo.
"""

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from credit_risk import REPORTS_DIR, SEED, bcb, metrics, write_json

HORIZON = 12
MIN_TRAIN_MONTHS = 60
EVALUATION_START = pd.Period("2023-01", freq="M")
RULE_CHANGE = pd.Period("2025-01", freq="M")  # Resolução CMN 4.966 e Resolução BCB 352
MIN_GAIN = 0.05
COVERAGE = 0.80
FORECAST_SERIES = ("delinquency", "debt")
NAIVE = "naive"


def _smoothing(train: np.ndarray, **options) -> np.ndarray:
    model = ExponentialSmoothing(
        train, trend="add", damped_trend=True, initialization_method="estimated", **options
    )
    return model.fit().forecast(HORIZON)


MODELS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    NAIVE: lambda train: np.full(HORIZON, train[-1]),
    "damped_trend": _smoothing,
    "damped_seasonal": lambda train: _smoothing(train, seasonal="add", seasonal_periods=12),
    "arima": lambda train: ARIMA(train, order=(1, 1, 1)).fit().forecast(HORIZON),
}


def predict(model: str, train: pd.Series) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # avisos de convergência; o erro medido é o que decide
        return np.clip(MODELS[model](train.to_numpy()), 0, 100)


def backtest(series: pd.Series) -> pd.DataFrame:
    """Uma linha por modelo, origem e mês previsto. Cada ajuste só vê os meses até a origem."""
    rows = []
    for end in range(MIN_TRAIN_MONTHS, len(series) - HORIZON + 1):
        train, actual = series.iloc[:end], series.iloc[end : end + HORIZON]
        for model in MODELS:
            errors = actual.to_numpy() - predict(model, train)
            rows += [
                (model, train.index[-1], step, target, error)
                for step, (target, error) in enumerate(zip(actual.index, errors, strict=True), 1)
            ]
    return pd.DataFrame(rows, columns=["model", "origin", "horizon", "target", "error"])


def split_backtest(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(escolha, avaliação). As origens que cruzam 2023 ficam fora das duas."""
    selection = table[table["origin"] + HORIZON < EVALUATION_START]
    return selection, table[table["origin"] + 1 >= EVALUATION_START]


def mae(table: pd.DataFrame, model: str) -> float:
    return float(table.loc[table["model"] == model, "error"].abs().mean())


def interval_widths(table: pd.DataFrame, model: str) -> np.ndarray:
    """Meia largura da faixa em cada mês à frente: 80% dos erros passados cabem nela."""
    errors = table.loc[table["model"] == model, ["horizon", "error"]].abs()
    return np.maximum.accumulate(errors.groupby("horizon")["error"].quantile(COVERAGE).to_numpy())


def advantage(evaluation: pd.DataFrame, model: str, n_boot: int = 4_000) -> dict:
    """Quanto o modelo erra a menos que repetir o último valor, com intervalo de 95%.

    Previsões feitas em meses vizinhos erram juntas. Por isso o sorteio é de blocos de 12 origens
    seguidas, e não de uma origem por vez.
    """
    errors = evaluation.assign(error=evaluation["error"].abs())
    by_origin = errors.pivot_table(index="origin", columns="model", values="error")
    gain = (by_origin[NAIVE] - by_origin[model]).to_numpy()
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, len(gain) - HORIZON + 1, (n_boot, -(-len(gain) // HORIZON)))
    blocks = (starts[..., None] + np.arange(HORIZON)).reshape(n_boot, -1)[:, : len(gain)]
    return {
        "points": round(float(gain.mean()), 4),
        "interval": metrics.interval(gain[blocks].mean(axis=1)),
    }


def analyse(series: pd.Series) -> dict:
    series = series.dropna()
    table = backtest(series)
    selection, evaluation = split_backtest(table)
    chosen = min((m for m in MODELS if m != NAIVE), key=lambda m: mae(selection, m))

    def errors(rows: pd.DataFrame) -> dict[str, float]:
        return {"model": round(mae(rows, chosen), 4), "naive": round(mae(rows, NAIVE), 4)}

    main = chosen if mae(evaluation, chosen) <= (1 - MIN_GAIN) * mae(evaluation, NAIVE) else NAIVE
    past_widths = interval_widths(selection, main)
    seen = evaluation[evaluation["model"] == main]
    center, widths = predict(main, series), interval_widths(table, main)
    before_rule = evaluation["target"] < RULE_CHANGE
    return {
        "last_month": str(series.index[-1]),
        "last_value": float(series.iloc[-1]),
        "selection_error": {model: round(mae(selection, model), 4) for model in MODELS},
        "chosen": chosen,
        "main": main,
        "evaluation": {
            "forecasts": int(evaluation["origin"].nunique()),
            "error": errors(evaluation),
            "advantage": advantage(evaluation, chosen),
            "error_before_rule": errors(evaluation[before_rule]),
            "error_after_rule": errors(evaluation[~before_rule]),
            # Parte dos meses que caiu na faixa calculada só com o passado; a meta é 80%.
            "coverage": round(
                float((seen["error"].abs() <= past_widths[seen["horizon"] - 1]).mean()), 4
            ),
        },
        "months": [str(series.index[-1] + step) for step in range(1, HORIZON + 1)],
        "value": center.round(3).tolist(),
        "low": np.clip(center - widths, 0, 100).round(3).tolist(),
        "high": np.clip(center + widths, 0, 100).round(3).tolist(),
    }


def main() -> None:
    table = bcb.load_table()
    result = {name: analyse(table[name]) for name in FORECAST_SERIES}
    write_json(REPORTS_DIR / "brasil_previsao.json", result)
    for name, item in result.items():
        error, gain = item["evaluation"]["error"], item["evaluation"]["advantage"]
        print(f"{name}: {item['chosen']} errou {error['model']}; repetir, {error['naive']}. {gain}")


if __name__ == "__main__":
    main()
