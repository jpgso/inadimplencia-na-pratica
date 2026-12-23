"""Previsão de 12 meses das séries do Banco Central, com validação temporal (ADR-0005).

Uso: python -m credit_risk.forecast

A regra foi escrita antes de olhar os resultados:

1. **Escolha.** Entre os modelos candidatos, vence o de menor erro absoluto médio nas origens cujos
   12 meses previstos terminam antes de `EVALUATION_START`.
2. **Avaliação.** O escolhido é comparado com "repetir o último valor" só em meses a partir de
   `EVALUATION_START`, que não participaram da escolha nem do ajuste de cada previsão.
3. **Decisão.** O modelo só vai para o painel como previsão principal se o erro dele for pelo menos
   `MIN_GAIN` menor. Senão, a previsão principal é repetir o último valor, e o painel diz isso.

Cada previsão é ajustada só com os meses até a sua origem. As séries são as publicadas hoje: o Banco
Central revisa o passado, então o erro medido é um pouco otimista em relação ao uso ao vivo.
"""

import argparse
import hashlib
import json
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from credit_risk import REPORTS_DIR, bcb

HORIZON = 12
MIN_TRAIN_MONTHS = 60
EVALUATION_START = pd.Period("2023-01", freq="M")
RULE_CHANGE = pd.Period("2025-01", freq="M")  # Resolução CMN 4.966 e Resolução BCB 352
MIN_GAIN = 0.05
COVERAGE = 0.80
FORECAST_SERIES = ("delinquency", "debt")
NAIVE = "naive"
RESULT_PATH = REPORTS_DIR / "brasil_previsao.json"


def _naive(train: pd.Series) -> np.ndarray:
    return np.full(HORIZON, train.iloc[-1])


def _damped_trend(train: pd.Series) -> np.ndarray:
    model = ExponentialSmoothing(
        train.to_numpy(), trend="add", damped_trend=True, initialization_method="estimated"
    )
    return np.asarray(model.fit().forecast(HORIZON))


def _damped_seasonal(train: pd.Series) -> np.ndarray:
    model = ExponentialSmoothing(
        train.to_numpy(),
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=12,
        initialization_method="estimated",
    )
    return np.asarray(model.fit().forecast(HORIZON))


def _arima(train: pd.Series) -> np.ndarray:
    return np.asarray(ARIMA(train.to_numpy(), order=(1, 1, 1)).fit().forecast(HORIZON))


MODELS: dict[str, Callable[[pd.Series], np.ndarray]] = {
    NAIVE: _naive,
    "damped_trend": _damped_trend,
    "damped_seasonal": _damped_seasonal,
    "arima": _arima,
}
MODEL_LABELS = {
    NAIVE: "Repetir o último valor",
    "damped_trend": "Tendência amortecida",
    "damped_seasonal": "Tendência amortecida com sazonalidade",
    "arima": "ARIMA(1,1,1)",
}


def predict(model: str, train: pd.Series) -> np.ndarray:
    """Os 12 meses seguintes a `train`, em porcentagem (nunca fora de 0 a 100)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # avisos de convergência; o erro medido é o que decide
        values = MODELS[model](train)
    if values.shape != (HORIZON,) or not np.isfinite(values).all():
        raise ValueError(f"O modelo {model} não devolveu {HORIZON} previsões válidas.")
    return np.clip(values, 0, 100)


def backtest(series: pd.Series, models: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Uma linha por modelo, origem e horizonte, só com origens que têm os 12 meses observados."""
    models = tuple(MODELS) if models is None else models
    rows = []
    for end in range(MIN_TRAIN_MONTHS, len(series) - HORIZON + 1):
        train, actual = series.iloc[:end], series.iloc[end : end + HORIZON]
        for model in models:
            for step, (target, value) in enumerate(
                zip(actual.index, predict(model, train), strict=True), start=1
            ):
                rows.append((model, train.index[-1], step, target, value, actual[target]))
    table = pd.DataFrame(
        rows, columns=["model", "origin", "horizon", "target", "predicted", "actual"]
    )
    table["error"] = table["actual"] - table["predicted"]
    return table


def split_backtest(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(escolha, avaliação). Origens que cruzam `EVALUATION_START` ficam fora das duas."""
    selection = table[table["origin"] + HORIZON < EVALUATION_START]
    evaluation = table[table["origin"] + 1 >= EVALUATION_START]
    return selection, evaluation


def mae(table: pd.DataFrame, model: str) -> float:
    return float(table.loc[table["model"] == model, "error"].abs().mean())


def interval_widths(table: pd.DataFrame, model: str) -> np.ndarray:
    """Meia largura da faixa por horizonte: o quantil `COVERAGE` do erro absoluto observado."""
    errors = table[table["model"] == model].assign(size=lambda t: t["error"].abs())
    widths = errors.groupby("horizon")["size"].quantile(COVERAGE).to_numpy()
    return np.maximum.accumulate(widths)


def coverage(selection: pd.DataFrame, evaluation: pd.DataFrame, model: str) -> float:
    """Parte dos meses avaliados dentro da faixa calculada só com as origens da escolha."""
    widths = interval_widths(selection, model)
    rows = evaluation[evaluation["model"] == model]
    return float((rows["error"].abs() <= widths[rows["horizon"] - 1]).mean())


def _period_errors(evaluation: pd.DataFrame, chosen: str) -> list[dict]:
    parts = {
        "before_rule": evaluation[evaluation["target"] < RULE_CHANGE],
        # A origem anterior à regra não tinha como prever a mudança; a posterior já a viu.
        "after_rule_origin_before": evaluation[
            (evaluation["target"] >= RULE_CHANGE) & (evaluation["origin"] < RULE_CHANGE)
        ],
        "after_rule_origin_after": evaluation[evaluation["origin"] >= RULE_CHANGE],
    }
    return [
        {
            "period": name,
            "origins": int(part["origin"].nunique()),
            "mae_model": round(mae(part, chosen), 4),
            "mae_naive": round(mae(part, NAIVE), 4),
        }
        for name, part in parts.items()
        if len(part)
    ]


def fingerprint(series: pd.Series) -> str:
    """Marca da série inteira: uma revisão em qualquer mês muda o valor."""
    rows = "\n".join(f"{month},{value:.4f}" for month, value in series.dropna().items())
    return hashlib.sha256(rows.encode()).hexdigest()


def analyse(series: pd.Series) -> dict:
    """Escolha, avaliação e previsão de uma série, prontas para o JSON do painel."""
    series = series.dropna()
    table = backtest(series)
    selection, evaluation = split_backtest(table)
    if selection.empty or evaluation.empty:
        raise ValueError("A série é curta demais para separar escolha e avaliação.")
    selection_mae = {model: round(mae(selection, model), 4) for model in MODELS}
    chosen = min((m for m in MODELS if m != NAIVE), key=lambda m: mae(selection, m))
    model_mae, naive_mae = mae(evaluation, chosen), mae(evaluation, NAIVE)
    gain = 1 - model_mae / naive_mae
    main = chosen if gain >= MIN_GAIN else NAIVE
    months = [str(series.index[-1] + step) for step in range(1, HORIZON + 1)]
    forecasts = {}
    for model in dict.fromkeys((main, chosen, NAIVE)):
        center, widths = predict(model, series), interval_widths(table, model)
        forecasts[model] = {
            "value": np.round(center, 3).tolist(),
            "low": np.round(np.clip(center - widths, 0, 100), 3).tolist(),
            "high": np.round(np.clip(center + widths, 0, 100), 3).tolist(),
        }
    return {
        "last_month": str(series.index[-1]),
        "last_value": float(series.iloc[-1]),
        "series_sha256": fingerprint(series),
        "selection": {"origins": int(selection["origin"].nunique()), "mae": selection_mae},
        "chosen": chosen,
        "evaluation": {
            "origins": int(evaluation["origin"].nunique()),
            "first_target": str(evaluation["target"].min()),
            "last_target": str(evaluation["target"].max()),
            "mae_model": round(model_mae, 4),
            "mae_naive": round(naive_mae, 4),
            "gain": round(gain, 4),
            "coverage_model": round(coverage(selection, evaluation, chosen), 4),
            "coverage_naive": round(coverage(selection, evaluation, NAIVE), 4),
            "by_period": _period_errors(evaluation, chosen),
        },
        "beats_naive": main != NAIVE,
        "main": main,
        "months": months,
        "forecasts": forecasts,
    }


def run(table: pd.DataFrame, path: Path = RESULT_PATH) -> dict:
    result = {
        "horizon": HORIZON,
        "evaluation_start": str(EVALUATION_START),
        "rule_change": str(RULE_CHANGE),
        "min_gain": MIN_GAIN,
        "coverage": COVERAGE,
        "series": {name: analyse(table[name]) for name in FORECAST_SERIES},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return result


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    if not bcb.SERIES_PATH.is_file():
        print("Faltam as séries: rode `uv run just bcb`.", file=sys.stderr)
        return 1
    result = run(bcb.load_table())
    for name, item in result["series"].items():
        scores = item["evaluation"]
        print(
            f"{bcb.SERIES[name].label}: {MODEL_LABELS[item['chosen']]} errou "
            f"{scores['mae_model']:.3f} p.p.; repetir o último valor, {scores['mae_naive']:.3f}. "
            f"Previsão principal: {MODEL_LABELS[item['main']]}."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
