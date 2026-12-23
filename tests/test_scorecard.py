"""Scorecard: pontos no sentido dos dados e tabela que uma pessoa refaz à mão (ADR-0006)."""

import numpy as np
import pandas as pd
import pytest

from credit_risk import explain
from credit_risk.models import get_model_spec, scorecard
from credit_risk.preprocessing import column_kinds


@pytest.fixture(scope="module")
def twins():
    """`b` é quase cópia de `a` com ruído: sozinha ajuda, junto de `a` tem o sinal trocado."""
    rng = np.random.default_rng(0)
    signal, noise = rng.normal(size=(2, 6000))
    X = pd.DataFrame({"a": signal + 0.5 * noise, "b": signal + 1.5 * noise})
    X["c"] = rng.normal(size=6000)
    y = pd.Series((1.5 * signal + 0.7 * X["c"] + rng.logistic(size=6000) > 1).astype(int))
    return X, y


def fitted(name, X, y):
    return get_model_spec(name).build(column_kinds(X), {"max_variables": 15}).fit(X, y)


def test_inverted_variable_leaves_and_the_free_version_keeps_it(twins):
    X, y = twins
    free = scorecard.points_table(fitted("scorecard_livre", X, y))
    fixed = scorecard.points_table(fitted("scorecard", X, y))
    assert explain.inverted_variables(free) == ["b"]
    assert explain.inverted_variables(fixed) == []
    assert set(fixed["variable"]) == {"a", "c"}


def test_points_of_the_table_add_up_to_the_score(twins):
    X, y = twins
    model = fitted("scorecard", X, y)
    table = scorecard.points_table(model)
    row = X.iloc[0]
    total = 0
    for name, part in table[table["bin"] != "Ausente"].groupby("variable"):
        edges = [tuple(map(float, b.strip("()[]").split(","))) for b in part["bin"]]
        # As faixas da tabela têm duas casas; só confere um valor longe das bordas.
        assert min(abs(row[name] - e) for pair in edges for e in pair) > 0.01
        hit = [low <= row[name] < high for low, high in edges]
        total += int(part["points"][hit].iloc[0])
    assert model.named_steps["model"].score_points(X.iloc[[0]])[0] == pytest.approx(total)
