"""Benchmark: divisão, validação aninhada, bootstrap pareado e regras das hipóteses."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk import benchmark, cards, cards_model, features, hypotheses
from credit_risk.hypotheses import Difference
from credit_risk.models import MODEL_NAMES, get_model_spec


def test_fast_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y, score = rng.integers(0, 2, 500), rng.integers(0, 20, 500).astype(float)
    assert benchmark.fast_auc(y, score) == pytest.approx(roc_auc_score(y, score))


def test_training_rows_are_the_same_as_in_the_panel_models(raw_clients, gold):
    expected, test = cards_model.split_ids(cards.clean(raw_clients))
    train = benchmark.training_rows(gold)
    assert train.index.equals(expected)
    assert not set(train.index) & set(test)


def test_each_client_is_scored_once_per_repeat_by_a_model_that_did_not_see_it(gold):
    y = gold["target"]

    def spy(X, y_train, X_valid):
        assert not set(X.index) & set(X_valid.index)
        assert X.index.equals(y_train.index)
        return X_valid.index.to_numpy(dtype=float), {}

    scores, chosen = benchmark.cross_scores({"spy": (spy, gold[["usage_0"]])}, y, n_jobs=1)
    assert (scores["spy"] == scores.index.get_level_values(features.ID)).all()
    assert len(chosen["spy"]) == benchmark.FOLDS * benchmark.REPEATS


def test_bootstrap_first_row_is_the_whole_sample_and_pairs_the_models(gold):
    y = gold["target"]
    index = pd.MultiIndex.from_product([range(benchmark.REPEATS), y.index])
    value = np.tile(gold["status_0"].to_numpy(), benchmark.REPEATS)
    scores = pd.DataFrame({"a": value, "b": value * 2}, index=index)
    boot = benchmark.bootstrap_auc(scores, y, n_boot=20, n_jobs=1)
    assert boot["a"][0] == pytest.approx(roc_auc_score(y, gold["status_0"]))
    assert boot["a"][1:].std() > 0
    assert benchmark.difference(boot, "a", "b") == Difference(0, 0, 0)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_learn_and_are_reproducible(name, gold):
    X = gold[list(features.FEATURE_SETS["completo"])]
    params = get_model_spec(name).search_space[0]
    first, second = (
        benchmark.fit_spec(name, params, X, gold["target"]).predict_proba(X)[:, 1] for _ in range(2)
    )
    np.testing.assert_array_equal(first, second)
    if name != "random_forest":  # folhas de 100 clientes não aprendem com 300
        assert roc_auc_score(gold["target"], first) > 0.6


@pytest.mark.parametrize(
    ("diff", "expected"),
    [
        (Difference(0.02, 0.015, 0.025), "confirmada"),
        (Difference(0.005, 0.001, 0.009), "confirmada com ganho pequeno"),
        (Difference(0.02, 0.0, 0.04), "não confirmada"),
        (Difference(-0.02, -0.03, -0.01), "contrariada"),
    ],
)
def test_gain_rule(diff, expected):
    assert hypotheses.classify_gain(diff) == expected


def test_h1_needs_to_beat_both_traditional_models():
    good, small = Difference(0.02, 0.01, 0.03), Difference(0.005, 0.001, 0.009)
    assert hypotheses.h1([good, good]) == "confirmada"
    assert hypotheses.h1([good, small]) == "confirmada com ganho pequeno"


def test_h2_and_h3_rules():
    good, none = Difference(0.02, 0.01, 0.03), Difference(0.0, -0.01, 0.01)
    assert hypotheses.h2([good, good]) == "confirmada"
    assert hypotheses.h2([good, none]) == "parcialmente confirmada"
    assert hypotheses.h2([none]) == "não confirmada"
    assert hypotheses.relative_gini_gain(0.8, 0.75) == pytest.approx(0.2)
    assert hypotheses.h3(good, 1e-6, 0.9) == "confirmada"
    assert hypotheses.h3(good, 1e-6, 0.5) == "parcialmente confirmada"
    assert hypotheses.h3(good, 1e-3, 0.9) == "não confirmada"


def test_near_ties_keep_the_simpler_configuration(monkeypatch):
    X = pd.DataFrame({"a": np.arange(60.0)})
    y = pd.Series([0, 1] * 30)
    spec = SimpleNamespace(search_space=({"n": "simples"}, {"n": "flexivel"}))
    monkeypatch.setattr(benchmark, "get_model_spec", lambda name: spec)
    monkeypatch.setattr(
        benchmark,
        "fit_spec",
        lambda name, params, X, y: SimpleNamespace(
            predict_proba=lambda Z: np.zeros((len(Z), 2)), params=params
        ),
    )

    def chosen(simple, flexible):
        values = iter([simple] * 3 + [flexible] * 3)
        monkeypatch.setattr(benchmark, "fast_auc", lambda *_: next(values))
        return benchmark.tuned_scorer("x")(X, y, X)[1]["n"]

    assert chosen(0.7801, 0.7804) == "simples"
    assert chosen(0.780, 0.790) == "flexivel"
