"""Divisão dos clientes, validação cruzada, métricas e os cinco modelos."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk import features, metrics, models, validation
from credit_risk.hypotheses import Difference


def test_training_rows_never_include_a_test_client(gold):
    train_ids, test_ids = validation.split_ids(gold)
    assert len(test_ids) == round(0.2 * len(gold)) and not set(train_ids) & set(test_ids)
    assert validation.training_rows(gold).index.equals(train_ids)
    # Outra semente ou outro sorteio poria no treino clientes que já foram do teste.
    assert test_ids[:6].tolist() == [3, 5, 6, 20, 26, 28]
    # Sorteio estratificado: a parte que não pagou é a mesma nos dois lados.
    y = features.TARGET
    assert gold.loc[train_ids, y].mean() == pytest.approx(gold.loc[test_ids, y].mean(), abs=0.01)


def test_each_client_is_scored_once_per_repeat_by_a_model_that_did_not_see_it(gold):
    def spy(X, y, X_valid):
        assert not set(X.index) & set(X_valid.index) and X.index.equals(y.index)
        return X_valid.index.to_numpy(dtype=float), {}

    jobs = {"spy": (spy, gold[["usage_0"]])}
    scores, chosen = validation.cross_scores(jobs, gold[features.TARGET], n_jobs=1)
    assert (scores["spy"] == scores.index.get_level_values(features.ID)).all()
    assert len(chosen["spy"]) == validation.FOLDS * validation.REPEATS


@pytest.mark.parametrize(
    ("simple", "flexible", "expected"),
    [(0.7801, 0.7804, "simples"), (0.780, 0.790, "flexivel")],
)
def test_near_ties_keep_the_simpler_configuration(monkeypatch, simple, flexible, expected):
    X, y = pd.DataFrame({"a": np.arange(60.0)}), pd.Series([0, 1] * 30)
    areas = iter([simple] * validation.INNER_FOLDS + [flexible] * validation.INNER_FOLDS)
    fake = SimpleNamespace(predict_proba=lambda Z: np.full((len(Z), 2), 0.5))
    monkeypatch.setattr(models, "fit", lambda *_: fake)
    monkeypatch.setattr(validation, "auc", lambda *_: next(areas))
    score = validation.tuned("x", ({"n": "simples"}, {"n": "flexivel"}))
    assert score(X, y, X)[1] == {"n": expected}


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y, score = rng.integers(0, 2, 500), rng.integers(0, 20, 500).astype(float)
    assert metrics.auc(y, score) == pytest.approx(roc_auc_score(y, score))


def test_bootstrap_uses_the_same_draws_for_every_model(gold):
    y = gold[features.TARGET]
    index = pd.MultiIndex.from_product([range(2), y.index])
    value = np.tile(gold["status_0"].to_numpy(), 2)
    boot = metrics.bootstrap_auc(pd.DataFrame({"a": value, "b": 2 * value}, index=index), y, 20, 1)
    assert boot["a"][0] == pytest.approx(roc_auc_score(y, gold["status_0"]))
    assert boot["a"][1:].std() > 0
    assert metrics.difference(boot, "a", "b") == Difference(0, 0, 0)


def test_removing_class_weights_gives_back_the_real_rate():
    # Com pesos, 20% de inadimplentes viram 50%: quem tem a taxa média recebe 0,5.
    assert models.undo_weights(np.array([0.5]), 0.2) == pytest.approx([0.2])
    assert models.undo_weights(np.array([0.0, 1.0]), 0.2) == pytest.approx([0, 1])


@pytest.mark.parametrize("name", models.MODELS)
def test_models_learn_repeat_themselves_and_give_real_chances(name, gold):
    X, y = gold[list(features.FEATURE_SETS["completo"])], gold[features.TARGET]
    config = models.MODELS[name].configs[0]
    first, second = (models.fit(name, config, X, y).predict_proba(X)[:, 1] for _ in range(2))
    np.testing.assert_array_equal(first, second)
    assert models.undo_weights(first, y.mean()).mean() == pytest.approx(y.mean(), abs=0.06)
    # A floresta (folhas de 100) e a rede (lotes de 512) precisam de mais gente para aprender.
    if name not in ("random_forest", "mlp"):
        assert metrics.auc(y, first) > 0.65


def test_preparation_learns_only_from_the_training_rows(gold):
    X, y = gold[list(features.FEATURE_SETS["completo"])], gold[features.TARGET]
    model = models.fit("logistic", {"C": 1.0}, X.iloc[:300], y.iloc[:300])
    alone = model.predict_proba(X.iloc[300:301])
    crowd = model.predict_proba(pd.concat([X.iloc[300:301], X.iloc[301:] * 1])).copy()
    np.testing.assert_allclose(alone[0], crowd[0])
    unseen = X.iloc[300:301].assign(education="categoria nova")
    assert 0 < model.predict_proba(unseen)[0, 1] < 1
