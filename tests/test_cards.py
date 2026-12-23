"""Base da UCI: limpeza, janelas de meses e protocolo dos dois modelos, com dados sintéticos."""

import json

import numpy as np
import pandas as pd
import pytest

from credit_risk import cards, cards_model


def make_raw(n: int = 1500) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    limit = rng.integers(1, 50, n) * 10_000
    raw = pd.DataFrame({"ID": np.arange(1, n + 1), "LIMIT_BAL": limit})
    raw["SEX"] = rng.integers(1, 3, n)
    raw["EDUCATION"] = rng.integers(1, 5, n)
    raw["MARRIAGE"] = rng.integers(1, 4, n)
    raw["AGE"] = rng.integers(21, 70, n)
    use = rng.uniform(0, 1.1, n)
    late = rng.integers(-2, 4, n)
    for month in cards.MONTHS:
        raw["PAY_0" if month == 1 else f"PAY_{month}"] = late
        raw[f"BILL_AMT{month}"] = (limit * use * rng.uniform(0.8, 1.0, n)).astype(int)
        raw[f"PAY_AMT{month}"] = (limit * 0.05 * rng.uniform(0, 1, n)).astype(int)
    raw["default payment next month"] = (rng.uniform(0, 1, n) < 0.1 + 0.15 * (late > 0)).astype(int)
    return raw


@pytest.fixture(scope="module")
def data():
    return cards.clean(make_raw())


@pytest.fixture
def fast(monkeypatch):
    names = ("logistic", "logistic_weighted")
    monkeypatch.setattr(cards_model, "CANDIDATES", {n: cards_model.CANDIDATES[n] for n in names})
    monkeypatch.setattr(cards_model, "MIN_GROUP", 5)


def test_clean_drops_clients_equal_in_everything_but_the_id():
    raw = make_raw(100)
    copy = raw.iloc[[0]].assign(ID=999)
    assert len(cards.clean(pd.concat([raw, copy]))) == 100


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.drop(columns="PAY_2"), "status_2|PAY_2"),
        (lambda r: r.assign(LIMIT_BAL=0), "limite"),
        (lambda r: r.assign(ID=1), "IDs repetidos"),
        (lambda r: r.assign(AGE=np.nan), "nulos"),
    ],
)
def test_clean_refuses_bad_files(change, message):
    with pytest.raises(cards.CardsError, match=message):
        cards.clean(change(make_raw(50)))


def test_models_never_receive_sensitive_columns_or_target(data):
    for task in cards_model.TASKS:
        X, _ = cards_model.task_xy(data, task)
        assert not set(X.columns) & {*cards.SENSITIVE, cards.TARGET, "client_id"}
        assert X.notna().all().all()
        for column in X.columns:
            assert cards.feature_group(column) in cards.GROUPS


def test_debt_features_ignore_everything_after_june(data):
    """Mudar julho a setembro, e o calote, não pode mudar o que o modelo de endividamento vê."""
    changed = data.copy()
    for month in (1, 2, 3):
        changed[[f"status_{month}", f"bill_{month}", f"paid_{month}"]] = 7
    changed[cards.TARGET] = 1 - changed[cards.TARGET]
    before, _ = cards_model.task_xy(data, "debt")
    after, _ = cards_model.task_xy(changed, "debt")
    pd.testing.assert_frame_equal(before, after)


def test_live_window_has_the_same_columns_as_the_training_window(data):
    train = cards.window_features(data, cards_model.DEBT_TRAIN_WINDOW)
    live = cards.window_features(data, cards_model.DEBT_LIVE_WINDOW)
    assert list(train.columns) == list(live.columns)


def test_split_is_fixed_and_disjoint(data):
    train, test = cards_model.split_ids(data)
    assert not set(train) & set(test)
    assert len(test) == pytest.approx(0.2 * len(data), abs=1)
    assert train.equals(cards_model.split_ids(data)[0])


def test_choice_uses_auc_then_brier():
    scores = {"a": {"auc": 0.7804, "brier": 0.2}, "b": {"auc": 0.7801, "brier": 0.1}}
    assert cards_model.choose(scores) == "b"
    scores["a"]["auc"] = 0.79
    assert cards_model.choose(scores) == "a"


def test_weighted_probability_is_corrected_to_the_base_rate(data):
    X, y = cards_model.task_xy(data, "default")
    model = cards_model.fit("logistic_weighted", X, y)
    p = cards_model.probability("logistic_weighted", model, X, float(y.mean()))
    assert p.mean() == pytest.approx(y.mean(), abs=0.02)


@pytest.mark.parametrize("name", ["logistic", "xgboost"])
def test_reasons_name_the_groups_that_raise_risk(name, data):
    X, y = cards_model.task_xy(data, "default")
    groups = cards_model.contributions(name, cards_model.fit(name, X, y), X)
    assert list(groups.columns) == list(cards.GROUPS)
    reasons = cards_model.main_reasons(groups)
    worst = X["status_0"].idxmax()
    assert "Atraso recente" in reasons[worst]
    assert reasons[(groups <= 0).all(axis=1)].eq("").all()


def test_cv_then_final_opens_the_test_once(data, fast, tmp_path):
    choice = cards_model.run_cv(data, tmp_path / "choice.json")
    assert choice == json.loads((tmp_path / "choice.json").read_text(encoding="utf-8"))
    paths = tmp_path / "results.json", tmp_path / "clients.csv"
    result = cards_model.run_final(data, choice, *paths)
    clients = pd.read_csv(paths[1])
    assert len(clients) == result["test_clients"]
    assert not {"sex", "age", "education", "marriage", "client_id"} & set(clients.columns)
    with pytest.raises(RuntimeError, match="uma vez"):
        cards_model.run_final(data, choice, *paths)


def test_cv_never_touches_the_test_clients(data, fast, tmp_path):
    first = cards_model.run_cv(data, tmp_path / "a.json")
    changed = data.copy()
    _, test = cards_model.split_ids(data)
    changed.loc[test, "bill_1"] = 0
    changed.loc[test, "status_1"] = 8
    assert cards_model.run_cv(changed, tmp_path / "b.json") == first


def test_no_single_feature_looks_like_leakage(data):
    # Nos dados sintéticos, para pegar uma variável nova na hora; e nos reais, pelo que foi gravado.
    X, y = cards_model.task_xy(data, "default")
    assert cards_model.single_feature_auc(X, y).max() < 0.95
    assert cards_model.single_feature_auc(X.assign(leak=y), y).max() > 0.95
    choice = json.loads(cards_model.CHOICE_PATH.read_text(encoding="utf-8"))
    for task in choice["tasks"].values():
        assert max(task["top_single_auc"].values()) < 0.95
