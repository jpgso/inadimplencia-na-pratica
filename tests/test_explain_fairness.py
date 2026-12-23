import numpy as np
import pandas as pd
import pytest

from credit_risk import explain, fairness


def test_stability_counts_common_features():
    a = pd.Series([4.0, 3, 2, 1], index=list("abcd"))
    b = pd.Series([4.0, 3, 2, 1], index=list("abdc"))
    result = explain.stability([a, b], top=3)
    assert result["mean_overlap"] == pytest.approx(2 / 3, abs=1e-4)
    assert result["mean_rank_correlation"] == pytest.approx(0.8)


def test_inverted_variables_are_reported():
    points = pd.DataFrame(
        {
            "variable": ["a", "a", "a", "b", "b"],
            "bin": ["1", "2", "Ausente", "1", "2"],
            "woe": [-1.0, 1.0, 0.0, -1.0, 1.0],
            "points": [30, 10, 20, 5, 25],
        }
    )
    assert explain.inverted_variables(points) == ["a"]


def test_shap_is_exact_for_the_final_model():
    from credit_risk import cards_model

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 3)), columns=["a", "b", "c"])
    y = (X["a"] + rng.normal(size=600) > 0).astype(int)
    values, _, error = explain.shap_values(cards_model.fit("xgboost", X, y), X)
    assert error < 1e-4
    assert explain.importance(values).index[0] == "a"


def test_alert_share_is_exact_even_with_ties():
    score = pd.Series([0.5] * 10, index=range(10))
    assert fairness.alerts(score, 0.2).sum() == 2
    ranked = pd.Series(np.arange(10) / 10, index=range(10))
    assert list(fairness.alerts(ranked, 0.2)[lambda s: s].index) == [8, 9]


def test_audit_measures_both_gaps():
    # Grupo A: alerta em 2 de 10 bons e 6 de 10 maus. Grupo B: 1 de 10 e 3 de 10.
    rows = [("A", 0, 2), ("A", 1, 6), ("B", 0, 1), ("B", 1, 3)]
    group = pd.Series([g for g, _, _ in rows for _ in range(10)])
    y = pd.Series([t for _, t, _ in rows for _ in range(10)])
    flag = pd.Series([i < n for _, _, n in rows for i in range(10)])
    result = fairness.audit(y, [flag, flag], group, n_boot=200)
    assert result["parity"]["value"] == pytest.approx(0.4 - 0.2)
    assert result["equalized_odds"]["value"] == pytest.approx(0.6 - 0.3)
    low, high = result["equalized_odds"]["interval"]
    assert low < 0.3 < high
    assert result["relevant"]


def test_scenarios_differ_only_in_the_personal_data(gold):
    extra = set(fairness.encoded(gold, ("sex",))) - set(fairness.encoded(gold, ()))
    assert extra and all(c.startswith("sex_") for c in extra)
    assert list(fairness.encoded(gold, ())) == explain.FINAL_COLUMNS
