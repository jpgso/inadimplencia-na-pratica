"""Testes das métricas e do bootstrap pareado (ADR-0003)."""

import numpy as np
import pytest

from credit_risk import evaluate, leakage

REF_Y = [0, 0, 1, 1]
REF_SCORES = [0.1, 0.4, 0.35, 0.8]


def width(interval: evaluate.Interval) -> float:
    return interval.upper - interval.lower


def informative_vs_noise(n=2_000, seed=3):
    """Alvo com 10% de positivos, um escore que separa as classes e outro só ruído."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.10).astype(int)
    good = 1 / (1 + np.exp(-(1.5 * y + rng.normal(size=n) - 2)))
    noise = rng.random(n)
    return y, good, noise


def test_reference_case_by_hand():
    # Pares (inadimplente, adimplente): 0,35 > 0,1 sim; 0,35 > 0,4 não; 0,8 > ambos -> 3/4.
    # KS: no corte 0,8, TPR = 0,5 e FPR = 0 -> 0,5.
    # PR-AUC (precisão média): 0,5 x 1 + 0,5 x 2/3.
    # Brier: (0,01 + 0,16 + 0,4225 + 0,04) / 4.
    # Acurácia em 0,5: só 0,35 erra -> 3/4.
    metrics = evaluate.compute_metrics(REF_Y, REF_SCORES)
    assert set(metrics) == set(evaluate.METRIC_NAMES)
    assert metrics["auc"] == pytest.approx(0.75)
    assert metrics["ks"] == pytest.approx(0.5)
    assert metrics["gini"] == pytest.approx(0.5)
    assert metrics["pr_auc"] == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
    assert metrics["brier"] == pytest.approx(0.158125)
    assert metrics["accuracy"] == pytest.approx(0.75)


def test_metric_value_matches_compute_metrics():
    metrics = evaluate.compute_metrics(REF_Y, REF_SCORES)
    for name in evaluate.METRIC_NAMES:
        assert evaluate.metric_value(name, REF_Y, REF_SCORES) == pytest.approx(metrics[name])


def test_metric_value_rejects_unknown_name():
    with pytest.raises(ValueError, match="desconhecida"):
        evaluate.metric_value("f1", REF_Y, REF_SCORES)


def test_accuracy_uses_threshold():
    # Com corte 0,3, só o 0,1 vira "adimplente": acertos em 0,1, 0,35 e 0,8.
    assert evaluate.metric_value("accuracy", REF_Y, REF_SCORES, threshold=0.3) == pytest.approx(
        0.75
    )
    # Com corte 0,9, todos viram "adimplente": acerta só os dois negativos.
    assert evaluate.metric_value("accuracy", REF_Y, REF_SCORES, threshold=0.9) == pytest.approx(0.5)


def test_auc_matches_leakage_auc_from_scores(con, make_table):
    rng = np.random.default_rng(11)
    y = (rng.random(500) < 0.2).astype(int)
    # Escore em [0, 1] (o Brier exige probabilidade) e arredondado para criar empates:
    # os dois cálculos devem tratá-los igual.
    scores = np.round((rng.random(500) + 0.3 * y) / 1.3, 2)
    make_table(
        "test.scored",
        [{"target": int(t), "score": float(s)} for t, s in zip(y, scores, strict=True)],
        types={"target": "INTEGER", "score": "DOUBLE"},
    )
    expected = leakage.auc_from_scores(con, "test.scored", "score")
    assert evaluate.compute_metrics(y, scores)["auc"] == pytest.approx(expected, abs=1e-9)


def test_ks_perfect_and_constant():
    y = [0, 0, 0, 1, 1]
    assert evaluate.ks_statistic(y, [0.1, 0.2, 0.3, 0.8, 0.9]) == pytest.approx(1.0)
    assert evaluate.ks_statistic(y, [0.5] * 5) == pytest.approx(0.0)


def test_gini_is_two_auc_minus_one():
    assert evaluate.gini_from_auc(0.5) == pytest.approx(0.0)
    assert evaluate.gini_from_auc(1.0) == pytest.approx(1.0)
    assert evaluate.gini_from_auc(0.75) == pytest.approx(0.5)
    y, good, _ = informative_vs_noise()
    metrics = evaluate.compute_metrics(y, good)
    assert metrics["gini"] == pytest.approx(2 * metrics["auc"] - 1)


def test_accuracy_warning_mentions_imbalance():
    text = evaluate.ACCURACY_WARNING
    assert "desbalanceada" in text
    assert "8%" in text
    assert "92%" in text
    assert "TCC" in text


def test_majority_class_accuracy():
    y = [1] * 8 + [0] * 92
    assert evaluate.majority_class_accuracy(y) == pytest.approx(0.92)
    # Vale também quando a classe majoritária é a positiva.
    assert evaluate.majority_class_accuracy([1, 1, 1, 0]) == pytest.approx(0.75)


def test_bootstrap_preserves_class_counts():
    y = np.array([1] * 30 + [0] * 170)
    draws = list(evaluate.iter_bootstrap_indices(y, n_boot=50, seed=1))
    assert len(draws) == 50
    for idx in draws:
        assert len(idx) == len(y)
        assert y[idx].sum() == 30
        assert idx.min() >= 0
        assert idx.max() < len(y)
    # Com reposição: algum sorteio repete linhas.
    assert any(len(np.unique(idx)) < len(y) for idx in draws)


def test_bootstrap_indices_are_lazy():
    draws = evaluate.iter_bootstrap_indices([0, 1, 0, 1], n_boot=3)
    assert not isinstance(draws, list | tuple | np.ndarray)
    assert len(list(draws)) == 3


def test_bootstrap_is_deterministic():
    y, good, noise = informative_vs_noise()
    scores = {"good": good, "noise": noise}
    first = evaluate.paired_bootstrap(y, scores, [("good", "noise")], n_boot=100, seed=5)
    second = evaluate.paired_bootstrap(y, scores, [("good", "noise")], n_boot=100, seed=5)
    assert first == second
    other = evaluate.paired_bootstrap(y, scores, [("good", "noise")], n_boot=100, seed=6)
    assert other != first


def test_identical_scores_have_zero_difference():
    y, good, _ = informative_vs_noise()
    result = evaluate.paired_bootstrap(y, {"a": good, "b": good.copy()}, [("a", "b")], n_boot=100)
    for diff in result.differences:
        assert diff.diff == evaluate.Interval(0.0, 0.0, 0.0)


def test_paired_bootstrap_detects_clear_difference():
    y, good, noise = informative_vs_noise()
    result = evaluate.paired_bootstrap(
        y, {"good": good, "noise": noise}, [("good", "noise")], n_boot=200
    )
    assert {d.metric for d in result.differences} == {"auc", "ks", "gini"}
    for diff in result.differences:
        assert (diff.model_a, diff.model_b) == ("good", "noise")
        assert diff.diff.lower > 0
        assert diff.a == result.intervals["good"][diff.metric]
        assert diff.b == result.intervals["noise"][diff.metric]
        assert diff.diff.estimate == pytest.approx(diff.a.estimate - diff.b.estimate)


def test_pairing_narrows_interval():
    rng = np.random.default_rng(9)
    n = 2_000
    y = (rng.random(n) < 0.1).astype(int)
    base = 0.8 * y + rng.normal(size=n)
    close = base + rng.normal(scale=0.1, size=n)
    result = evaluate.paired_bootstrap(
        y, {"base": base, "close": close}, [("base", "close")], metrics=["auc"], n_boot=200
    )
    (diff,) = result.differences
    assert width(diff.diff) < width(diff.a) + width(diff.b)
    # O ganho do pareamento é grande: muito menos que a metade da soma.
    assert width(diff.diff) < 0.5 * (width(diff.a) + width(diff.b))


def test_interval_contains_estimate():
    y, good, noise = informative_vs_noise()
    result = evaluate.paired_bootstrap(
        y,
        {"good": good, "noise": noise},
        [("good", "noise")],
        metrics=["auc", "ks", "gini", "pr_auc", "brier"],
        n_boot=200,
    )
    for by_metric in result.intervals.values():
        for interval in by_metric.values():
            assert interval.lower <= interval.estimate <= interval.upper
    for diff in result.differences:
        assert diff.diff.lower <= diff.diff.estimate <= diff.diff.upper


def test_point_estimate_is_full_sample_metric():
    y, good, noise = informative_vs_noise()
    result = evaluate.paired_bootstrap(y, {"good": good, "noise": noise}, [], n_boot=20)
    assert result.differences == []
    assert result.intervals["good"]["auc"].estimate == pytest.approx(
        evaluate.compute_metrics(y, good)["auc"]
    )


def test_paired_bootstrap_rejects_bad_input():
    y, good, noise = informative_vs_noise()
    with pytest.raises(ValueError, match="desconhecido"):
        evaluate.paired_bootstrap(y, {"good": good}, [("good", "missing")], n_boot=5)
    with pytest.raises(ValueError, match="desconhecida"):
        evaluate.paired_bootstrap(y, {"good": good}, [], metrics=["f1"], n_boot=5)
    with pytest.raises(ValueError, match="tamanho"):
        evaluate.paired_bootstrap(y, {"good": good[:-1]}, [], n_boot=5)


def test_rejects_non_binary_target_and_nan_scores():
    with pytest.raises(ValueError, match="0 e 1"):
        evaluate.compute_metrics([0, 1, 2], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="nulo"):
        evaluate.compute_metrics([0, 1, 1], [0.1, np.nan, 0.3])


def test_constants():
    assert evaluate.METRIC_NAMES == ("auc", "ks", "gini", "pr_auc", "brier", "accuracy")
    assert evaluate.N_BOOTSTRAP == 2000
    assert evaluate.N_BOOTSTRAP_OOF == 1000
