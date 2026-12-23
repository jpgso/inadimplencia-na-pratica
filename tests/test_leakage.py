import pytest

from credit_risk.leakage import (
    AUC_LIMIT,
    FeatureAuc,
    auc_from_scores,
    feature_auc_report,
    single_feature_auc,
    suspicious_features,
)


@pytest.fixture
def scores(make_table):
    """Cria `t(score, target)` a partir de duas listas do mesmo tamanho."""

    def _make(score_values, target_values):
        rows = [{"score": s, "target": y} for s, y in zip(score_values, target_values, strict=True)]
        make_table("t", rows, types={"score": "DOUBLE", "target": "INTEGER"})

    return _make


def test_auc_perfect_separation(con, scores):
    # Os dois inadimplentes (3 e 4) ficam acima dos dois adimplentes (1 e 2): AUC = 1.
    scores([1, 2, 3, 4], [0, 0, 1, 1])
    assert auc_from_scores(con, "t", "score") == pytest.approx(1.0)


def test_auc_known_value(con, scores):
    # Postos: 0.1->1, 0.35->2, 0.4->3, 0.8->4. Inadimplentes: 0.35 e 0.8, R1 = 2 + 4 = 6.
    # AUC = (6 - 2*3/2) / (2*2) = 3/4 = 0.75.
    scores([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1])
    assert auc_from_scores(con, "t", "score") == pytest.approx(0.75)


def test_auc_with_ties_uses_average_rank(con, scores):
    # Os dois 2 empatam nos postos 2 e 3 e recebem 2,5. Inadimplentes: 2 e 3, R1 = 2,5 + 4 = 6,5.
    # AUC = (6,5 - 3) / 4 = 0,875.
    scores([1, 2, 2, 3], [0, 0, 1, 1])
    assert auc_from_scores(con, "t", "score") == pytest.approx(0.875)


def test_auc_constant_score_is_half(con, scores):
    # Quatro empates: posto médio 2,5 para todos. R1 = 5, AUC = (5 - 3) / 4 = 0,5.
    scores([7, 7, 7, 7], [0, 0, 1, 1])
    assert auc_from_scores(con, "t", "score") == pytest.approx(0.5)


@pytest.mark.parametrize("target_values", [[0, 0, 0], [1, 1, 1]])
def test_auc_is_none_with_single_class(con, scores, target_values):
    scores([1, 2, 3], target_values)
    assert auc_from_scores(con, "t", "score") is None


def test_auc_ignores_null_scores(con, scores):
    # Sem as linhas nulas sobra a separação perfeita; se elas contassem, o AUC mudaria.
    scores([1, None, 2, 3, None, 4], [0, 1, 0, 1, 0, 1])
    assert auc_from_scores(con, "t", "score") == pytest.approx(1.0)


def test_auc_accepts_sql_expression(con, scores):
    scores([1, 2, 3, 4], [0, 0, 1, 1])
    assert auc_from_scores(con, "t", "-score") == pytest.approx(0.0)


def test_single_feature_auc_folds_inverted_ordering(con, scores):
    # Escores [4, 3, 2, 1] dão AUC bruto 0; dobrado, max(0, 1 - 0) = 1.
    scores([4, 3, 2, 1], [0, 0, 1, 1])
    result = single_feature_auc(con, "t", "score")
    assert isinstance(result, FeatureAuc)
    assert result.feature == "score"
    assert result.auc == pytest.approx(1.0)
    assert result.non_null == 4


def test_single_feature_auc_for_text_column(con, make_table):
    # 'a' tem taxa 0 e 'b' tem taxa 1: a troca pela taxa separa tudo, AUC = 1.
    rows = [{"cat": c, "target": y} for c, y in [("a", 0), ("a", 0), ("b", 1), ("b", 1)]]
    make_table("t", rows)
    assert single_feature_auc(con, "t", "cat").auc == pytest.approx(1.0)


def test_text_column_with_nulls_ignores_null_rows(con, make_table):
    rows = [{"cat": c, "target": y} for c, y in [("a", 0), ("a", 0), ("b", 1), ("b", 1), (None, 0)]]
    make_table("t", rows, types={"cat": "VARCHAR"})
    result = single_feature_auc(con, "t", "cat")
    assert result.auc == pytest.approx(1.0)
    assert result.non_null == 4


def test_null_pattern_leak_is_detected(con, make_table):
    # Valor presente só quando o alvo é 0: o indicador de nulo separa as classes, null_auc = 1.
    rows = [{"x": 5.0 if y == 0 else None, "target": y} for y in [0, 0, 0, 1, 1]]
    make_table("t", rows, types={"x": "DOUBLE"})
    result = single_feature_auc(con, "t", "x")
    assert result.null_auc == pytest.approx(1.0)
    assert result.non_null == 3


def test_null_auc_is_none_without_nulls(con, scores):
    scores([1, 2, 3, 4], [0, 0, 1, 1])
    assert single_feature_auc(con, "t", "score").null_auc is None


def test_all_null_column_has_no_auc(con, make_table):
    rows = [{"x": None, "target": y} for y in [0, 1, 0, 1]]
    make_table("t", rows, types={"x": "DOUBLE"})
    result = single_feature_auc(con, "t", "x")
    assert result.auc is None
    assert result.null_auc is None
    assert result.non_null == 0


def test_report_excludes_id_and_target_and_is_sorted(con, make_table):
    rows = [
        {"client_id": i, "weak": w, "strong": s, "target": y}
        for i, (w, s, y) in enumerate(
            [(1, 1, 0), (2, 2, 0), (3, 3, 1), (1, 4, 1), (2, 5, 0), (3, 6, 1)]
        )
    ]
    make_table("t", rows)
    report = feature_auc_report(con, "t")
    assert [r.feature for r in report] == ["strong", "weak"]
    assert report[0].auc >= report[1].auc


def test_report_puts_columns_without_auc_last(con, make_table):
    rows = [{"empty": None, "x": float(i), "target": i % 2} for i in range(6)]
    make_table("t", rows, types={"empty": "DOUBLE"})
    report = feature_auc_report(con, "t", exclude=())
    assert [r.feature for r in report] == ["x", "empty"]


def test_suspicious_features_flags_leaky_column_only(con, make_table):
    # 200 linhas: leak = alvo + ruído pequeno (< 0,5, não troca a ordem); honest alterna
    # com período 4, independente do alvo (que alterna com período 2): AUC = 0,5.
    rows = []
    for i in range(200):
        y = i % 2
        rows.append(
            {
                "client_id": i,
                "leak": y + (i % 7) / 20,
                "honest": (i // 2) % 2,
                "target": y,
            }
        )
    make_table("t", rows)
    flagged = {r.feature for r in suspicious_features(feature_auc_report(con, "t"))}
    assert flagged == {"leak"}


def test_suspicious_features_flags_null_pattern(con, make_table):
    rows = [{"x": 1.0 if y == 0 else None, "target": y} for y in [0, 1] * 10]
    make_table("t", rows, types={"x": "DOUBLE"})
    flagged = suspicious_features(feature_auc_report(con, "t", exclude=()))
    assert [r.feature for r in flagged] == ["x"]


def test_auc_limit_is_095():
    assert AUC_LIMIT == 0.95
