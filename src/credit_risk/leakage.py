"""Detector de vazamento: AUC de cada variável isolada contra o alvo, calculado em SQL.

Uma variável sozinha raramente passa de AUC 0,8 em risco de crédito. Um valor acima
de `AUC_LIMIT` quase sempre indica que a coluna carrega o alvo (ou algo posterior ao
pedido) e não deve entrar no modelo.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import duckdb

AUC_LIMIT = 0.95


@dataclass(frozen=True)
class FeatureAuc:
    feature: str
    auc: float | None
    null_auc: float | None
    non_null: int


def auc_from_scores(
    con: duckdb.DuckDBPyConnection, relation: str, score: str, target: str = "target"
) -> float | None:
    """AUC da expressão SQL `score` contra o alvo, pela fórmula de Mann-Whitney.

    AUC = (R1 - n1 * (n1 + 1) / 2) / (n1 * n0), com R1 a soma dos postos dos
    inadimplentes. É a chance de um inadimplente sorteado ter escore maior que a de
    um adimplente sorteado. Empates recebem o posto médio e linhas com escore nulo
    ficam de fora. Devolve None se faltar uma das duas classes.
    """
    sql = f"""
        WITH scored AS (
            -- a subconsulta calcula o escore (pode ter janela) antes do filtro de nulos
            SELECT y, s FROM (
                SELECT ({target})::INTEGER AS y, ({score})::DOUBLE AS s FROM {relation}
            )
            WHERE s IS NOT NULL AND y IS NOT NULL
        ),
        ranked AS (
            -- posto médio: rank() é o menor posto do empate; soma-se metade do empate
            SELECT y, rank() OVER (ORDER BY s) + (count(*) OVER (PARTITION BY s) - 1) / 2.0 AS r
            FROM scored
        ),
        totals AS (
            SELECT
                count(*) FILTER (WHERE y = 1)::DOUBLE AS n1,
                count(*) FILTER (WHERE y = 0)::DOUBLE AS n0,
                sum(r) FILTER (WHERE y = 1) AS r1
            FROM ranked
        )
        SELECT CASE WHEN n1 = 0 OR n0 = 0 THEN NULL
                    ELSE (r1 - n1 * (n1 + 1) / 2) / (n1 * n0) END
        FROM totals
    """
    return con.execute(sql).fetchone()[0]


def _fold(auc: float | None) -> float | None:
    return None if auc is None else max(auc, 1 - auc)


def single_feature_auc(
    con: duckdb.DuckDBPyConnection, relation: str, feature: str, target: str = "target"
) -> FeatureAuc:
    """AUC dobrado de uma coluna (e do padrão de nulos dela) contra o alvo.

    Dobrar (`max(a, 1 - a)`) faz uma variável que ordena ao contrário contar como
    vazamento do mesmo jeito. Colunas de texto são trocadas pela taxa de
    inadimplência da própria categoria antes do cálculo.
    """
    col = f'"{feature}"'
    types = {row[0]: row[1] for row in con.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()}
    if feature not in types:
        raise KeyError(f"Coluna {feature!r} não existe em {relation}.")
    if types[feature] == "VARCHAR":
        score = (
            f"CASE WHEN {col} IS NULL THEN NULL ELSE avg({target}) OVER (PARTITION BY {col}) END"
        )
    elif types[feature] == "BOOLEAN":
        score = f"{col}::INTEGER"
    else:
        score = col
    non_null, nulls = con.execute(
        f"SELECT count({col}), count(*) - count({col}) FROM {relation}"
    ).fetchone()
    auc = _fold(auc_from_scores(con, relation, score, target)) if non_null else None
    null_auc = None
    if nulls and non_null:
        null_auc = _fold(auc_from_scores(con, relation, f"({col} IS NULL)::INTEGER", target))
    return FeatureAuc(feature=feature, auc=auc, null_auc=null_auc, non_null=non_null)


def feature_auc_report(
    con: duckdb.DuckDBPyConnection,
    relation: str,
    target: str = "target",
    exclude: Sequence[str] = ("client_id",),
) -> list[FeatureAuc]:
    """Aplica `single_feature_auc` a todas as colunas, menos o alvo e as excluídas.

    Ordena do maior para o menor AUC; colunas sem AUC (todas nulas) vão para o fim.
    """
    skip = {target, *exclude}
    columns = [
        row[0]
        for row in con.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()
        if row[0] not in skip
    ]
    report = [single_feature_auc(con, relation, c, target) for c in columns]
    return sorted(report, key=lambda r: (r.auc is None, -(r.auc or 0.0)))


def suspicious_features(report: Sequence[FeatureAuc], limit: float = AUC_LIMIT) -> list[FeatureAuc]:
    """Itens cujo AUC, ou o AUC do padrão de nulos, passa do limite."""
    return [
        r
        for r in report
        if (r.auc is not None and r.auc > limit) or (r.null_auc is not None and r.null_auc > limit)
    ]
