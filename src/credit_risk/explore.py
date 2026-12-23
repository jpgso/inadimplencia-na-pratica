"""O que há na base: qualidade, alvo e força de cada variável (ADR-0001).

O que olha o alvo usa só os 80% de treino. A conferência de qualidade usa a base inteira.
"""

from pathlib import Path

import duckdb
import pandas as pd

from credit_risk import DATA_DIR, REPORTS_DIR, features, metrics, write_json
from credit_risk.validation import training_rows

LEAK = 0.95  # uma variável sozinha acima disto só pode estar vendo o futuro

# O dicionário da UCI só define -1 (pagou em dia) e 1 a 9 (meses de atraso). O atraso de um mês
# quase só existe em setembro: nos meses anteriores, o registro começa em dois.
QUALITY = """
WITH clean AS (SELECT raw.* FROM raw JOIN clients ON clients.client_id = raw."ID")
SELECT
    (SELECT count(*) FROM raw) AS raw_rows,
    (SELECT count(*) FROM clients) AS clients,
    (SELECT count(*) FROM clean WHERE "EDUCATION" IN (0, 5, 6)) AS undocumented_education,
    (SELECT count(*) FROM clean WHERE "MARRIAGE" = 0) AS undocumented_marriage,
    (SELECT round(avg((status IN (-2, 0))::INT), 4) FROM months) AS undocumented_status_share,
    (SELECT count(*) FROM months WHERE status = 1 AND months_ago = 0) AS one_month_late_september,
    (SELECT count(*) FROM months WHERE status = 1 AND months_ago > 0) AS one_month_late_before
"""


def quality(folder: Path = DATA_DIR) -> dict[str, float]:
    con = duckdb.connect()
    for name in ("bronze/uci", "silver/clients", "silver/months"):
        view = "raw" if name.startswith("bronze") else name.split("/")[1]
        con.read_parquet(str(folder / f"{name}.parquet")).create_view(view)
    relation = con.sql(QUALITY)
    [row] = relation.fetchall()
    return dict(zip(relation.columns, row, strict=True))


def rate_table(group: pd.Series, y: pd.Series) -> dict[str, dict]:
    table = y.groupby(group, observed=True).agg(["size", "mean"])
    return {
        str(name): {"clients": int(row["size"]), "default_rate": round(float(row["mean"]), 4)}
        for name, row in table.iterrows()
    }


def single_auc(X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    values = {}
    for column in X:
        x = X[column]
        ordered = x if pd.api.types.is_numeric_dtype(x) else y.groupby(x).transform("mean")
        area = metrics.auc(y, ordered)
        values[column] = round(max(area, 1 - area), 4)
    return dict(sorted(values.items(), key=lambda item: -item[1]))


def run(train: pd.DataFrame) -> dict:
    y = train[features.TARGET]
    usage = pd.cut(
        train["usage_0"],
        [-float("inf"), 0, 0.3, 0.8, float("inf")],
        labels=["Sem dívida", "Até 30%", "30% a 80%", "Mais de 80%"],
    )
    two_months_late = train["status_0"] == 2
    return {
        "training_clients": len(train),
        "default_rate": round(float(y.mean()), 4),
        "by_late_months": rate_table(train["late_months"].astype(int), y),
        "by_usage": rate_table(usage, y),
        "two_months_late_by_usage": rate_table(usage[two_months_late], y[two_months_late]),
        "single_auc": single_auc(train[list(features.FEATURE_SETS["completo"])], y),
    }


def main() -> None:
    result = {"quality": quality()} | run(training_rows(features.load()))
    strongest, area = next(iter(result["single_auc"].items()))
    if area > LEAK:
        raise SystemExit(f"{strongest} sozinha tem AUC de {area}: procure vazamento.")
    write_json(REPORTS_DIR / "exploracao.json", result)
    print(f"Variável mais forte: {strongest}, com AUC de {area}.")


if __name__ == "__main__":
    main()
