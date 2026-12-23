"""Modelos de inadimplência e de endividamento na base da UCI (ADR-0004).

Uso: python -m credit_risk.cards_model --stage cv | final | details

- **Inadimplência:** com os seis meses de abril a setembro, prevê o calote do mês seguinte.
- **Endividamento:** com abril a junho, prevê quem estará usando 80% ou mais do limite em setembro,
  três meses depois. O alvo é calculado da própria base, e a referência a bater é "quem já estava
  endividado continua". Para o painel, o modelo recebe julho a setembro e olha três meses adiante.

Protocolo: 20% de teste estratificado e separado uma vez; a escolha
usa só a validação cruzada em 5 partes nos outros 80%; o teste é aberto uma única vez, depois que
`configs/modelo_cartoes.json` está gravado.

As probabilidades multiplicam dinheiro na página de perdas, então a calibração importa. Por isso
cada algoritmo concorre com e sem pesos de classe; com pesos, a probabilidade é corrigida pela taxa
do treino. Vence a maior AUC (3 casas); no empate, o menor Brier.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from credit_risk import CONFIGS_DIR, REPORTS_DIR, SEED, cards, evaluate

TEST_SIZE = 0.20
FOLDS = 5
HIGH_RISK_SHARE = 0.20  # os 20% de maior risco (ADR-0004)
MEDIUM_RISK_SHARE = 0.30
CHOICE_PATH = CONFIGS_DIR / "modelo_cartoes.json"
RESULTS_PATH = REPORTS_DIR / "cartoes_resultados.json"
CLIENTS_PATH = REPORTS_DIR / "cartoes_clientes.csv"
MIN_GROUP = 100  # nenhum agregado publicado com menos clientes que isto

DEFAULT_WINDOW = (1, 2, 3, 4, 5, 6)
DEBT_TRAIN_WINDOW = (4, 5, 6)  # junho, maio, abril: prevê setembro
DEBT_LIVE_WINDOW = (1, 2, 3)  # setembro, agosto, julho: olha três meses adiante
TASKS = ("default", "debt")
CANDIDATES = {
    "logistic": ("logistic", False),
    "logistic_weighted": ("logistic", True),
    "xgboost": ("xgboost", False),
    "xgboost_weighted": ("xgboost", True),
}
CANDIDATE_LABELS = {
    "logistic": "Regressão Logística",
    "logistic_weighted": "Regressão Logística com pesos",
    "xgboost": "XGBoost",
    "xgboost_weighted": "XGBoost com pesos",
}


def task_xy(data: pd.DataFrame, task: str) -> tuple[pd.DataFrame, pd.Series]:
    if task == "default":
        return cards.window_features(data, DEFAULT_WINDOW), data[cards.TARGET]
    if task == "debt":
        target = (cards.usage(data) >= cards.INDEBTED_USAGE).astype(int).rename("indebted")
        return cards.window_features(data, DEBT_TRAIN_WINDOW), target
    raise KeyError(task)


def split_ids(data: pd.DataFrame) -> tuple[pd.Index, pd.Index]:
    """Ids de treino e de teste; os mesmos nas duas tarefas."""
    train, test = train_test_split(
        data.index, test_size=TEST_SIZE, stratify=data[cards.TARGET], random_state=SEED
    )
    return train.sort_values(), test.sort_values()


def build(name: str) -> Pipeline:
    kind, _ = CANDIDATES[name]
    if kind == "logistic":
        # Valores muito assimétricos: a posição na distribuição do treino evita que poucos
        # clientes com faturas enormes dominem os coeficientes.
        steps = [
            (
                "scale",
                QuantileTransformer(
                    n_quantiles=200, output_distribution="normal", random_state=SEED
                ),
            ),
            ("model", LogisticRegression(C=0.1, max_iter=2000)),
        ]
    else:
        model = XGBClassifier(
            tree_method="hist",
            max_depth=4,
            n_estimators=250,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.5,
            min_child_weight=10,
            reg_lambda=1.0,
            n_jobs=-1,
            random_state=SEED,
            verbosity=0,
        )
        steps = [("model", model)]
    return Pipeline(steps)


def prior_correction(scores: np.ndarray, positive_rate: float) -> np.ndarray:
    """Desfaz os pesos de classe balanceados: `s·r / (s·r + 1 − s)`, com `r = taxa / (1 − taxa)`."""
    if not 0 < positive_rate < 1:
        raise ValueError(f"A taxa de inadimplência fica em (0, 1); recebido {positive_rate}.")
    weighted = np.asarray(scores, dtype=np.float64) * (positive_rate / (1 - positive_rate))
    return weighted / (weighted + 1 - np.asarray(scores, dtype=np.float64))


def fit(name: str, X: pd.DataFrame, y: pd.Series) -> Pipeline:
    weights = compute_sample_weight("balanced", y) if CANDIDATES[name][1] else None
    return build(name).fit(X, y, model__sample_weight=weights)


def probability(name: str, model: Pipeline, X: pd.DataFrame, rate: float) -> np.ndarray:
    """Probabilidade de cada cliente; com pesos de classe, corrigida pela taxa do treino."""
    raw = model.predict_proba(X)[:, 1]
    if CANDIDATES[name][1]:
        return np.asarray(prior_correction(raw, rate))
    return raw


def out_of_fold(name: str, X: pd.DataFrame, y: pd.Series) -> pd.Series:
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    result = pd.Series(np.nan, index=X.index, name=name)
    for train, valid in folds.split(X, y):
        model = fit(name, X.iloc[train], y.iloc[train])
        result.iloc[valid] = probability(name, model, X.iloc[valid], float(y.iloc[train].mean()))
    return result


def choose(scores: dict[str, dict[str, float]]) -> str:
    return min(scores, key=lambda n: (-round(scores[n]["auc"], 3), scores[n]["brier"]))


def single_feature_auc(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """AUC de cada variável sozinha: acima de 0,95 seria sinal de vazamento."""
    values = {c: roc_auc_score(y, X[c]) for c in X.columns}
    return pd.Series({c: max(v, 1 - v) for c, v in values.items()}).sort_values(ascending=False)


def _rounded(values: dict[str, float]) -> dict[str, float]:
    return {key: round(float(value), 4) for key, value in values.items()}


def run_cv(data: pd.DataFrame, path: Path = CHOICE_PATH) -> dict:
    train_ids, _ = split_ids(data)
    train = data.loc[train_ids]
    result: dict = {"seed": SEED, "test_size": TEST_SIZE, "tasks": {}}
    for task in TASKS:
        X, y = task_xy(train, task)
        oof = {name: out_of_fold(name, X, y) for name in CANDIDATES}
        scores = {
            name: _rounded(evaluate.compute_metrics(y, values)) for name, values in oof.items()
        }
        chosen = choose(scores)
        block = {
            "chosen": chosen,
            "cv": scores,
            "positive_rate": round(float(y.mean()), 6),
            "high_threshold": float(oof[chosen].quantile(1 - HIGH_RISK_SHARE)),
            "medium_threshold": float(
                oof[chosen].quantile(1 - HIGH_RISK_SHARE - MEDIUM_RISK_SHARE)
            ),
            "top_single_auc": _rounded(single_feature_auc(X, y).head(3).to_dict()),
        }
        if task == "default":
            # Quanto custaria, em AUC, deixar de fora gênero, idade, escolaridade e estado civil.
            extra = X.join(train[list(cards.SENSITIVE)].astype(float))
            block["cv_with_sensitive"] = _rounded(
                evaluate.compute_metrics(y, out_of_fold(chosen, extra, y))
            )
        else:
            block["cv_baseline_auc"] = round(float(roc_auc_score(y, X["usage_0"])), 4)
        result["tasks"][task] = block
    _write(path, result)
    return result


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def risk_band(values: pd.Series, block: dict) -> pd.Series:
    bands = np.select(
        [values >= block["high_threshold"], values >= block["medium_threshold"]],
        ["alto", "médio"],
        "baixo",
    )
    return pd.Series(bands, index=values.index, name="band")


def calibration_table(y: pd.Series, p: pd.Series, bins: int = 10) -> list[dict]:
    """Previsto contra observado, em faixas com o mesmo número de clientes."""
    groups = pd.qcut(p.rank(method="first"), bins, labels=False)
    table = pd.DataFrame({"p": p, "y": y, "g": groups}).groupby("g")
    return [
        {
            "bin": int(g) + 1,
            "clients": len(part),
            "predicted": round(float(part["p"].mean()), 4),
            "observed": round(float(part["y"].mean()), 4),
        }
        for g, part in table
        if len(part) >= MIN_GROUP
    ]


def contributions(name: str, model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Contribuição de cada grupo de variáveis para o risco, em log-chance, somada por cliente."""
    estimator = model.named_steps["model"]
    if CANDIDATES[name][0] == "xgboost":
        import xgboost

        values = estimator.get_booster().predict(xgboost.DMatrix(X), pred_contribs=True)[:, :-1]
    else:
        # Modelo linear nos valores transformados, cuja média no treino é próxima de zero.
        values = model.named_steps["scale"].transform(X) * estimator.coef_[0]
    frame = pd.DataFrame(np.asarray(values), index=X.index, columns=X.columns)
    return frame.T.groupby(cards.feature_group).sum().T[list(cards.GROUPS)]


def main_reasons(groups: pd.DataFrame, k: int = 2) -> pd.Series:
    """Os `k` grupos que mais aumentam o risco de cada cliente; vazio se nenhum aumenta."""

    def pick(row: pd.Series) -> str:
        top = row[row > 0].nlargest(k).index
        return "; ".join(cards.GROUPS[g] for g in top)

    return groups.apply(pick, axis=1).rename("reasons")


def group_audit(data: pd.DataFrame, y: pd.Series, flagged: pd.Series) -> dict:
    """Taxas de alerta por gênero e idade: o modelo não usa nenhum dos dois, mas pode diferir."""
    attributes = {
        "gender": data["sex"].map({1: "Homens", 2: "Mulheres"}),
        "age": pd.cut(
            data["age"], [0, 29, 39, 49, 200], labels=["Até 29", "30 a 39", "40 a 49", "50 ou mais"]
        ).astype(str),
    }
    result = {}
    for attribute, labels in attributes.items():
        result[attribute] = [
            {
                "group": str(label),
                "clients": len(index),
                "default_rate": round(float(y[index].mean()), 4),
                "flagged_rate": round(float(flagged[index].mean()), 4),
                "flagged_among_good": round(float(flagged[index][y[index] == 0].mean()), 4),
            }
            for label, index in labels.groupby(labels).groups.items()
            if len(index) >= MIN_GROUP
        ]
    return result


def new_case_scores(X: pd.DataFrame, y: pd.Series, p: pd.Series, flagged: pd.Series) -> dict:
    """O acerto entre quem ainda não estava endividado: é o grupo "pode ficar endividado"."""
    new = X["usage_0"] < cards.INDEBTED_USAGE
    return {
        "clients": int(new.sum()),
        "positive_rate": round(float(y[new].mean()), 4),
        "auc": round(float(roc_auc_score(y[new], p[new])), 4),
        "baseline_auc": round(float(roc_auc_score(y[new], X["usage_0"][new])), 4),
        "flagged_clients": int((new & flagged).sum()),
        "precision": round(float(y[new & flagged].mean()), 4),
        "recall": round(float(flagged[new & (y == 1)].mean()), 4),
    }


def add_details(data: pd.DataFrame, choice: dict, path: Path = RESULTS_PATH) -> dict:
    """Acrescenta ao resultado já publicado o acerto nos casos novos (achado da revisão).

    Refaz o mesmo ajuste, com a mesma semente, e confere que a AUC é a publicada. Nada é escolhido
    aqui: modelo e limiar vêm de `configs/modelo_cartoes.json`.
    """
    result = json.loads(path.read_text(encoding="utf-8"))
    train_ids, test_ids = split_ids(data)
    block, entry = choice["tasks"]["debt"], result["tasks"]["debt"]
    X_train, y_train = task_xy(data.loc[train_ids], "debt")
    X_test, y_test = task_xy(data.loc[test_ids], "debt")
    model = fit(block["chosen"], X_train, y_train)
    values = probability(block["chosen"], model, X_test, float(y_train.mean()))
    p = pd.Series(values, index=X_test.index)
    if abs(roc_auc_score(y_test, p) - entry["metrics"]["auc"]) > 0.0005:
        raise RuntimeError("O modelo refeito não reproduz a AUC publicada.")
    entry["new_cases"] = new_case_scores(X_test, y_test, p, p >= block["high_threshold"])
    _write(path, result)
    return result


def run_final(
    data: pd.DataFrame,
    choice: dict,
    results_path: Path = RESULTS_PATH,
    clients_path: Path = CLIENTS_PATH,
) -> dict:
    """Ajusta os escolhidos nos 80% e abre o teste. Recusa abrir de novo."""
    if results_path.exists():
        raise RuntimeError(
            f"O teste já foi aberto ({results_path.name}). Ele não escolhe nada e só abre uma vez."
        )
    train_ids, test_ids = split_ids(data)
    train, test = data.loc[train_ids], data.loc[test_ids]
    result: dict = {
        "source": cards.SOURCE_URL,
        "train_clients": len(train),
        "test_clients": len(test),
        "tasks": {},
    }
    shown = {}
    for task in TASKS:
        block = choice["tasks"][task]
        name = block["chosen"]
        X_train, y_train = task_xy(train, task)
        X_test, y_test = task_xy(test, task)
        rate = float(y_train.mean())
        model = fit(name, X_train, y_train)
        p = pd.Series(probability(name, model, X_test, rate), index=X_test.index)
        flagged = p >= block["high_threshold"]
        boot = evaluate.paired_bootstrap(
            y_test, {"model": p}, pairs=(), metrics=("auc", "ks", "gini")
        )
        entry = {
            "chosen": name,
            "metrics": _rounded(evaluate.compute_metrics(y_test, p)),
            "intervals": {
                metric: [round(i.lower, 4), round(i.upper, 4)]
                for metric, i in boot.intervals["model"].items()
            },
            "positive_rate": round(float(y_test.mean()), 4),
            "flagged_clients": int(flagged.sum()),
            "flagged_share": round(float(flagged.mean()), 4),
            "precision": round(float(y_test[flagged].mean()), 4),
            "recall": round(float(flagged[y_test == 1].mean()), 4),
            "calibration": calibration_table(y_test, p),
        }
        if task == "default":
            entry["audit"] = group_audit(test, y_test, flagged)
            shown["default_probability"] = p
            shown["band"] = risk_band(p, block)
            shown["reasons"] = main_reasons(contributions(name, model, X_test))
        else:
            entry["baseline_auc"] = round(float(roc_auc_score(y_test, X_test["usage_0"])), 4)
            entry["new_cases"] = new_case_scores(X_test, y_test, p, flagged)
            live = cards.window_features(test, DEBT_LIVE_WINDOW)
            shown["debt_probability"] = pd.Series(
                probability(name, model, live, rate), index=live.index
            )
        result["tasks"][task] = entry
    write_clients(test, shown, clients_path)
    _write(results_path, result)
    return result


def write_clients(test: pd.DataFrame, shown: dict[str, pd.Series], path: Path) -> None:
    """A lista do painel: só clientes do teste, sem gênero, idade, escolaridade ou estado civil."""
    table = pd.DataFrame(
        {
            "client": [f"C{i:05d}" for i in range(1, len(test) + 1)],
            "credit_limit": test["credit_limit"],
            "balance": test["bill_1"].clip(lower=0),
            "usage": cards.usage(test).round(4),
            "late_months": (test[[f"status_{m}" for m in cards.MONTHS]] > 0).sum(axis=1),
            "current_delay": test["status_1"].clip(lower=0),
            "mean_payment": test[[f"paid_{m}" for m in cards.MONTHS]].mean(axis=1).round(0),
            "defaulted": test[cards.TARGET],
            "default_probability": shown["default_probability"].round(4),
            "debt_probability": shown["debt_probability"].round(4),
            "band": shown["band"],
            "reasons": shown["reasons"],
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("cv", "final", "details"), required=True)
    stage = parser.parse_args(argv).stage
    try:
        data = cards.load()
        if stage == "cv":
            result = run_cv(data)
        else:
            choice = json.loads(CHOICE_PATH.read_text(encoding="utf-8"))
            result = (run_final if stage == "final" else add_details)(data, choice)
    except (cards.CardsError, RuntimeError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
