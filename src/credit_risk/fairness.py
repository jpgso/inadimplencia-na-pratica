"""Auditoria de viés por gênero e idade e o custo de reduzi-lo (ADR-0004).

Em todos os cenários, os 20% de maior risco recebem o alerta: a comparação é sobre quem é alertado,
e não sobre quantos.
"""

import warnings

import numpy as np
import pandas as pd
from fairlearn.reductions import EqualizedOdds, ErrorRate, ExponentiatedGradient
from scipy.stats import binom
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict
from xgboost import XGBClassifier, XGBRegressor

from credit_risk import REPORTS_DIR, SEED, features, final_model, metrics, write_json
from credit_risk.decision import ALERT_SHARE
from credit_risk.validation import Scorer, cross_scores, training_rows

AGES = {"Até 29": 29, "30 a 39": 39, "40 a 49": 49, "50 ou mais": 200}
RELEVANT = 0.05
SCENARIOS = {
    "com_genero": ("sex",),
    "com_idade": ("age",),
    "com_todos": features.SENSITIVE,
}


def groups(frame: pd.DataFrame) -> dict[str, pd.Series]:
    ages = pd.cut(frame["age"], [0, *AGES.values()], labels=list(AGES)).astype(str)
    return {"gender": frame["sex"].map({"F": "Mulheres", "M": "Homens"}), "age": ages}


def with_personal_data(frame: pd.DataFrame, extra: tuple[str, ...]) -> pd.DataFrame:
    """As variáveis do modelo final mais as pedidas; texto vira uma coluna por categoria."""
    return frame[final_model.COLUMNS].join(pd.get_dummies(frame[list(extra)], dtype=float))


def mitigated(sensitive: pd.Series) -> Scorer:
    """Mistura de modelos treinada para dar taxas de erro parecidas entre os grupos.

    O grupo só entra no treino: para pontuar um cliente novo, ele não é informado. O escore é a
    parte da mistura que alertaria o cliente.
    """

    def score(X, y, X_valid):
        rate = float(y.mean())
        search = ExponentiatedGradient(
            final_model.build(list(X)),
            constraints=EqualizedOdds(),
            objective=ErrorRate(costs={"fp": rate, "fn": 1 - rate}),
            eps=0.01,
            max_iter=50,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X, y, sensitive_features=sensitive.loc[X.index])
            # `predict` sorteia um modelo da mistura por cliente. A proporção só sai por aqui.
            return np.asarray(search._pmf_predict(X_valid))[:, 1], {}

    return score


def alerts(score: np.ndarray, share: float = ALERT_SHARE) -> np.ndarray:
    """Marca a parte pedida, do maior risco para o menor; empate sai por sorteio de semente fixa."""
    lottery = np.random.default_rng(SEED).permutation(len(score))
    flagged = np.zeros(len(score), dtype=bool)
    flagged[np.lexsort((lottery, -np.round(score, 12)))[: round(share * len(score))]] = True
    return flagged


def audit(y: np.ndarray, flagged: np.ndarray, group: pd.Series, n_boot: int = 1_000) -> dict:
    """Taxas de alerta por grupo, média das repetições (`flagged` tem uma linha por repetição)."""
    names = sorted(group.unique())
    cells = [[(group.to_numpy() == g) & (y == target) for target in (0, 1)] for g in names]
    count = np.array([[cell.sum() for cell in row] for row in cells])
    hits = np.array([[[f[cell].sum() for cell in row] for row in cells] for f in flagged])

    def gaps(hits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Maior menos menor grupo: no alerta geral e na pior das duas taxas de erro."""
        overall = hits.sum(axis=-1) / count.sum(axis=-1)
        spread = np.ptp(hits / count, axis=-2).max(axis=-1)
        return np.ptp(overall, axis=-1), spread

    # Sortear clientes com reposição dentro de grupo e alvo equivale a uma binomial por célula. O
    # sorteio de cada célula é o mesmo nas repetições, que avaliam os mesmos clientes.
    uniform = np.random.default_rng(SEED).uniform(size=(n_boot, *count.shape))
    draws = np.stack([binom.ppf(uniform, count, h / count) for h in hits], axis=1)
    parity, odds = (
        {"value": round(float(value.mean()), 4), "interval": metrics.interval(boot.mean(axis=1))}
        for value, boot in zip(gaps(hits), gaps(draws), strict=True)
    )
    mean = hits.mean(axis=0)
    return {
        "groups": {
            g: {
                "clients": int(count[i].sum()),
                "default_rate": round(float(count[i, 1] / count[i].sum()), 4),
                "alert_rate": round(float(mean[i].sum() / count[i].sum()), 4),
                "alert_among_good": round(float(mean[i, 0] / count[i, 0]), 4),
                "alert_among_bad": round(float(mean[i, 1] / count[i, 1]), 4),
            }
            for i, g in enumerate(names)
        },
        "parity": parity,
        "equalized_odds": odds,
        "relevant": max(parity["value"], odds["value"]) >= RELEVANT,
    }


def calibration(score: np.ndarray, group: pd.Series) -> dict[str, float]:
    mean = pd.Series(score.mean(axis=0), index=group.index).groupby(group).mean()
    return {str(name): round(float(value), 4) for name, value in mean.items()}


def recoverable(frame: pd.DataFrame) -> dict[str, float]:
    """Quanto do gênero e da idade as variáveis do modelo final deixam adivinhar."""
    X, male = frame[final_model.COLUMNS], (frame["sex"] == "M").astype(int)
    options = {"max_depth": 4, "n_estimators": 200, "learning_rate": 0.05, "random_state": SEED}
    split = KFold(5, shuffle=True, random_state=SEED)
    gender = cross_val_predict(XGBClassifier(**options), X, male, cv=split, method="predict_proba")
    age = cross_val_predict(XGBRegressor(**options), X, frame["age"], cv=split)
    return {
        "gender_auc": round(metrics.auc(male, gender[:, 1]), 4),
        "age_r2": round(float(r2_score(frame["age"], age)), 4),
    }


def same_volume(y: np.ndarray, final: np.ndarray, other: np.ndarray, by: dict) -> dict:
    """Modelo final e mitigado com o mesmo número de alertas, sem sorteio nos empates (ADR-0004).

    O mitigado dá notas grossas, com muitos clientes empatados no corte dos 20%. Aqui ele alerta
    todos os empatados, e o final alerta a mesma quantidade.
    """
    places = round(ALERT_SHARE * len(y))
    theirs = np.array([p >= np.sort(p)[-places] for p in np.round(other, 12)])
    ours = np.array([alerts(p, f.mean()) for p, f in zip(final, theirs, strict=True)])
    return {
        "alert_share": round(float(theirs.mean()), 4),
        **{
            name: {"precision": round(float(np.mean([y[f].mean() for f in flagged])), 4)}
            | {attribute: audit(y, flagged, group) for attribute, group in by.items()}
            for name, flagged in (("final", ours), ("mitigado", theirs))
        },
    }


def run(train: pd.DataFrame, n_boot: int = metrics.N_BOOTSTRAP) -> dict:
    y, by = train[features.TARGET], groups(train)
    base = train[final_model.COLUMNS]
    jobs = {"final": (final_model.scorer(), base)}
    for name, extra in SCENARIOS.items():
        jobs[name] = (final_model.scorer(), with_personal_data(train, extra))
    jobs["mitigado"] = (mitigated(by["gender"] + by["age"]), base)
    scores, _ = cross_scores(jobs, y)
    boot = metrics.bootstrap_auc(scores, y, n_boot)
    target, values = y.to_numpy(), {n: scores[n].to_numpy().reshape(-1, len(y)) for n in scores}
    scenarios = {}
    for name, score in values.items():
        flagged = np.array([alerts(p) for p in score])
        scenarios[name] = {
            "auc": round(float(boot[name][0]), 4),
            "auc_minus_final": metrics.rounded(metrics.difference(boot, name, "final")),
        } | {attribute: audit(target, flagged, group) for attribute, group in by.items()}
    return {
        "alert_share": ALERT_SHARE,
        "relevant_gap": RELEVANT,
        "scenarios": scenarios,
        "mean_chance": {a: calibration(values["final"], group) for a, group in by.items()},
        "recoverable": recoverable(train),
        "same_volume": same_volume(target, values["final"], values["mitigado"], by),
    }


def main() -> None:
    result = run(training_rows(features.load()))
    write_json(REPORTS_DIR / "vies.json", result)
    for name, block in result["scenarios"].items():
        gaps = {a: block[a]["equalized_odds"]["value"] for a in ("gender", "age")}
        print(name, block["auc"], gaps)


if __name__ == "__main__":
    main()
