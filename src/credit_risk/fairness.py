"""Auditoria de viés por gênero e idade e o custo de reduzi-lo (ADR-0004).

Uso: python -m credit_risk.fairness

Usa só a validação cruzada dos 80% de treino. Em todos os cenários, os 20% de maior risco recebem
o alerta, então a comparação é sobre quem é alertado, e não sobre quantos.
"""

import argparse
import sys
import warnings

import numpy as np
import pandas as pd
from fairlearn.reductions import EqualizedOdds, ErrorRate, ExponentiatedGradient
from scipy.stats import binom
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict
from xgboost import XGBClassifier, XGBRegressor

from credit_risk import REPORTS_DIR, SEED, benchmark, cards_model, features
from credit_risk.explain import FINAL_COLUMNS, final_scorer

ALERT_SHARE = cards_model.HIGH_RISK_SHARE
AGE_EDGES = (0, 29, 39, 49, 200)
AGE_LABELS = ("Até 29", "30 a 39", "40 a 49", "50 ou mais")
GENDER_LABELS = {"F": "Mulheres", "M": "Homens"}
RELEVANT = 0.05
RESULTS_PATH = REPORTS_DIR / "vies.json"
SCENARIO_LABELS = {
    "final": "Modelo final, sem os quatro dados pessoais",
    "com_genero": "Com gênero",
    "com_idade": "Com idade",
    "com_todos": "Com os quatro",
    "mitigado": "Treinado para aproximar os erros",
}


def groups(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "gender": frame["sex"].map(GENDER_LABELS),
            "age": pd.cut(frame["age"], AGE_EDGES, labels=AGE_LABELS).astype(str),
        },
        index=frame.index,
    )


def encoded(frame: pd.DataFrame, extra: tuple[str, ...]) -> pd.DataFrame:
    """As variáveis do modelo final mais as pedidas; texto vira uma coluna por categoria."""
    added = pd.get_dummies(frame[list(extra)], dtype=float) if extra else pd.DataFrame()
    return pd.concat([frame[FINAL_COLUMNS], added], axis=1)


def mitigated_scorer(sensitive: pd.Series) -> benchmark.Scorer:
    """Mistura de XGBoost que busca taxas de erro parecidas entre os grupos.

    O grupo entra só no treino; para pontuar um cliente novo, ele não é informado. O escore é a
    fração da mistura que recusaria o cliente. Errar um inadimplente custa mais, na mesma razão dos
    pesos de classe.
    """

    def score(X, y, X_valid):
        rate = float(y.mean())
        estimator = cards_model.build("xgboost").named_steps["model"].set_params(n_jobs=1)
        mitigator = ExponentiatedGradient(
            estimator,
            constraints=EqualizedOdds(),
            objective=ErrorRate(costs={"fp": rate, "fn": 1 - rate}),
            eps=0.01,
            max_iter=50,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mitigator.fit(X, y, sensitive_features=sensitive.loc[X.index])
            return np.asarray(mitigator._pmf_predict(X_valid))[:, 1], {}

    return score


def alerts(score: pd.Series, share: float = ALERT_SHARE) -> pd.Series:
    """Marca exatamente a parte de maior risco; empates saem por um sorteio com semente fixa."""
    order = pd.DataFrame(
        {
            "score": score.round(12),
            "tie": pd.Series(
                np.random.default_rng(SEED).permutation(len(score)), index=score.index.sort_values()
            ),
        }
    ).sort_values(["score", "tie"], ascending=False)
    flagged = pd.Series(False, index=score.index)
    flagged.loc[order.index[: round(share * len(score))]] = True
    return flagged


def _rates(count: np.ndarray, hits: np.ndarray) -> np.ndarray:
    """Alerta geral, entre bons e entre inadimplentes; última dimensão: (bons, maus)."""
    overall = hits.sum(axis=-1) / count.sum(axis=-1)
    return np.concatenate([overall[..., None], hits / count], axis=-1)


def _gaps(rates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(paridade, chances iguais) a partir das taxas por grupo, no penúltimo eixo."""
    spread = rates.max(axis=-2) - rates.min(axis=-2)
    return spread[..., 0], np.maximum(spread[..., 1], spread[..., 2])


def audit(y: pd.Series, flagged: list[pd.Series], group: pd.Series, n_boot: int = 1_000) -> dict:
    """Taxas por grupo e as duas diferenças, com intervalo; média das repetições."""
    labels = sorted(group.unique())
    count = np.array([[((group == g) & (y == t)).sum() for t in (0, 1)] for g in labels])
    hits = np.array(
        [[[f[(group == g) & (y == t)].sum() for t in (0, 1)] for g in labels] for f in flagged]
    )
    rates = _rates(count, hits)  # repetição, grupo, medida
    parity, odds = (gap.mean() for gap in _gaps(rates))
    # Sortear clientes com reposição dentro de grupo e alvo equivale a uma binomial em cada célula.
    # A mesma célula usa o mesmo sorteio nas repetições, que avaliam os mesmos clientes.
    rng = np.random.default_rng(SEED)
    uniform = rng.uniform(size=(n_boot, *count.shape))
    draws = np.stack([binom.ppf(uniform, count, h / count) for h in hits], axis=1)
    boot_parity, boot_odds = (gap.mean(axis=1) for gap in _gaps(_rates(count, draws)))

    def interval(values):
        return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]

    mean = rates.mean(axis=0)
    return {
        "groups": [
            {
                "group": g,
                "clients": int(count[i].sum()),
                "default_rate": round(float(count[i, 1] / count[i].sum()), 4),
                "alert_rate": round(float(mean[i, 0]), 4),
                "alert_among_good": round(float(mean[i, 1]), 4),
                "alert_among_bad": round(float(mean[i, 2]), 4),
            }
            for i, g in enumerate(labels)
        ],
        "parity": {"value": round(float(parity), 4), "interval": interval(boot_parity)},
        "equalized_odds": {"value": round(float(odds), 4), "interval": interval(boot_odds)},
        "relevant": bool(max(parity, odds) >= RELEVANT),
    }


def same_volume(y: pd.Series, final: list[pd.Series], other: list[pd.Series], by) -> dict:
    """Compara dois cenários sem depender de sorteio nos empates (análise posterior, ADR-0004).

    O modelo mitigado dá notas grossas: muitos clientes empatam no corte dos 20%. Aqui ele alerta
    todos os empatados, e o modelo final alerta a mesma quantidade, os seus de maior risco.
    """
    flags: dict[str, list[pd.Series]] = {"final": [], "mitigado": []}
    drawn = []
    for ours, theirs in zip(final, other, strict=True):
        theirs = theirs.round(12)
        places = round(ALERT_SHARE * len(theirs))
        cut = theirs.nlargest(places).min()
        flags["mitigado"].append(theirs >= cut)
        flags["final"].append(alerts(ours, float((theirs >= cut).mean())))
        above = int((theirs > cut).sum())
        # Se todos os empatados cabem no alerta, não houve sorteio.
        drawn.append(0.0 if (theirs >= cut).sum() == places else (places - above) / places)
    return {
        "alerts_drawn_at_random": round(float(np.mean(drawn)), 4),
        "alert_share": round(float(np.mean([f.mean() for f in flags["mitigado"]])), 4),
        **{
            name: {
                "precision": round(float(np.mean([y[f].mean() for f in flagged])), 4),
                **{a: audit(y, flagged, by[a]) for a in by},
            }
            for name, flagged in flags.items()
        },
    }


def recoverable(frame: pd.DataFrame) -> dict[str, float]:
    """Quanto do gênero e da idade as variáveis do modelo final deixam adivinhar."""
    X = frame[FINAL_COLUMNS]
    folds = KFold(5, shuffle=True, random_state=SEED)
    options = {"max_depth": 4, "n_estimators": 200, "learning_rate": 0.05, "random_state": SEED}
    male = (frame["sex"] == "M").astype(int)
    gender = cross_val_predict(XGBClassifier(**options), X, male, cv=folds, method="predict_proba")[
        :, 1
    ]
    age = cross_val_predict(XGBRegressor(**options), X, frame["age"], cv=folds)
    return {
        "gender_auc": round(float(roc_auc_score(male, gender)), 4),
        "age_r2": round(float(r2_score(frame["age"], age)), 4),
    }


def run(frame: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    train = benchmark.training_rows(frame)
    y, by = train[features.TARGET], groups(train)
    base = encoded(train, ())
    jobs = {
        "final": (final_scorer, base),
        "com_genero": (final_scorer, encoded(train, ("sex",))),
        "com_idade": (final_scorer, encoded(train, ("age",))),
        "com_todos": (final_scorer, encoded(train, features.SENSITIVE)),
        "mitigado": (mitigated_scorer(by["gender"] + "|" + by["age"]), base),
    }
    scores, _ = benchmark.cross_scores(jobs, y)
    boot = benchmark.bootstrap_auc(scores, y)
    result: dict = {"alert_share": ALERT_SHARE, "scenarios": {}, "recoverable": recoverable(train)}
    for name in jobs:
        flagged = [alerts(part.droplevel(0)) for _, part in scores[name].groupby(level=0)]
        hit = float(np.mean([y[f].mean() for f in flagged]))
        result["scenarios"][name] = {
            "auc": round(float(boot[name][0]), 4),
            "auc_minus_final": benchmark.rounded(benchmark.difference(boot, name, "final")),
            "precision": round(hit, 4),
            **{attribute: audit(y, flagged, by[attribute]) for attribute in by},
        }
    parts = {n: [p.droplevel(0) for _, p in scores[n].groupby(level=0)] for n in scores}
    result["same_volume"] = same_volume(y, parts["final"], parts["mitigado"], by)
    return result, scores


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    try:
        frame = features.load()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    result, _ = run(frame)
    benchmark.write_json(RESULTS_PATH, result)
    for name, block in result["scenarios"].items():
        gaps = {a: block[a]["equalized_odds"]["value"] for a in ("gender", "age")}
        print(name, block["auc"], gaps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
