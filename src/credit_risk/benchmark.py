"""Cinco modelos, três conjuntos de variáveis e as respostas de H1 e H2 (ADR-0002 e ADR-0003)."""

import json

import numpy as np
import pandas as pd

from credit_risk import DATA_DIR, REPORTS_DIR, SEED, features, hypotheses, metrics, write_json
from credit_risk.data import write_table
from credit_risk.models import FREE_SCORECARD, MODELS, TRADITIONAL
from credit_risk.validation import FOLDS, INNER_FOLDS, REPEATS, cross_scores, training_rows, tuned

SETS = ("cadastral", "cadastral_ultimo_mes", "completo")
MACHINE_LEARNING = "xgboost"  # representa o machine learning na H1
SCORES_PATH = DATA_DIR / "predictions" / "benchmark.parquet"


def key(model: str, feature_set: str) -> str:
    return f"{model}__{feature_set}"


def simple_rule(train: pd.DataFrame) -> dict[str, float]:
    """O que se consegue sem modelo nenhum, só com o atraso de setembro."""
    y, months_late = train[features.TARGET].to_numpy(), train["status_0"].clip(lower=0).to_numpy()
    ranking = metrics.summary(y, months_late / months_late.max())
    return {
        "auc": round(ranking["auc"], 4),
        "ks": round(ranking["ks"], 4),
        "accuracy_two_months_late": round(float(np.mean((months_late >= 2) == y)), 4),
        "accuracy_nobody_defaults": round(float(1 - y.mean()), 4),
    }


def summarize(scores: pd.DataFrame, chosen: dict, y: pd.Series, boot: pd.DataFrame) -> dict:
    models = {}
    for column in scores:
        configs = [json.dumps(c, sort_keys=True) for c in chosen[column]]
        models[column] = metrics.mean_summary(scores[column], y) | {
            "auc_interval": metrics.interval(boot[column][1:]),
            "configs": {c: configs.count(c) for c in sorted(set(configs))},
        }

    def gain(a: str, b: str) -> hypotheses.Difference:
        return metrics.difference(boot, a, b)

    full = {m: key(m, "completo") for m in MODELS}
    # Contra o Scorecard publicado e contra o mais forte dos dois, que aceitava pontos invertidos.
    rivals = {t: full[t] for t in TRADITIONAL} | {FREE_SCORECARD: key(FREE_SCORECARD, "completo")}
    h1 = {name: gain(full[MACHINE_LEARNING], column) for name, column in rivals.items()}

    def against(base: str) -> dict:
        diffs = {m: gain(full[m], key(m, base)) for m in MODELS}
        gini = {
            m: hypotheses.relative_gini_gain(boot[full[m]][0], boot[key(m, base)][0])
            for m in MODELS
        }
        return {
            "verdict": hypotheses.h2(list(diffs.values())),
            "gains": {
                m: metrics.rounded(d) | {"relative_gini": round(gini[m], 4)}
                for m, d in diffs.items()
            },
        }

    return {
        "models": models,
        "h1": {
            "verdict": hypotheses.h1(list(h1.values())),
            "gains": {name: metrics.rounded(d) for name, d in h1.items()},
        },
        "h2": {
            "behavior_over_registration": against("cadastral"),
            "six_months_over_last": against("cadastral_ultimo_mes"),
        },
    }


def run(train: pd.DataFrame, n_boot: int = metrics.N_BOOTSTRAP) -> tuple[dict, pd.DataFrame]:
    y = train[features.TARGET]
    jobs = {
        key(m, s): (tuned(m), train[list(features.FEATURE_SETS[s])]) for s in SETS for m in MODELS
    }
    everything = train[list(features.FEATURE_SETS["completo"])]
    jobs[key(FREE_SCORECARD, "completo")] = (
        tuned(FREE_SCORECARD, ({"max_variables": None},)),
        everything,
    )
    scores, chosen = cross_scores(jobs, y)
    result = {
        "protocol": {
            "clients": len(y),
            "default_rate": round(float(y.mean()), 4),
            "folds": FOLDS,
            "repeats": REPEATS,
            "inner_folds": INNER_FOLDS,
            "bootstrap": n_boot,
            "seed": SEED,
        },
        "simple_rule": simple_rule(train),
    }
    return result | summarize(scores, chosen, y, metrics.bootstrap_auc(scores, y, n_boot)), scores


def main() -> None:
    result, scores = run(training_rows(features.load()))
    write_table(scores, SCORES_PATH)
    write_json(REPORTS_DIR / "benchmark.json", result)
    for name, model in MODELS.items():
        block = result["models"][key(name, "completo")]
        print(f"{model.label}: AUC {block['auc']:.3f} e Brier {block['brier']:.3f}")
    print(f"H1: {result['h1']['verdict']}.")
    print(f"H2: {result['h2']['behavior_over_registration']['verdict']}.")


if __name__ == "__main__":
    main()
