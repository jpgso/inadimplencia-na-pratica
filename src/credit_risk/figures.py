"""Figuras dos relatórios, feitas só com os resultados gravados em `reports/`.

Uso: python -m credit_risk.figures
"""

import argparse
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

from credit_risk import FIGURES_DIR, REPORTS_DIR, benchmark, features
from credit_risk.fairness import RELEVANT, SCENARIO_LABELS
from credit_risk.models import MODEL_NAMES
from credit_risk.panel_style import GRID, INK, MUTED, OBSERVED, OBSERVED_SOFT, REFERENCE

MODEL_LABELS = {
    "logistic": "Regressão Logística",
    "scorecard": "Scorecard",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "mlp": "Rede neural",
}
SET_STYLES = {
    "cadastral": ("Só cadastro", REFERENCE, "s"),
    "cadastral_ultimo_mes": ("Cadastro e último mês", OBSERVED_SOFT, "D"),
    "completo": ("Cadastro e seis meses", OBSERVED, "o"),
}


def decimal(places: int):
    return FuncFormatter(lambda v, _: f"{v:.{places}f}".replace(".", ","))


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def _axes(ax, title: str, xlabel: str = "", grid: str = "x") -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=14)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=10)
    ax.tick_params(length=0, colors=MUTED, labelsize=10)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def default_by_delay(data: dict) -> plt.Figure:
    rows = data["by_late_months"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.bar([r["group"] for r in rows], [r["default_rate"] for r in rows], 0.6, color=OBSERVED)
    for i, r in enumerate(rows):
        ax.text(i, r["default_rate"] + 0.012, percent(r["default_rate"]), ha="center", color=INK)
    _axes(
        ax,
        "Quem atrasou mais meses deixou de pagar com mais frequência",
        "Meses com atraso, de abril a setembro de 2005",
        "y",
    )
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: percent(v)))
    ax.set_ylabel("Não pagaram em outubro", color=MUTED)
    return fig


def auc_by_set(data: dict) -> plt.Figure:
    order = sorted(MODEL_NAMES, key=lambda m: data["models"][f"{m}__completo"]["auc"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, (label, color, marker) in SET_STYLES.items():
        for i, model in enumerate(order):
            entry = data["models"][benchmark.key(model, name)]
            ax.plot(entry["auc_interval"], [i, i], color=color, linewidth=2, zorder=2)
            ax.plot(
                entry["auc"],
                i,
                marker,
                color=color,
                markersize=9,
                markeredgecolor="white",
                zorder=3,
                label=label if i == 0 else None,
            )
    for i, model in enumerate(order):
        value = data["models"][f"{model}__completo"]["auc"]
        ax.annotate(
            f"{value + 1e-9:.3f}".replace(".", ","),
            (value, i),
            (0, 9),
            textcoords="offset points",
            ha="center",
            color=INK,
            fontsize=9,
        )
    ax.set_yticks(range(len(order)), [MODEL_LABELS[m] for m in order])
    ax.set_ylim(-0.6, len(order) - 0.4)
    _axes(
        ax,
        "O histórico de pagamento pesa mais que a escolha do modelo",
        "AUC na validação cruzada, com intervalo de 95% (0,5 equivale a sorteio)",
    )
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(decimal(2))
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.45, -0.17), ncols=3, frameon=False, labelcolor=INK
    )
    return fig


def importance(data: dict) -> plt.Figure:
    top = list(data["importance"].items())[:10][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh([features.label(c) for c, _ in top], [v["share"] for _, v in top], 0.6, color=OBSERVED)
    for i, (_, v) in enumerate(top):
        ax.text(v["share"] + 0.003, i, percent(v["share"]), va="center", color=INK, fontsize=9)
    _axes(
        ax,
        "O que mais pesa nas previsões do modelo final",
        "Parte do efeito médio de todas as variáveis (SHAP)",
    )
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: percent(v)))
    return fig


def bias(data: dict) -> plt.Figure:
    # O mitigado fica fora: nele o corte dos 20% é um sorteio (ver o relatório).
    names = [n for n in SCENARIO_LABELS if n != "mitigado"][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True, sharex=True)
    for ax, (attribute, title) in zip(
        axes, {"gender": "Entre os gêneros", "age": "Entre as idades"}.items(), strict=True
    ):
        for i, name in enumerate(names):
            block = data["scenarios"][name][attribute]["equalized_odds"]
            ax.plot(block["interval"], [i, i], color=OBSERVED, linewidth=2)
            ax.plot(block["value"], i, "o", color=OBSERVED, markersize=9, markeredgecolor="white")
            ax.annotate(
                f"{100 * block['value']:.1f}".replace(".", ","),
                (block["value"], i),
                (0, 8),
                textcoords="offset points",
                ha="center",
                color=INK,
                fontsize=9,
            )
        ax.axvline(RELEVANT, color=REFERENCE, linewidth=1, linestyle="--")
        _axes(ax, title, "Diferença de chances iguais, em pontos percentuais")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}"))
    axes[0].set_xlim(0, 0.16)
    axes[0].set_yticks(range(len(names)), [SCENARIO_LABELS[n] for n in names])
    axes[0].set_ylim(-0.5, len(names) - 0.4)
    return fig


FIGURES = {
    "atraso_e_inadimplencia": (default_by_delay, "exploracao"),
    "auc_por_conjunto": (auc_by_set, "benchmark"),
    "importancia": (importance, "explicacoes"),
    "vies_por_cenario": (bias, "vies"),
}


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, (draw, source) in FIGURES.items():
        path = REPORTS_DIR / f"{source}.json"
        if not path.is_file():
            print(f"Falta {path.name}; a figura {name} não foi feita.", file=sys.stderr)
            return 1
        fig = draw(json.loads(path.read_text(encoding="utf-8")))
        fig.savefig(FIGURES_DIR / f"{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
