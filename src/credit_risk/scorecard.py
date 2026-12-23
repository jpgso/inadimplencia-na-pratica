"""Scorecard: pontos por faixa, com a conta que uma pessoa refaz na mão (ADR-0006 e ADR-0008).

Cada variável é cortada em faixas em que o risco só sobe ou só desce. Cada faixa vale o seu WoE,
ln(% dos bons / % dos maus), e uma Regressão Logística junta as variáveis. No fim, coeficiente vezes
WoE vira um número inteiro de pontos: a pior faixa vale zero, e a cada 20 pontos dobra a proporção
de clientes que pagam para cada um que não paga.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

MIN_SHARE = 0.05  # faixa com menos clientes que isto não tem taxa confiável
MIN_IV = 0.02
DOUBLE_ODDS = 20  # pontos que dobram a proporção de bons para maus


def merge(good: np.ndarray, bad: np.ndarray, rising: bool) -> list[list[int]]:
    """Junta faixas vizinhas até o risco andar em um sentido só e todas terem gente suficiente."""
    groups = [[i] for i in range(len(good)) if good[i] + bad[i] > 0]
    minimum = MIN_SHARE * (good.sum() + bad.sum())

    def rate(group):
        return bad[group].sum() / (good[group].sum() + bad[group].sum())

    while len(groups) > 1:
        steps = np.diff([rate(g) for g in groups]) * (1 if rising else -1)
        small = [i for i, g in enumerate(groups) if good[g].sum() + bad[g].sum() < minimum]
        if (steps <= 0).any():
            at = int(np.argmin(steps))
        elif small:
            # A faixa pequena vai para a vizinha de risco mais parecido.
            i = small[0]
            at = i if i == 0 or (i < len(steps) and steps[i] < steps[i - 1]) else i - 1
        else:
            break
        groups[at : at + 2] = [groups[at] + groups[at + 1]]
    return groups


class Bins:
    """As faixas de uma variável e o WoE de cada uma, aprendidos no treino."""

    def __init__(self, x: pd.Series, y: np.ndarray):
        self.numeric = pd.api.types.is_numeric_dtype(x)
        if self.numeric:
            self.edges = np.unique(np.quantile(x, np.arange(MIN_SHARE, 1, MIN_SHARE)))
            codes = np.searchsorted(self.edges, x)
        else:
            # Categorias não têm ordem própria: entram da menor para a maior inadimplência.
            order = pd.Series(y).groupby(x.to_numpy()).mean().sort_values().index
            self.categories = {name: i for i, name in enumerate(order)}
            codes = x.map(self.categories).to_numpy()
        size = int(codes.max()) + 1
        good = np.bincount(codes[y == 0], minlength=size)
        bad = np.bincount(codes[y == 1], minlength=size)
        middle = np.arange(size)
        rising = not self.numeric or np.average(middle, weights=bad) >= np.average(
            middle, weights=good
        )
        self.groups = merge(good, bad, rising)
        self.good = np.array([good[g].sum() for g in self.groups])
        self.bad = np.array([bad[g].sum() for g in self.groups])
        share_good = (self.good + 0.5) / self.good.sum()
        share_bad = (self.bad + 0.5) / self.bad.sum()
        self.woe = np.log(share_good / share_bad)
        self.iv = float(((share_good - share_bad) * self.woe).sum())

    def codes(self, x: pd.Series) -> np.ndarray:
        """Número da faixa de cada cliente; categoria nunca vista fica sem faixa (-1)."""
        if not self.numeric:
            lookup = {
                name: next(g for g, members in enumerate(self.groups) if code in members)
                for name, code in self.categories.items()
            }
            return x.map(lookup).fillna(-1).astype(int).to_numpy()
        last = [group[-1] for group in self.groups]
        return np.minimum(np.searchsorted(last, np.searchsorted(self.edges, x)), len(last) - 1)

    def transform(self, x: pd.Series) -> np.ndarray:
        codes = self.codes(x)
        return np.where(codes >= 0, self.woe[codes], 0.0)

    def describe(self) -> list[dict]:
        """Limites de cada faixa (`above` fica fora, `up_to` entra) ou as categorias dela."""
        if not self.numeric:
            names = {code: name for name, code in self.categories.items()}
            return [{"values": [names[c] for c in group]} for group in self.groups]
        cuts = [None, *(float(self.edges[group[-1]]) for group in self.groups[:-1]), None]
        return [{"above": a, "up_to": b} for a, b in zip(cuts, cuts[1:], strict=False)]


class Scorecard(ClassifierMixin, BaseEstimator):
    """Entra uma variável por vez, a que mais ajuda, até o máximo pedido.

    Uma variável só entra se todas continuarem no sentido certo: faixa mais segura vale mais pontos.
    Com `max_variables=None`, entram todas as que têm IV de 0,02 ou mais, sem essa conferência: é a
    primeira versão do Scorecard, mantida só para comparar.
    """

    def __init__(self, max_variables: int | None = 5):
        self.max_variables = max_variables

    def fit(self, X: pd.DataFrame, y: pd.Series, sample_weight: np.ndarray | None = None):
        target = np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.bins_ = {c: Bins(X[c], target) for c in X}
        woe = self._woe(X, list(X))
        if self.max_variables is None:
            self.variables_ = [c for c in X if self.bins_[c].iv >= MIN_IV]
        else:
            self.variables_ = self._select(woe, target, sample_weight)
        self.regression_ = LogisticRegression(max_iter=1000)
        self.regression_.fit(woe[self.variables_], target, sample_weight)
        return self

    def _woe(self, X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        values = {c: self.bins_[c].transform(X[c]) for c in columns}
        return pd.DataFrame(values, index=X.index)

    def _select(self, woe: pd.DataFrame, y: np.ndarray, weights: np.ndarray | None) -> list[str]:
        chosen: list[str] = []
        while len(chosen) < self.max_variables:
            options = []
            for name in woe.columns.difference(chosen):
                columns = [*chosen, name]
                model = LogisticRegression(max_iter=1000).fit(woe[columns], y, weights)
                if (model.coef_ < 0).all():
                    p = model.predict_proba(woe[columns])[:, 1]
                    options.append((log_loss(y, p, sample_weight=weights), name))
            if not options:
                break
            chosen.append(min(options)[1])
        return chosen

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.regression_.predict_proba(self._woe(X, self.variables_))

    def points_table(self) -> pd.DataFrame:
        rows = []
        for name, weight in zip(self.variables_, self.regression_.coef_[0], strict=True):
            bins = self.bins_[name]
            count = bins.good + bins.bad
            points = -weight * (bins.woe - bins.woe.min()) * DOUBLE_ODDS / np.log(2)
            for i, limits in enumerate(bins.describe()):
                rows.append(
                    {"variable": name, "above": None, "up_to": None, "values": None}
                    | limits
                    | {
                        "share": round(float(count[i] / count.sum()), 4),
                        "default_rate": round(float(bins.bad[i] / count[i]), 4),
                        "points": round(points[i]),
                    }
                )
        return pd.DataFrame(rows)

    def odds_at_zero(self) -> float:
        """Bons para cada mau entre quem fica com zero ponto. Só vale para o ajuste sem pesos."""
        worst = [self.bins_[name].woe.min() for name in self.variables_]
        return float(np.exp(-self.regression_.intercept_[0] - self.regression_.coef_[0] @ worst))

    def points(self, X: pd.DataFrame) -> np.ndarray:
        table = self.points_table()
        total = np.zeros(len(X), dtype=int)
        for name in self.variables_:
            points = table.loc[table["variable"] == name, "points"].to_numpy()
            total += points[self.bins_[name].codes(X[name])]
        return total


def chance(points: np.ndarray, odds_at_zero: float) -> np.ndarray:
    return 1 / (1 + odds_at_zero * 2 ** (np.asarray(points) / DOUBLE_ODDS))
