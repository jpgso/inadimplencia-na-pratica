"""Os números dos relatórios como aparecem nos textos."""

from decimal import ROUND_HALF_UP, Decimal


def written(value: float, digits: int, times: int = 1, sign: str = "") -> str:
    """Arredonda como uma pessoa que lê o relatório: 0,7785 vira 0,779."""
    step = Decimal(1).scaleb(-digits)
    rounded = (Decimal(str(value)) * times).quantize(step, ROUND_HALF_UP)
    return f"{rounded:{sign}f}".replace(".", ",").replace("-", "−")


FORMATS = {
    "int": lambda v: f"{v:,}".replace(",", "."),
    "in100": lambda v: written(v, 0, times=100),
    "points": lambda v: written(v, 1, times=100),
    "pct": lambda v: f"{written(v, 0, times=100)}%",
    "pct1": lambda v: f"{written(v, 1, times=100)}%",
    "pts0": lambda v: f"{written(v, 0)}%",
    "pts1": lambda v: f"{written(v, 1)}%",
    "dec2": lambda v: written(v, 2),
    "dec3": lambda v: written(v, 3),
    "dec4": lambda v: written(v, 4),
    "loss4": lambda v: written(-v, 4),
    "signed4": lambda v: written(v, 4, sign="+"),
}
