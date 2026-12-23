"""Predição de inadimplência com dados abertos."""

import os
from collections.abc import Mapping
from pathlib import Path

ROOT_ENV_VAR = "CREDIT_RISK_ROOT"

# Semente única de todo sorteio do projeto: divisão, amostras, modelos e bootstrap (ADR-0002).
# O valor não importa; importa que foi fixado antes de qualquer resultado.
SEED: int = 42


def find_project_root(start: Path, env: Mapping[str, str] = os.environ) -> Path:
    """Localiza a raiz do repositório, onde fica a pasta `data/`.

    Sobe as pastas a partir de `start` até achar um `pyproject.toml`. A variável
    de ambiente CREDIT_RISK_ROOT tem prioridade. Se nada for encontrado, falha:
    é melhor parar do que gravar os dados em um lugar inesperado (por exemplo,
    dentro de site-packages, quando o pacote não foi instalado em modo editável).
    """
    if env.get(ROOT_ENV_VAR):
        return Path(env[ROOT_ENV_VAR])
    for folder in (start, *start.parents):
        if (folder / "pyproject.toml").is_file():
            return folder
    raise RuntimeError(
        f"Raiz do projeto não encontrada a partir de {start}. Rode os comandos de "
        f"dentro do repositório ou defina a variável de ambiente {ROOT_ENV_VAR}."
    )


PROJECT_ROOT = find_project_root(Path(__file__).resolve().parent)

DATA_DIR = PROJECT_ROOT / "data"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"
FEATURES_PATH = GOLD_DIR / "features.parquet"
PREDICTIONS_DIR = DATA_DIR / "predictions"

SQL_DIR = PROJECT_ROOT / "sql"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
