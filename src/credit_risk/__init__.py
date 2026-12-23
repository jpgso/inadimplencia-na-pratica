"""Previsão de inadimplência com dados abertos."""

import json
from pathlib import Path

SEED = 42  # a mesma em todos os sorteios

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
SQL_DIR = ROOT / "sql"
REPORTS_DIR = ROOT / "reports"
SITE_DIR = ROOT / "docs"


def write_json(path: Path, payload: dict, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    separators = None if indent else (",", ":")
    text = json.dumps(payload, ensure_ascii=False, indent=indent, separators=separators)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def read_report(name: str) -> dict:
    return json.loads((REPORTS_DIR / f"{name}.json").read_text(encoding="utf-8"))
