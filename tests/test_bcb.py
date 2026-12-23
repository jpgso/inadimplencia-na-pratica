"""Ingestão das séries do Banco Central, sem acesso à rede."""

import http.client
import io
import json
import urllib.error

import pandas as pd
import pytest

from credit_risk import bcb


def payload(name: str, months: int = 30, **changes) -> str:
    index = pd.period_range(bcb.SERIES[name].first_month, periods=months, freq="M")
    rows = [
        {"data": f"01/{m.month:02d}/{m.year}", "valor": f"{5 + i / 10:.2f}"}
        for i, m in enumerate(index)
    ]
    for position, value in changes.items():
        rows[int(position[1:])]["valor"] = value
    return json.dumps(rows)


def fake_opener(url, timeout):
    name = next(n for n, item in bcb.SERIES.items() if f"sgs.{item.code}/" in url)
    return io.BytesIO(payload(name).encode())


def test_refresh_writes_raw_and_table_that_loads_back(tmp_path):
    path = tmp_path / "series.csv"
    table = bcb.refresh(tmp_path / "bronze", path, fake_opener)
    assert {p.stem for p in (tmp_path / "bronze").iterdir()} == {
        str(item.code) for item in bcb.SERIES.values()
    }
    pd.testing.assert_frame_equal(bcb.load_table(path), table, check_freq=False)
    assert table["delinquency"].first_valid_index() == pd.Period("2011-03", freq="M")


def test_bad_series_writes_nothing(tmp_path):
    def opener(url, timeout):
        return io.BytesIO(b"[]") if "29034" in url else fake_opener(url, timeout)

    with pytest.raises(bcb.SeriesError, match="vazia"):
        bcb.refresh(tmp_path / "bronze", tmp_path / "series.csv", opener)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("<html>", "inesperada"),
        (payload("debt", p3="130"), "0 a 100"),
        (payload("debt", p3="nan"), "nulos"),
        (json.dumps(json.loads(payload("debt"))[1:]), "começa em"),
        (json.dumps([r for i, r in enumerate(json.loads(payload("debt"))) if i != 4]), "faltando"),
        (json.dumps(json.loads(payload("debt")) + json.loads(payload("debt"))[:1]), "repetidos"),
    ],
)
def test_parse_refuses_bad_answers(text, message):
    with pytest.raises(bcb.SeriesError, match=message):
        bcb.parse("debt", text)


def test_fetch_retries_then_fails_with_clear_message():
    calls = []

    def opener(url, timeout):
        calls.append(url)
        raise urllib.error.URLError("fora do ar")

    with pytest.raises(bcb.SeriesError, match="21084"):
        bcb.fetch(21084, opener, wait=0)
    assert len(calls) == bcb.ATTEMPTS


@pytest.mark.parametrize("drop", [http.client.IncompleteRead(b"[{"), ConnectionResetError("caiu")])
def test_fetch_retries_when_connection_drops_during_read(drop):
    class Dropped(io.BytesIO):
        def read(self, *args):
            raise drop

    answers = [Dropped(), io.BytesIO(b"[]")]
    assert bcb.fetch(21084, lambda url, timeout: answers.pop(0), wait=0) == "[]"
    assert not answers


def test_fetch_retries_when_answer_is_not_utf8():
    answers = [io.BytesIO("indisponível".encode("latin-1")), io.BytesIO(b"[]")]
    assert bcb.fetch(21084, lambda url, timeout: answers.pop(0), wait=0) == "[]"
