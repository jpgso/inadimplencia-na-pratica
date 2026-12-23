"""Do arquivo da UCI às variáveis dos modelos."""

import io
import zipfile

import pandas as pd
import pytest

from credit_risk import data, explore, features


def zipped(content: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("default of credit card clients.xls", content)
    return buffer.getvalue()


def test_a_changed_file_is_refused_and_not_saved(tmp_path):
    path = tmp_path / "base.xls"
    answer = io.BytesIO(zipped(b"outra base"))
    with pytest.raises(data.DataError, match="hash"):
        data.download(path, opener=lambda url, timeout: answer)
    assert not path.exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda raw: raw.drop(columns="PAY_3"), "PAY_3"),
        (lambda raw: pd.concat([raw, raw.head(1)]), "IDs repetidos"),
        (lambda raw: raw.assign(LIMIT_BAL=0), "limite"),
        (lambda raw: raw.assign(**{data.TARGET: 2}), "alvo"),
        (lambda raw: raw.assign(AGE=None), "nulos"),
    ],
)
def test_a_base_that_breaks_the_sql_is_refused(raw_clients, change, message):
    with pytest.raises(data.DataError, match=message):
        data.check(change(raw_clients))


@pytest.fixture
def one_client(raw_clients) -> dict:
    """Limite de 1.000; setembro primeiro: atrasou dois meses, um, e antes pagava em dia."""
    client = raw_clients.iloc[0].to_dict() | {"ID": 1, "LIMIT_BAL": 1000, "EDUCATION": 6}
    pay = {"PAY_0": 2, "PAY_2": 1, "PAY_3": 0, "PAY_4": 0, "PAY_5": -1, "PAY_6": -2}
    bills = {f"BILL_AMT{i}": v for i, v in enumerate((900, 800, 600, 400, -100, 200), 1)}
    paid = {f"PAY_AMT{i}": v for i, v in enumerate((0, 0, 50, 100, 200, 100), 1)}
    return client | pay | bills | paid


def test_variables_match_the_sum_done_by_hand(one_client):
    con = data.build(pd.DataFrame([one_client]))
    row = con.sql("SELECT * FROM gold.default_risk").df().iloc[0]
    assert row["education"] == "outros"  # o código 6 não está na documentação
    assert (row["status_0"], row["status_5"], row["worst_status"], row["late_months"]) == (
        2,
        -2,
        2,
        2,
    )
    assert (row["usage_0"], row["usage_4"], row["paid_share_3"]) == pytest.approx((0.9, -0.1, 0.1))
    assert row["usage_mean"] == pytest.approx(2800 / 6 / 1000)
    assert row["usage_change"] == pytest.approx(0.9 - 0.2)
    # Pagou 450 de uma dívida somada de 2.900: o crédito a favor de maio não conta como dívida.
    assert row["paid_to_owed"] == pytest.approx(450 / 2900)


def test_debt_windows_have_three_months_and_the_target_is_september(one_client):
    con = data.build(pd.DataFrame([one_client]))
    past = con.sql("SELECT * FROM gold.debt_training").df().iloc[0]
    today = con.sql("SELECT * FROM gold.debt_today").df().iloc[0]
    assert past["target"] == 1  # 900 de 1.000 em setembro
    assert (past["usage_0"], past["usage_2"], past["late_months"]) == pytest.approx((0.4, 0.2, 0))
    assert (today["usage_0"], today["usage_2"], today["late_months"]) == pytest.approx(
        (0.9, 0.6, 2)
    )
    assert set(features.FEATURE_SETS["endividamento"]) <= set(past.index) & set(today.index)


def test_repeated_clients_are_removed_before_the_split(raw_clients):
    copy = raw_clients.head(3).assign(ID=[901, 902, 903])
    con = data.build(pd.concat([raw_clients, copy]))
    ids = {i for (i,) in con.sql("SELECT client_id FROM gold.default_risk").fetchall()}
    assert len(ids) == len(raw_clients) and not ids & {901, 902, 903}


def test_variables_do_not_change_when_only_the_outcome_changes(raw_clients, gold):
    flipped = raw_clients.assign(**{data.TARGET: 1 - raw_clients[data.TARGET]})
    other = data.build(flipped).table("gold.default_risk").df().set_index(features.ID).sort_index()
    pd.testing.assert_frame_equal(
        gold.drop(columns=features.TARGET), other.drop(columns=features.TARGET)
    )


def test_every_feature_set_exists_and_the_final_model_has_no_personal_data(gold):
    for name in ("cadastral", "cadastral_ultimo_mes", "completo", "modelo_final"):
        assert set(features.FEATURE_SETS[name]) <= set(gold)
    for name in ("modelo_final", "endividamento"):
        assert not set(features.FEATURE_SETS[name]) & set(features.SENSITIVE)
    assert {features.group(c) for c in features.FEATURE_SETS["modelo_final"]} == set(
        features.GROUPS
    )


def test_leak_alarm_sees_a_variable_made_from_the_target(gold):
    y = gold[features.TARGET]
    columns = gold[["usage_0"]].assign(leak=y + 0.1 * gold["usage_0"])
    strongest, area = next(iter(explore.single_auc(columns, y).items()))
    assert strongest == "leak" and area > explore.LEAK


def test_the_rate_by_usage_of_who_is_two_months_late(gold):
    late = gold[gold["status_0"] == 2]
    high = late.loc[late["usage_0"] > 0.8, features.TARGET]
    assert explore.run(gold)["two_months_late_by_usage"]["Mais de 80%"] == {
        "clients": len(high),
        "default_rate": round(high.mean(), 4),
    }


def test_saved_layers_come_back_the_same(warehouse, tmp_path):
    rows = data.save(warehouse, tmp_path)
    assert rows["gold.default_risk"] == 400 and rows["silver.months"] == 2400
    back = data.read_table(tmp_path / "gold" / "default_risk.parquet")
    pd.testing.assert_frame_equal(back, warehouse.table("gold.default_risk").df())
    quality = explore.quality(tmp_path)
    assert quality["clients"] == 400 and quality["undocumented_education"] > 0
