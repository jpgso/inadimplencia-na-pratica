"""As camadas em DuckDB: repetidos, códigos, corte temporal e igualdade com o cálculo em Python."""

import pandas as pd
import pytest

from credit_risk import FEATURES_PATH, cards, features, leakage, pipeline

DROP = list(features.SENSITIVE)


def test_gold_matches_the_python_calculation(raw_clients, gold):
    wide = cards.clean(raw_clients)
    expected = cards.window_features(wide, cards.MONTHS)
    pd.testing.assert_frame_equal(
        gold[expected.columns], expected, check_names=False, check_exact=False, rtol=1e-12
    )
    assert (gold["target"] == wide["target"]).all()


def test_repeated_clients_are_removed_and_the_first_stays(raw_clients):
    twin = raw_clients.iloc[[4]].assign(ID=9_999)
    con = pipeline.build(pd.concat([raw_clients, twin], ignore_index=True))
    ids = con.execute("SELECT client_id FROM silver.clients").df()["client_id"]
    assert len(ids) == len(raw_clients)
    assert 9_999 not in set(ids)
    assert con.execute("SELECT count(*) FROM silver.months").fetchone()[0] == 6 * len(ids)


def test_undocumented_codes_become_others(raw_clients):
    raw = raw_clients.assign(EDUCATION=[0, 1, 2, 3, 4, 5, 6] + [1] * 293, MARRIAGE=0)
    clients = pipeline.build(raw).execute("SELECT * FROM silver.clients ORDER BY 1").df()
    assert clients["education"][:7].tolist() == [
        "outros",
        "pos_graduacao",
        "graduacao",
        "ensino_medio",
        "outros",
        "outros",
        "outros",
    ]
    assert set(clients["marriage"]) == {"outros"}


def test_every_month_is_before_the_target_month(raw_clients):
    con = pipeline.build(raw_clients)
    first, last = con.execute(
        "SELECT min(reference_month)::VARCHAR, max(reference_month)::VARCHAR FROM silver.months"
    ).fetchone()
    assert (first, last) == ("2005-04-01", "2005-09-01")


def test_feature_sets_cover_the_gold_table_without_the_target(gold):
    used = set().union(*features.FEATURE_SETS.values())
    assert used == set(gold.columns) - {"target"}
    assert not set(features.SENSITIVE) & set(features.FEATURE_SETS["modelo_final"])
    assert len({features.label(c) for c in used}) == len(used)


@pytest.mark.real_data
@pytest.mark.skipif(not FEATURES_PATH.is_file(), reason="rode `uv run just dados`")
def test_no_single_feature_looks_like_the_target(con):
    con.execute(f"CREATE TABLE f AS SELECT * FROM '{FEATURES_PATH.as_posix()}'")
    assert con.execute("SELECT count(*) FROM f").fetchone()[0] == 29_965
    report = leakage.feature_auc_report(con, "f")
    assert len(report) == 28
    assert leakage.suspicious_features(report) == []
