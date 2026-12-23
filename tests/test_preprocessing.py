"""Os pré-processadores aprendem só com as linhas do ajuste (ADR-0002)."""

import numpy as np
import pandas as pd
import pytest

from credit_risk.preprocessing import (
    MISSING_CODE,
    UNKNOWN_CODE,
    QuantileClipper,
    column_kinds,
    make_linear_preprocessor,
    make_tree_preprocessor,
)


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": rng.normal(size=400), "cat": rng.choice(["a", "b"], 400)})


def test_column_kinds_splits_by_type_and_refuses_dates(frame):
    kinds = column_kinds(frame)
    assert (kinds.numeric, kinds.categorical) == (("x",), ("cat",))
    with pytest.raises(TypeError, match="sem família"):
        column_kinds(frame.assign(day=pd.Timestamp("2005-09-01")))


def test_clipper_uses_only_the_bounds_of_the_fit():
    train = np.arange(101, dtype=float).reshape(-1, 1)
    clipper = QuantileClipper().fit(train)
    out = clipper.transform(np.array([[-1e9], [50.0], [1e9], [np.nan]]))
    assert out[:3, 0].tolist() == [1.0, 50.0, 99.0]
    assert np.isnan(out[3, 0])


def test_extreme_validation_rows_do_not_change_the_scale(frame):
    pre = make_linear_preprocessor(column_kinds(frame)).fit(frame)
    before = pre.transform(frame)
    outlier = pd.DataFrame({"x": [1e12], "cat": ["nunca vista"]})
    assert np.abs(pre.transform(outlier)).max() < 10
    np.testing.assert_allclose(pre.transform(frame), before)


def test_tree_preprocessor_codes_unknown_and_missing_categories(frame):
    train = frame.assign(cat=frame["cat"].where(frame.index > 0, None))
    pre = make_tree_preprocessor(column_kinds(train)).fit(train)
    out = pre.transform(pd.DataFrame({"x": [np.nan, 1.0], "cat": ["nunca vista", None]}))
    assert np.isnan(out[0, 0])
    assert out[:, 1].tolist() == [UNKNOWN_CODE, MISSING_CODE]
