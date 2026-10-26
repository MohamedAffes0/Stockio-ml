import copy

import numpy as np
import pytest

from stockio.features import demand as F
from stockio.models import demand as M

@pytest.fixture(scope="module")
def data():
    return F.load_data()

def test_features_ignore_the_future(data):
    """Changing the sales on or after the origin must not change any variable (no temporal leakage)."""
    D = int(F.origins(data)[-5])
    other = copy.copy(data)
    other.units = data.units.copy()
    other.units[D:] = np.random.default_rng(0).integers(0, 50, other.units[D:].shape)
    a, b = F.build_rows(data, D), F.build_rows(other, D)
    assert a[F.FEATURES].equals(b[F.FEATURES])
    assert not a["y"].equals(b["y"])

def test_origins_have_their_forecast_days_observed(data):
    o = F.origins(data)
    assert o[-1] + data.horizon <= data.n_days
    assert o[0] >= F.MIN_HISTORY and set(np.diff(o)) == {7}

def test_split_is_temporal(data):
    sp = M.split_origins(data)
    assert sp["train"].max() + data.horizon <= sp["valid"].min() and sp["valid"].max() + data.horizon <= sp["test"].min()

def test_forecast_shape(data):
    """28 days for every active product, no duplicates, quantities >= 0 (model trained on a few origins)."""
    sp = M.split_origins(data)
    model = M.fit(M.build_dataset(data, sp["train"][-6:]), None, n_estimators=20)
    f = M.forecast(data, model, "test")
    assert len(f) == data.horizon * len(data.product_ids)
    assert not f.duplicated(["product_id", "target_date"]).any()
    assert (f["predicted_qty"] >= 0).all()
    assert f["target_date"].min() == data.date(data.n_days)
    assert M.discount_test(data, model, int(sp["test"][-1]))["ratio_total"] > 1

@pytest.mark.parametrize("days", [7, 30])
def test_horizon_is_configurable(data, days):
    other = copy.copy(data)
    other.horizon = days
    rows = F.build_rows(other, other.n_days, with_target=False)
    assert len(rows) == days * len(data.product_ids) and rows["day"].max() == other.n_days + days - 1
    assert F.origins(other)[-1] + days <= other.n_days
