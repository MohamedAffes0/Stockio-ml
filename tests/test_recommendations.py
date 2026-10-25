"""Tests for the recommendation model (M1): no temporal leakage, output shape, and metrics."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from stockio import config
from stockio.features import recommendations as F
from stockio.metrics import ranking_metrics
from stockio.models import recommendations as R

needs_data = pytest.mark.skipif(not (config.RAW_DIR / "orders.csv").exists(), reason="generated data missing (db/generate_data.py)")

@pytest.fixture(scope="module")
def data():
    return F.load_data(max_clients=400)

def _features(d: F.RecData, D: int, clients: np.ndarray) -> pd.DataFrame:
    st = F.cutoff_state(d, D)
    c, p = F.candidate_pairs(d, st, clients)
    return F.build_rows(d, st, c, p)

@needs_data
def test_features_do_not_use_the_future(data):
    """Features at date D must be identical when all purchases from D onward are removed."""
    D = R.split_cutoffs(data)["valid"]
    assert (data.events["day"] >= D).any(), "the test only makes sense if purchases exist after D"
    truncated = dataclasses.replace(data, events=data.events[data.events["day"] < D].reset_index(drop=True))
    clients = np.arange(150)
    pd.testing.assert_frame_equal(_features(data, D, clients), _features(truncated, D, clients))

@needs_data
def test_labels_come_only_from_the_window(data):
    D = R.split_cutoffs(data)["test"]
    pos = F.positives(data, D)
    ev = data.events
    in_window = ev[(ev["day"] >= D) & (ev["day"] < D + F.HORIZON)]
    assert len(pos) == len(in_window[["c", "p"]].drop_duplicates())

@needs_data
def test_splits_do_not_overlap(data):
    sp = R.split_cutoffs(data)
    assert max(sp["train"]) + F.HORIZON <= sp["valid"], "a training label overlaps validation"
    assert sp["valid"] + F.HORIZON <= sp["test"], "the validation window overlaps the test set"
    assert sp["test"] + F.HORIZON - 1 <= data.now_day - 1, "the test window exceeds the available data"

@needs_data
def test_recommendations_shape_and_rules(data):
    sp = R.split_cutoffs(data)
    ds = R.build_dataset(data, sp["train"][-6:], neg_fraction=0.3)
    model = R.fit(ds, None, "binary", n_estimators=15)
    top = R.recommend(data, model, data.now_day)

    assert top["c"].nunique() == data.n_clients, "each client must have recommendations (even without history)"
    assert not top.duplicated(["c", "p"]).any()
    per_client = top.groupby("c").size()
    assert per_client.max() <= R.TOP_K and per_client.min() >= R.TOP_K - 2
    assert (top.groupby("c")["rank"].apply(lambda r: list(r) == list(range(1, len(r) + 1)))).all(), "ranks 1..k without gaps"
    assert data.active[top["p"]].all() and (data.stock[top["p"]] > 0).all(), "inactive or out-of-stock product recommended"
    st = F.cutoff_state(data, data.now_day)
    unseen = pd.Series(st.cnt[top["c"], top["p"]] == 0).groupby(top["c"].to_numpy()).sum()
    assert (unseen >= R.DISCOVERY_SLOTS).all(), "discovery slots not respected"

@needs_data
def test_profile_is_ignored_without_consent(data):
    """A client without consent has no profile features (gender, age, or interests)."""
    no = np.where(~data.consent)[0]
    assert len(no) > 0
    rows = _features(data, R.split_cutoffs(data)["valid"], no[:50])
    for col in ("c_sex", "c_age", "c_inc", "c_hh", "c_occ", "c_edu", "c_region", "cp_interest", "cp_sex_match"):
        assert rows[col].isna().all(), col

def test_ranking_metrics_by_hand():
    recs = pd.DataFrame({"c": [0, 0, 0], "p": [1, 2, 3], "score": [0.9, 0.5, 0.1]})
    pos = pd.DataFrame({"c": [0, 0, 0], "p": [1, 3, 9]})  # retrouve 1 (rang 1) et 3 (rang 3), rate 9
    m = ranking_metrics(recs, pos, n_products=10)
    assert m["recall@10"] == pytest.approx(2 / 3) and m["recall@20"] == pytest.approx(2 / 3)
    dcg = 1 / np.log2(2) + 1 / np.log2(4)
    idcg = 1 / np.log2(2) + 1 / np.log2(3) + 1 / np.log2(4)
    assert m["ndcg@10"] == pytest.approx(dcg / idcg)
    assert m["map@12"] == pytest.approx((1 / 1 + 2 / 3) / 3)
    assert m["hit_rate@20"] == 1.0 and m["coverage"] == pytest.approx(0.3)
