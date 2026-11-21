"""
Unit tests for M5 — coupon targeting uplift model.
"""

import numpy as np
import pandas as pd
import pytest

from stockio.features.coupon import (
    FEATURES,
    _build_cohorts,
    OUTCOME_WINDOW,
)
from stockio.features.coupon_helpers import (
    _compute_rfm,
    _compute_coupon_history,
    _redeemed_coupon_ids,
    _parse_personal_coupons,
    _parse_orders,
)
from stockio.features.coupon_affinity import _compute_product_affinity
from stockio.models.coupon import (
    predict_uplift,
    predict_uplift_xlearner,
    fit_xlearner,
    qini_curve,
    evaluate_baselines,
)


# ---------------------------------------------------------------------------
# Minimal synthetic fixtures for tests
# ---------------------------------------------------------------------------

def _make_tables():
    """Minimal table fixture: 2 batches, 3 treated, 10 controls."""
    coupons = pd.DataFrame({
        "id": [1, 2, 3, 4, 5, 6],
        "code": ["W1", "W2", "W3", "W4", "W5", "W6"],
        "discount_percent": [10, 10, 15, 10, 10, 10],
        "min_order_amount": [0, 0, 50, 0, 0, 0],
        "starts_at": ["2025-01-05"] * 3 + ["2025-02-05"] * 3,
        "ends_at":   ["2025-01-19"] * 3 + ["2025-02-19"] * 3,
        "client_id": [1, 2, 3, 4, 5, 6],
    })

    # clients 1–20 with past orders
    n_clients = 20
    orders_rows = []
    for cid in range(1, n_clients + 1):
        # order in 2024 (before all batches)
        orders_rows.append({
            "id": cid * 10,
            "client_id": cid,
            "ordered_at": "2024-11-01",
            "status": "delivered",
            "total": 50.0,
            "coupon_id": None,
        })
    # clients 1 and 4 order WITHIN the batch window → converters
    orders_rows.append({"id": 999, "client_id": 1, "ordered_at": "2025-01-10",
                        "status": "delivered", "total": 60.0, "coupon_id": 1})
    orders_rows.append({"id": 998, "client_id": 4, "ordered_at": "2025-02-10",
                        "status": "delivered", "total": 70.0, "coupon_id": 4})
    orders = pd.DataFrame(orders_rows)

    clients = pd.DataFrame({
        "user_id": list(range(1, n_clients + 1)),
        "birth_date": ["1990-01-01"] * n_clients,
        "sex": ["M"] * n_clients,
        "governorate": ["Tunis"] * n_clients,
        "city": ["Tunis"] * n_clients,
        "occupation": ["employe"] * n_clients,
        "education_level": ["licence"] * n_clients,
        "marital_status": ["celibataire"] * n_clients,
        "household_size": [2] * n_clients,
        "income_bracket": ["moyen"] * n_clients,
        "consent_profiling": [True] * n_clients,
    })

    # Minimal calendar: January and February 2025 only
    cal_days_rows = []
    for d in pd.date_range("2025-01-01", "2025-03-31"):
        cal_days_rows.append({
            "day": d.strftime("%Y-%m-%d"),
            "is_ramadan": 0, "is_eid_period": 0, "days_to_next_eid": 60,
            "is_public_holiday": 0, "is_back_to_school": 0, "is_summer_season": 0,
            "is_sales_period": 0,
        })
    calendar_days = pd.DataFrame(cal_days_rows)
    calendar_days["day"] = pd.to_datetime(calendar_days["day"])

    return {"coupons": coupons, "orders": orders, "clients": clients, "calendar_days": calendar_days}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_no_temporal_leakage():
    """No order after batch_date should appear in RFM features."""
    tables = _make_tables()
    df, _ = _build_cohorts(tables)
    assert not df.empty, "Cohort DataFrame must not be empty."

    for _, row in df.iterrows():
        # frequency_total must not include orders after batch_date
        # In our fixture each client has 1 order on 2024-11-01
        # Window orders (2025-01-10, 2025-02-10) must NOT be in frequency_total
        assert row["frequency_total"] >= 1, "Each client has at least 1 prior order."
        # The 2025-01-10 order falls INSIDE the batch 2025-01-05 window: must not be in RFM
        # frequency_total for batch 2025-01-05 must be at most 1 (order from 2024-11-01)
        if row["batch_date"] == pd.Timestamp("2025-01-05"):
            assert row["frequency_total"] == 1, (
                f"Client {row['client_id']}: frequency_total must not include orders after batch_date."
            )


def test_outcome_window():
    """Y=1 only for clients who ordered WITHIN the outcome window."""
    tables = _make_tables()
    df, _ = _build_cohorts(tables)

    # Client 1 is treated in batch 2025-01-05 and orders on 2025-01-10 → outcome=1
    t1 = df[(df["client_id"] == 1) & (df["batch_date"] == pd.Timestamp("2025-01-05")) & (df["treatment"] == 1)]
    assert len(t1) == 1
    assert t1.iloc[0]["outcome"] == 1

    # Client 2 is treated in batch 2025-01-05 and does not order → outcome=0
    t2 = df[(df["client_id"] == 2) & (df["batch_date"] == pd.Timestamp("2025-01-05")) & (df["treatment"] == 1)]
    assert len(t2) == 1
    assert t2.iloc[0]["outcome"] == 0


def test_control_pool_no_treated():
    """No treated client from a batch should appear in that same batch's control pool."""
    tables = _make_tables()
    df, _ = _build_cohorts(tables)

    for batch_date in df["batch_date"].unique():
        batch_df = df[df["batch_date"] == batch_date]
        treated_ids = set(batch_df[batch_df["treatment"] == 1]["client_id"])
        control_ids = set(batch_df[batch_df["treatment"] == 0]["client_id"])
        overlap = treated_ids & control_ids
        assert len(overlap) == 0, (
            f"Batch {batch_date}: clients {overlap} appear in both treated AND control."
        )


def test_features_complete():
    """All model features must be present in the DataFrame."""
    tables = _make_tables()
    df, true_propensity = _build_cohorts(tables)
    assert 0 < true_propensity < 1, "True propensity must be in (0, 1)."
    for f in FEATURES:
        assert f in df.columns, f"Missing feature: {f}"


def test_predict_uplift_range():
    """T-learner predict_uplift returns values in [-1, 1]."""
    import lightgbm as lgb

    n = 50
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((n, len(FEATURES))), columns=FEATURES)
    y_t = rng.integers(0, 2, n)
    y_c = rng.integers(0, 2, n)

    model_t = lgb.LGBMClassifier(n_estimators=5, verbose=-1)
    model_c = lgb.LGBMClassifier(n_estimators=5, verbose=-1)
    model_t.fit(X, y_t)
    model_c.fit(X, y_c)

    uplift = predict_uplift(model_t, model_c, X)
    assert uplift.shape == (n,), "Wrong shape."
    assert uplift.min() >= -1.0 - 1e-9, "T-learner uplift < -1."
    assert uplift.max() <=  1.0 + 1e-9, "T-learner uplift > 1."


def test_predict_uplift_xlearner_range():
    """predict_uplift_xlearner returns an array of shape (n,)."""
    import lightgbm as lgb

    n = 60
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.random((n, len(FEATURES))), columns=FEATURES)
    # Simulate treated (n/4) and controls (3n/4)
    y_t = rng.integers(0, 2, n // 4)
    y_c = rng.integers(0, 2, 3 * n // 4)
    X_t = X.iloc[: n // 4]
    X_c = X.iloc[n // 4:]

    model_t = lgb.LGBMClassifier(n_estimators=5, verbose=-1)
    model_c = lgb.LGBMClassifier(n_estimators=5, verbose=-1)
    model_t.fit(X_t, y_t)
    model_c.fit(X_c, y_c)

    # Imputed effects (no early stopping for this test)
    tau_t = y_t - model_c.predict_proba(X_t)[:, 1]
    tau_c = model_t.predict_proba(X_c)[:, 1] - y_c

    model_tau_t = lgb.LGBMRegressor(n_estimators=5, verbose=-1)
    model_tau_c = lgb.LGBMRegressor(n_estimators=5, verbose=-1)
    model_tau_t.fit(X_t, tau_t)
    model_tau_c.fit(X_c, tau_c)

    uplift = predict_uplift_xlearner(model_t, model_c, model_tau_t, model_tau_c, X, propensity=0.25)
    assert uplift.shape == (n,), "Wrong shape."
    # X-learner may slightly exceed [-1, 1]; just check consistency
    assert np.isfinite(uplift).all(), "X-learner uplift contains NaN or inf."


def test_qini_curve_monotone_fractions():
    """Qini curve fractions must be strictly increasing from 0 to 1."""
    rng = np.random.default_rng(1)
    n = 200
    uplift = rng.standard_normal(n)
    treatment = rng.integers(0, 2, n)
    outcome = rng.integers(0, 2, n)

    fracs, qini, auuc = qini_curve(uplift, treatment, outcome)
    assert fracs[0] == 0.0
    assert abs(fracs[-1] - 1.0) < 1e-9
    assert len(fracs) == n + 1
    # Fractions must be strictly increasing
    assert np.all(np.diff(fracs) > 0)
    assert isinstance(auuc, float)


def _make_tables_with_items():
    """Extended fixture with order_items and products to test score_product_affinity."""
    base = _make_tables()

    products = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "category_id": [10, 10, 20, 20],
        "unit_price": [10.0, 20.0, 15.0, 25.0],
        "stock_quantity": [100, 50, 80, 30],
        "is_active": [True, True, True, True],
    })

    # clients 1–5 bought product 1 (category 10), clients 6–10 bought product 3 (category 20)
    rows = []
    for cid in range(1, 6):
        rows.append({"order_id": cid * 10, "product_id": 1, "quantity": 1,
                     "unit_price": 10.0, "discount_amount": 0.0})
    for cid in range(6, 11):
        rows.append({"order_id": cid * 10, "product_id": 3, "quantity": 1,
                     "unit_price": 15.0, "discount_amount": 0.0})
    order_items = pd.DataFrame(rows)

    base["products"] = products
    base["order_items"] = order_items
    return base


def test_product_affinity_no_temporal_leakage():
    """Orders AFTER cutoff must not influence affinity_score or bought_product_before."""
    tables = _make_tables_with_items()

    # Cutoff before the batch-window orders (2025-01-10)
    cutoff = pd.Timestamp("2025-01-05")
    df = _compute_product_affinity(tables, product_id=1, cutoff=cutoff)

    assert not df.empty
    # Clients 1–5 bought product 1 before cutoff → bought_product_before=True
    bought = df[df["bought_product_before"]]["client_id"].tolist()
    assert set(bought) == {1, 2, 3, 4, 5}, f"Expected clients 1–5, got {bought}"

    # 2024-11-01 orders fall within the 6-month window of cutoff=2025-01-05
    # → all 5 clients have category_purchases_count ≥ 1
    bought_counts = df[df["client_id"].isin([1, 2, 3, 4, 5])]["category_purchases_count"]
    assert (bought_counts >= 1).all(), "Clients 1–5 must have at least 1 category purchase."


def test_product_affinity_score_range():
    """affinity_score must be in [0, 1]."""
    tables = _make_tables_with_items()
    df = _compute_product_affinity(tables, product_id=1)
    assert not df.empty
    assert df["affinity_score"].min() >= 0.0, "Negative affinity score detected."
    assert df["affinity_score"].max() <= 1.0, "Affinity score above 1 detected."


def test_product_affinity_unknown_product():
    """An unknown product_id must return an empty DataFrame."""
    tables = _make_tables_with_items()
    df = _compute_product_affinity(tables, product_id=9999)
    assert df.empty, "An unknown product must return an empty DataFrame."


def test_evaluate_baselines_returns_float():
    """evaluate_baselines must return a dict with a numeric random_auuc."""
    rng = np.random.default_rng(2)
    n = 100
    df = pd.DataFrame({
        "treatment": rng.integers(0, 2, n),
        "outcome": rng.integers(0, 2, n),
        **{f: rng.random(n) for f in FEATURES},
    })
    result = evaluate_baselines(df)
    assert "random_auuc" in result
    assert isinstance(result["random_auuc"], float)
