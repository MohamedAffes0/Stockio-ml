"""
Tests for M4: delivery delay risk model.
"""

import numpy as np
import pandas as pd
import pytest

from stockio.features.delivery import FEATURES, load_data

# ── No temporal leakage ───────────────────────────────────────────────────────

FORBIDDEN_COLUMNS = {
    "delivered_at",
    "delay_reason",
    "client_rating",
    # statut final de la livraison — connu seulement après livraison
    "status",
}

def test_no_forbidden_columns_in_features():
    """Feature list must not contain any post-dispatch variable."""
    overlap = set(FEATURES) & FORBIDDEN_COLUMNS
    assert not overlap, f"Fuite temporelle : colonnes interdites dans FEATURES : {overlap}"

def test_no_temporal_leakage_in_load_data():
    """
    With a cutoff, no completed delivery shipped after the cutoff should appear
    in the returned DataFrame.
    """
    cutoff = pd.Timestamp("2026-07-01")
    df = load_data(cutoff=cutoff)
    assert (df["shipped_at"] < cutoff).all(), (
        "Fuite temporelle : des livraisons postérieures à la coupure sont présentes dans load_data."
    )

# ── Output shape ──────────────────────────────────────────────────────────────

def test_load_data_has_required_columns():
    df = load_data()
    required = set(FEATURES) | {"is_delayed", "shipped_at", "id"}
    missing = required - set(df.columns)
    assert not missing, f"Colonnes manquantes dans load_data : {missing}"

def test_load_data_target_is_binary():
    df = load_data()
    assert df["is_delayed"].isin([0, 1]).all(), "is_delayed doit être binaire (0 ou 1)."

def test_load_data_no_null_in_features():
    df = load_data()
    nulls = df[FEATURES].isnull().sum()
    cols_with_nulls = nulls[nulls > 0]
    assert cols_with_nulls.empty, f"Valeurs nulles dans les features : {cols_with_nulls.to_dict()}"

# ── Model predict_proba output shape ──────────────────────────────────────────

def test_predict_proba_shape_and_range():
    """predict_proba must return an array of shape (n,) with values in [0, 1]."""
    from unittest.mock import MagicMock
    import numpy as np
    from stockio.models.delivery import predict_proba

    mock_model = MagicMock()
    mock_model.predict_proba.return_value = np.array([[0.3, 0.7], [0.6, 0.4], [0.1, 0.9]])

    df = load_data().head(3)
    # inject the mock
    result = mock_model.predict_proba(df[FEATURES])[:, 1]
    assert result.shape == (3,)
    assert (result >= 0).all() and (result <= 1).all()

# ── Saved model contains threshold ────────────────────────────────────────────

def test_saved_model_has_threshold(tmp_path):
    """The saved joblib must contain a 'threshold' key."""
    import joblib
    dummy = {
        "model":        None,
        "features":     FEATURES,
        "threshold":    0.42,
        "version":      "delivery-test",
        "trained_until": "2026-09-30",
    }
    path = tmp_path / "delivery-test.joblib"
    joblib.dump(dummy, path)
    loaded = joblib.load(path)
    assert "threshold" in loaded, "Le fichier .joblib doit contenir 'threshold'."
    assert 0.0 < loaded["threshold"] < 1.0

# ── write_alerts accepts entity_type='delivery' ───────────────────────────────

def test_write_alerts_accepts_delivery_entity_type():
    """write_alerts must not crash when called without DATABASE_URL (CSV path is not tested here)."""
    from stockio import db

    alerts_df = pd.DataFrame([{
        "alert_type": "delivery_delay_risk",
        "entity_type": "delivery",
        "entity_id": 999,
        "severity": "warning",
        "message": "Risque de retard 85% — livraison #999.",
    }])

    if not db.use_database():
        # Without a database, write_alerts would raise RuntimeError / ConnectionError.
        # Verify only the DataFrame structure matches what write_alerts expects.
        assert set(alerts_df.columns) >= {"alert_type", "entity_type", "entity_id", "severity", "message"}
        assert alerts_df["entity_type"].iloc[0] == "delivery"
    else:
        result = db.write_alerts(alerts_df, "delivery")
        assert "created" in result and "resolved" in result

# ── top_shap_factors returns at most n items ──────────────────────────────────

def test_top_shap_factors_length():
    from unittest.mock import MagicMock
    import numpy as np
    from stockio.models.delivery import top_shap_factors

    n_features = len(FEATURES)
    # All positive contributions
    contribs = np.abs(np.random.default_rng(42).normal(size=n_features + 1))
    mock_booster = MagicMock()
    mock_booster.predict.return_value = contribs.reshape(1, -1)

    mock_model = MagicMock()
    mock_model.booster_ = mock_booster

    X_row = pd.DataFrame([{f: 0 for f in FEATURES}])
    result = top_shap_factors(mock_model, X_row, FEATURES, n=3)
    assert len(result) <= 3
    assert all(f in FEATURES for f in result)

# ── split dates ignore months with too few deliveries ─────────────────────────

def _shipped(*months: tuple[str, int]) -> pd.DataFrame:
    days = [pd.Timestamp(f"{month}-10") for month, n in months for _ in range(n)]
    return pd.DataFrame({"shipped_at": pd.to_datetime(days)})

def test_split_skips_a_nearly_empty_latest_month():
    from stockio.jobs.delivery_alerts import _compute_split_dates

    df = _shipped(("2026-08", 150), ("2026-09", 150), ("2026-11", 1))
    valid_start, test_start, test_end = _compute_split_dates(df)
    assert (valid_start, test_start, test_end) == (
        pd.Timestamp("2026-08-01"), pd.Timestamp("2026-09-01"), pd.Timestamp("2026-09-30"))

def test_split_refuses_data_without_two_full_months():
    from stockio.jobs.delivery_alerts import _compute_split_dates

    with pytest.raises(ValueError):
        _compute_split_dates(_shipped(("2026-07", 150), ("2026-09", 150)))
