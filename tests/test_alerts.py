"""
Tests for M3 stock alerts (compute_alerts).
"""

import math

import pandas as pd
import pytest

from stockio.jobs.alerts import BUFFER_DAYS, OVERSTOCK_DAYS, compute_alerts

def _products(**overrides) -> pd.DataFrame:
    """Minimal products DataFrame with one row."""
    base = {
        "id": 1,
        "name": "Produit test",
        "stock_quantity": 50,
        "supplier_lead_days": 7,
        "reorder_point": 20,
    }
    base.update(overrides)
    return pd.DataFrame([base])

def _mean_daily(product_id: int, qty: float) -> pd.Series:
    return pd.Series({product_id: qty})

def test_zero_demand_no_overstock():
    """mean_daily = 0 and stock > 0 → no alert (demand unknown, don't flag as overstock)."""
    alerts = compute_alerts(_products(stock_quantity=500), _mean_daily(1, 0.0))
    assert len(alerts) == 0

def test_zero_stock_always_critical():
    """stock = 0 → stockout_risk critical, regardless of demand."""
    for demand in (0.0, 2.5):
        alerts = compute_alerts(_products(stock_quantity=0), _mean_daily(1, demand))
        assert len(alerts) == 1, f"expected alert for demand={demand}"
        assert alerts.iloc[0]["alert_type"] == "stockout_risk"
        assert alerts.iloc[0]["severity"] == "critical"

def test_stockout_warning_vs_critical():
    """cover_days < lead/2 → critical; lead/2 <= cover_days < lead → warning."""
    lead = 10
    # cover_days = 3 < 5 = lead/2 → critical
    alerts = compute_alerts(_products(stock_quantity=3, supplier_lead_days=lead), _mean_daily(1, 1.0))
    assert alerts.iloc[0]["severity"] == "critical"
    # cover_days = 7, lead/2=5 <= 7 < 10 → warning
    alerts = compute_alerts(_products(stock_quantity=7, supplier_lead_days=lead), _mean_daily(1, 1.0))
    assert alerts.iloc[0]["severity"] == "warning"

def test_no_alert_when_stock_sufficient():
    """cover_days > lead and cover_days <= OVERSTOCK_DAYS → no alert."""
    # cover_days = 30, lead = 7, OVERSTOCK_DAYS = 180
    alerts = compute_alerts(_products(stock_quantity=30, supplier_lead_days=7), _mean_daily(1, 1.0))
    assert len(alerts) == 0

def test_overstock_threshold():
    """cover_days > OVERSTOCK_DAYS → overstock warning."""
    stock = OVERSTOCK_DAYS + 1  # cover_days = 181 with mean_daily=1
    alerts = compute_alerts(_products(stock_quantity=stock, supplier_lead_days=7), _mean_daily(1, 1.0))
    assert len(alerts) == 1
    assert alerts.iloc[0]["alert_type"] == "overstock"
    assert alerts.iloc[0]["severity"] == "warning"

def test_suggested_quantity_in_message():
    """Message must mention the suggested order quantity."""
    lead = 7
    stock = 3  # cover_days = 3 < 7
    mean = 2.0
    alerts = compute_alerts(_products(stock_quantity=stock, supplier_lead_days=lead), _mean_daily(1, mean))
    expected_qty = math.ceil((lead + BUFFER_DAYS) * mean - stock)  # (7+14)*2 - 3 = 39
    assert str(expected_qty) in alerts.iloc[0]["message"]

def test_output_columns():
    """compute_alerts always returns the five expected columns."""
    alerts = compute_alerts(_products(stock_quantity=0), _mean_daily(1, 1.0))
    assert set(alerts.columns) == {"alert_type", "entity_type", "entity_id", "severity", "message"}
    assert alerts.iloc[0]["entity_type"] == "product"

def test_multiple_products():
    """Multiple products: each is evaluated independently."""
    products = pd.DataFrame([
        {"id": 1, "name": "A", "stock_quantity": 0,  "supplier_lead_days": 7, "reorder_point": 10},
        {"id": 2, "name": "B", "stock_quantity": 50, "supplier_lead_days": 7, "reorder_point": 10},
        {"id": 3, "name": "C", "stock_quantity": 200,"supplier_lead_days": 7, "reorder_point": 10},
    ])
    mean_daily = pd.Series({1: 1.0, 2: 1.0, 3: 1.0})
    alerts = compute_alerts(products, mean_daily)
    types = dict(zip(alerts["entity_id"], alerts["alert_type"]))
    assert types[1] == "stockout_risk"   # stock épuisé
    assert 2 not in types                # 50 jours de couverture, OK
    assert types[3] == "overstock"       # 200 j > 180
