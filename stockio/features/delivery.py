"""
Features for M4: delivery delay risk, computed at dispatch time (shipped_at).

All variables must be known when the delivery is created (status = 'assigned').
Forbidden: delivered_at, delay_reason, client_rating, final status.
"""

import numpy as np
import pandas as pd

from stockio import db
from stockio.features.profile import REGION

VEHICLE_TYPES = ["moto", "voiture", "camionnette", "camion"]

def _black_friday_mask(dates: pd.Series) -> np.ndarray:
    """True for days in the week around the last Friday of November."""
    bf = np.zeros(len(dates), bool)
    for y in dates.dt.year.dropna().astype(int).unique():
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30")
        friday = nov[nov.day_of_week == 4][-1]
        bf |= ((dates >= friday - pd.Timedelta(days=3)) & (dates <= friday + pd.Timedelta(days=3))).to_numpy()
    return bf

def load_data(cutoff: pd.Timestamp | None = None) -> pd.DataFrame:
    """
    Load completed deliveries with all features calculable at dispatch time.
    cutoff: if set, use only deliveries shipped before cutoff (carrier_delay_rate uses only past data).
    Returns one row per delivery with columns: delivery_id, shipped_at, is_delayed (target), + features.
    """
    tables = db.load_tables("deliveries", "orders", "order_items", "carriers", "calendar_days")
    deliveries = tables["deliveries"]
    orders = tables["orders"]
    items = tables["order_items"]
    carriers = tables["carriers"]
    cal = tables["calendar_days"]

    # Training: only completed deliveries with a known outcome.
    delivered = deliveries[deliveries["status"] == "delivered"].copy()
    if cutoff is not None:
        delivered = delivered[delivered["shipped_at"] < cutoff]

    # Target: late if delivered_at > promised_at.
    delivered["is_delayed"] = (delivered["delivered_at"] > delivered["promised_at"]).astype(int)

    # --- Carrier historical delay rate (computed only on data before this delivery's shipped_at) ---
    # Sort by shipped_at so we can compute an expanding mean.
    delivered = delivered.sort_values("shipped_at").reset_index(drop=True)
    carrier_global_rate = delivered["is_delayed"].mean()
    # For each delivery, carrier_delay_rate = delay rate of that carrier on all PREVIOUS deliveries.
    delivered["_prev_delayed"] = delivered["is_delayed"]
    delivered["_prev_total"] = 1
    carrier_cumsum   = delivered.groupby("carrier_id")["_prev_delayed"].cumsum() - delivered["is_delayed"]
    carrier_cumcount = delivered.groupby("carrier_id")["_prev_total"].cumsum() - 1
    # Fallback to global rate when the carrier has no history yet.
    delivered["carrier_delay_rate"] = np.where(
        carrier_cumcount > 0,
        carrier_cumsum / carrier_cumcount,
        carrier_global_rate,
    )
    delivered = delivered.drop(columns=["_prev_delayed", "_prev_total"])

    # --- Join orders: governorate, total, n_items ---
    n_items = items.groupby("order_id")["quantity"].sum().rename("n_items")
    orders_aug = orders[["id", "governorate", "total"]].merge(n_items, left_on="id", right_index=True, how="left")
    delivered = delivered.merge(orders_aug.rename(columns={"id": "order_id"}), on="order_id", how="left")

    # --- Join carriers: vehicle_type, zone ---
    carriers_sm = carriers[["user_id", "vehicle_type", "zone"]].rename(columns={"user_id": "carrier_id"})
    delivered = delivered.merge(carriers_sm, on="carrier_id", how="left")

    # --- Calendar features at shipped_at ---
    cal["day"] = pd.to_datetime(cal["day"]).dt.normalize()
    shipped_day = delivered["shipped_at"].dt.normalize()
    cal_map = cal.set_index("day")

    delivered["shipped_dow"] = shipped_day.dt.day_of_week
    delivered["is_weekend"] = (delivered["shipped_dow"] >= 5).astype(int)
    _ramadan = cal_map["is_ramadan"] if "is_ramadan" in cal_map.columns else pd.Series(dtype=float)
    delivered["is_ramadan"] = shipped_day.map(_ramadan).fillna(0).astype(int)

    # days_to_next_eid: 0 = Aïd day, 1 = day before, etc.
    if "days_to_next_eid" in cal_map.columns:
        delivered["days_to_next_eid"] = shipped_day.map(cal_map["days_to_next_eid"]).fillna(60).clip(upper=60)
        delivered["is_before_eid"] = (delivered["days_to_next_eid"] <= 1).astype(int)
    else:
        delivered["days_to_next_eid"] = 60.0
        delivered["is_before_eid"] = 0

    _holiday = cal_map["is_public_holiday"] if "is_public_holiday" in cal_map.columns else pd.Series(dtype=float)
    delivered["is_holiday"] = shipped_day.map(_holiday).fillna(0).astype(int)
    delivered["is_black_friday"] = _black_friday_mask(shipped_day).astype(int)

    # --- Numerical encodings ---
    delivered["promised_days"] = (
        (delivered["promised_at"] - delivered["shipped_at"]).dt.total_seconds() / 86400
    ).clip(lower=0)
    delivered["governorate_region"] = delivered["governorate"].map(REGION).fillna(1)
    delivered["vehicle_enc"]        = delivered["vehicle_type"].map(
        {v: i for i, v in enumerate(VEHICLE_TYPES)}
    ).fillna(0)
    delivered["distance_km"] = delivered["distance_km"].fillna(delivered["distance_km"].median())
    delivered["n_items"] = delivered["n_items"].fillna(1)
    delivered["total"] = delivered["total"].fillna(delivered["total"].median())

    return delivered

def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (X, y) for training. Only call on rows that have is_delayed set."""
    X = df[FEATURES].copy()
    y = df["is_delayed"].to_numpy()
    return X, y

def build_production_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Features for open deliveries (assigned / in_transit): same columns as FEATURES,
    carrier_delay_rate must already be in df (precomputed from history).
    """
    return df[FEATURES].copy()

FEATURES = [
    "distance_km",
    "promised_days",
    "shipped_dow",
    "is_weekend",
    "is_ramadan",
    "is_before_eid",
    "days_to_next_eid",
    "is_holiday",
    "is_black_friday",
    "governorate_region",
    "vehicle_enc",
    "carrier_delay_rate",
    "n_items",
    "total",
]
