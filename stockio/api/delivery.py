"""
M4 — delivery delay risk route.
"""

import threading
from pathlib import Path

import joblib
import pandas as pd
from fastapi import APIRouter, HTTPException, Request, Depends
from pydantic import BaseModel

from stockio import config, db
from stockio.features.delivery import FEATURES, VEHICLE_TYPES, _black_friday_mask
from stockio.features.profile import REGION as _REGION
from stockio.models import delivery as M

router = APIRouter(prefix="/delivery")

class DeliveryModel:
    """Loaded once at startup; reloaded on POST /delivery/reload."""

    def __init__(self, model_file: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._model_file: Path | None = None
        self._saved: dict | None = None
        self._load(model_file)

    def _load(self, model_file: str | Path | None = None) -> None:
        if model_file:
            path = Path(model_file)
        else:
            models = sorted(config.MODELS_DIR.glob("delivery-*.joblib"))
            if not models:
                self._saved = None
                return
            path = models[-1]
        saved = joblib.load(path)
        with self._lock:
            self._saved = saved
            self._model_file = path

    def reload(self, model_file: str | Path | None = None) -> str:
        self._load(model_file)
        return str(self._model_file)

    @property
    def available(self) -> bool:
        return self._saved is not None

    @property
    def version(self) -> str:
        return self._saved["version"] if self._saved else "none"

    @property
    def threshold(self) -> float:
        return float(self._saved["threshold"]) if self._saved else 0.5

    @property
    def model(self):
        return self._saved["model"] if self._saved else None

def _get_delivery_model(request: Request) -> "DeliveryModel":
    return request.app.state.delivery_model

def _build_open_features(delivery_id: int) -> pd.DataFrame:
    """
    Load a single delivery by id and build its features.
    Raises HTTPException(404) if not found, 422 if the delivery has already been completed.
    """
    tables = db.load_tables("deliveries", "orders", "order_items", "carriers", "calendar_days")
    deliveries = tables["deliveries"]
    row = deliveries[deliveries["id"] == delivery_id]
    if row.empty:
        raise HTTPException(404, f"Livraison {delivery_id} introuvable.")
    row = row.copy()
    if row["status"].iloc[0] == "delivered":
        raise HTTPException(422, f"La livraison {delivery_id} est déjà terminée.")

    # carrier_delay_rate from history of completed deliveries
    completed = deliveries[deliveries["status"] == "delivered"].copy()
    completed["is_delayed"] = (completed["delivered_at"] > completed["promised_at"]).astype(int)
    global_rate = float(completed["is_delayed"].mean()) if len(completed) > 0 else 0.3
    carrier_rate = completed.groupby("carrier_id")["is_delayed"].mean()
    row["carrier_delay_rate"] = row["carrier_id"].map(carrier_rate).fillna(global_rate)

    # Joins
    orders = tables["orders"]
    items = tables["order_items"]
    carriers = tables["carriers"]
    cal = tables["calendar_days"]

    n_items = items.groupby("order_id")["quantity"].sum().rename("n_items")
    orders_aug = orders[["id", "governorate", "total"]].merge(n_items, left_on="id", right_index=True, how="left")
    row = row.merge(orders_aug.rename(columns={"id": "order_id"}), on="order_id", how="left")

    carriers_sm = carriers[["user_id", "vehicle_type", "zone"]].rename(columns={"user_id": "carrier_id"})
    row = row.merge(carriers_sm, on="carrier_id", how="left")

    cal["day"] = pd.to_datetime(cal["day"]).dt.normalize()
    shipped_day = row["shipped_at"].dt.normalize()
    cal_map = cal.set_index("day")

    row["shipped_dow"] = shipped_day.dt.day_of_week.values
    row["is_weekend"] = (row["shipped_dow"] >= 5).astype(int)

    _ramadan = cal_map["is_ramadan"] if "is_ramadan" in cal_map.columns else pd.Series(dtype=float)
    row["is_ramadan"] = shipped_day.map(_ramadan).fillna(0).astype(int)

    if "days_to_next_eid" in cal_map.columns:
        row["days_to_next_eid"] = shipped_day.map(cal_map["days_to_next_eid"]).fillna(60).clip(upper=60).values
        row["is_before_eid"] = (row["days_to_next_eid"] <= 1).astype(int)
    else:
        row["days_to_next_eid"] = 60.0
        row["is_before_eid"] = 0

    _holiday = cal_map["is_public_holiday"] if "is_public_holiday" in cal_map.columns else pd.Series(dtype=float)
    row["is_holiday"] = shipped_day.map(_holiday).fillna(0).astype(int)
    row["is_black_friday"] = _black_friday_mask(shipped_day).astype(int)

    row["promised_days"] = ((row["promised_at"] - row["shipped_at"]).dt.total_seconds() / 86400).clip(lower=0).values
    row["governorate_region"] = row["governorate"].map(_REGION).fillna(1)
    row["vehicle_enc"] = row["vehicle_type"].map({v: i for i, v in enumerate(VEHICLE_TYPES)}).fillna(0)
    row["distance_km"] = row["distance_km"].fillna(100.0)
    row["n_items"] = row["n_items"].fillna(1)
    row["total"] = row["total"].fillna(100.0)

    return row.reset_index(drop=True)

class DeliveryRiskResponse(BaseModel):
    delivery_id: int
    risk_score: float
    risk_percent: int
    risk_level: str
    promised_at: str
    estimated_delivery_at: str
    factors: list[str]
    alert_created: bool
    model_version: str

@router.post("/risk", response_model=DeliveryRiskResponse)
def delivery_risk(delivery_id: int, dm: DeliveryModel = Depends(_get_delivery_model)) -> dict:
    """
    Score a single delivery at dispatch time.
    If risk_score > threshold, writes a delivery_delay_risk alert to the database.
    """
    if not dm.available:
        raise HTTPException(503, "Modèle M4 non disponible. Lancer d'abord `uv run python -m stockio.jobs.delivery_alerts`.")

    row = _build_open_features(delivery_id)
    X   = row[FEATURES]
    score     = float(M.predict_proba(dm.model, X)[0])
    threshold = dm.threshold

    # Estimated delivery date: shipped_at + mean actual duration for this carrier (from completed history).
    # When risk is high, use the mean duration of LATE deliveries to give a realistic worst-case estimate.
    tables_hist = db.load_tables("deliveries")
    completed_hist = tables_hist["deliveries"][tables_hist["deliveries"]["status"] == "delivered"].copy()
    completed_hist["actual_days"] = (
        (completed_hist["delivered_at"] - completed_hist["shipped_at"]).dt.total_seconds() / 86400
    )
    carrier_id = int(row["carrier_id"].iloc[0])
    carrier_hist = completed_hist[completed_hist["carrier_id"] == carrier_id]["actual_days"].dropna()
    global_hist = completed_hist["actual_days"].dropna()

    if score >= threshold:
        # For high-risk deliveries: use mean duration of late deliveries (delivered_at > promised_at).
        late = completed_hist[completed_hist["delivered_at"] > completed_hist["promised_at"]]
        late_carrier = late[late["carrier_id"] == carrier_id]["actual_days"].dropna()
        late_global = late["actual_days"].dropna()
        if len(late_carrier) >= 3:
            mean_days = float(late_carrier.mean())
        elif len(late_global) >= 3:
            mean_days = float(late_global.mean())
        else:
            mean_days = float(carrier_hist.mean()) if len(carrier_hist) >= 3 else float(global_hist.mean())
    else:
        mean_days = float(carrier_hist.mean()) if len(carrier_hist) >= 3 else float(global_hist.mean())

    # Final fallback: use promised_days if all else is NaN.
    if pd.isna(mean_days):
        mean_days = float((row["promised_at"].iloc[0] - row["shipped_at"].iloc[0]).total_seconds() / 86400)

    shipped_at = row["shipped_at"].iloc[0]
    estimated_delivery_at = (shipped_at + pd.Timedelta(days=mean_days)).date()

    factors_names = M.top_shap_factors(dm.model, X, FEATURES)
    factors_labels = M.factor_labels(factors_names)

    risk_level = "high" if score >= threshold else ("medium" if score >= threshold / 2 else "low")

    alert_created = False
    if score >= threshold and db.use_database():
        msg = f"Risque de retard {score:.0%} — livraison #{delivery_id}. Facteurs : {', '.join(factors_labels)}."
        alerts_df = pd.DataFrame([{
            "alert_type": "delivery_delay_risk",
            "entity_type": "delivery",
            "entity_id": delivery_id,
            "severity": "warning",
            "message": msg,
        }])
        # Only this delivery was scored: the alerts of the others must stay open.
        db.write_alerts(alerts_df, "delivery")
        alert_created = True

    return {
        "delivery_id": delivery_id,
        "risk_score": round(score, 4),
        "risk_percent": round(score * 100),
        "risk_level": risk_level,
        "promised_at": str(row["promised_at"].iloc[0].date()),
        "estimated_delivery_at": str(estimated_delivery_at),
        "factors": factors_labels,
        "alert_created": alert_created,
        "model_version": dm.version,
    }


@router.post("/reload")
def delivery_reload(model_file: str | None = None,
                    dm: DeliveryModel = Depends(_get_delivery_model)) -> dict:
    """Reload the M4 model from disk. Pass model_file to load a specific .joblib."""
    path = dm.reload(model_file)
    return {"status": "ok", "model_version": dm.version, "model_file": path}
