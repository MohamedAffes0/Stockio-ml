"""
Stockio API — shared application setup.

Environment variables:
    DATABASE_URL              PostgreSQL connection string (never hard-code in the repo)
    STOCKIO_MODEL             Path to a specific M1 .joblib file
    STOCKIO_REFRESH_SECONDS   Reload M1 data automatically (0 = disabled)
    STOCKIO_RETRAIN_SECONDS   Retrain M2 automatically, e.g. 604800 = weekly (0 = disabled)
    STOCKIO_ALERTS_SECONDS    Recompute M3 stock alerts automatically, e.g. 3600 = hourly (0 = disabled)
"""

import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from stockio.api.coupon import CouponModel, router as coupon_router
from stockio.api.delivery import DeliveryModel, router as delivery_router
from stockio.api.forecast import _alerts_loop, _retrain_loop, router as forecast_router
from stockio.api.recommendations import _refresh_loop, router as rec_router
from stockio.serving.recommender import Recommender

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.recommender = Recommender()
    app.state.delivery_model = DeliveryModel()
    app.state.coupon_model = CouponModel()
    stop = threading.Event()
    refresh_sec = float(os.environ.get("STOCKIO_REFRESH_SECONDS", "0"))
    if refresh_sec > 0:
        threading.Thread(target=_refresh_loop, args=(app.state.recommender, refresh_sec, stop), daemon=True).start()
    retrain_sec = float(os.environ.get("STOCKIO_RETRAIN_SECONDS", "0"))
    if retrain_sec > 0:
        threading.Thread(target=_retrain_loop, args=(retrain_sec, stop), daemon=True).start()
    alerts_sec = float(os.environ.get("STOCKIO_ALERTS_SECONDS", "0"))
    if alerts_sec > 0:
        threading.Thread(target=_alerts_loop, args=(alerts_sec, stop), daemon=True).start()
    yield
    stop.set()

app = FastAPI(title="Stockio : suggestions de produits", version="1.0", lifespan=lifespan)
app.include_router(rec_router)
app.include_router(forecast_router)
app.include_router(delivery_router)
app.include_router(coupon_router)

@app.get("/health")
def health() -> dict:
    """Return the service status and model version. Call before running recommendation tests."""
    rec: Recommender = app.state.recommender
    return {"status": "ok", "model_version": rec.version, "trained_until": rec.trained_until,
            "predicted_for": str(rec.ctx.data.date(rec.ctx.data.now_day).date())}

