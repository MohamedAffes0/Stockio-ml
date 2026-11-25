"""
M2 + M3 — demand forecast and stock alert routes.
"""

import json
import threading

from fastapi import APIRouter, HTTPException

from stockio import config

router = APIRouter(prefix="/forecast")

_forecast_lock = threading.Lock()

def _run_demand_job(argv: list[str]) -> None:
    """Run M2 demand forecast then M3 alerts in a background thread. Skips silently if already running."""
    if not _forecast_lock.acquire(blocking=False):
        return
    try:
        from stockio.jobs import alerts, demand_forecast
        demand_forecast.main(argv)
        alerts.main([])
    except Exception as exc:
        print(f"[forecast] error: {exc}", flush=True)
    finally:
        _forecast_lock.release()

def _run_alerts_job() -> None:
    """Run M3 alerts alone. Skips silently if a forecast job is already running."""
    if not _forecast_lock.acquire(blocking=False):
        return
    try:
        from stockio.jobs import alerts
        alerts.main([])
    except Exception as exc:
        print(f"[forecast] error: {exc}", flush=True)
    finally:
        _forecast_lock.release()

def _alerts_loop(seconds: float, stop: threading.Event) -> None:
    while not stop.wait(seconds):
        _run_alerts_job()

def _retrain_loop(seconds: float, stop: threading.Event) -> None:
    while not stop.wait(seconds):
        _run_demand_job([])

@router.post("/refresh")
def forecast_refresh() -> dict:
    """Regenerate forecasts without retraining (~1 s). Triggered by the admin "Refresh" button."""
    if _forecast_lock.locked():
        raise HTTPException(409, "A forecast job is already running.")
    models = sorted(config.MODELS_DIR.glob("demand-*.joblib"))
    if not models:
        raise HTTPException(404, "No demand_forecast model found. Run /forecast/retrain first.")
    latest = str(models[-1])
    threading.Thread(target=_run_demand_job, args=(["--model-file", latest],), daemon=True).start()
    return {"status": "started", "model_file": latest}

@router.post("/alerts")
def forecast_alerts() -> dict:
    """Recompute stock alerts from the existing forecasts (~1 s). Does not rerun M2."""
    if _forecast_lock.locked():
        raise HTTPException(409, "A forecast job is already running.")

    threading.Thread(target=_run_alerts_job, daemon=True).start()
    return {"status": "started"}


@router.post("/retrain")
def forecast_retrain() -> dict:
    """Retrain the forecast model on all data (~1–2 min). Normally triggered by the scheduler."""
    if _forecast_lock.locked():
        raise HTTPException(409, "A forecast job is already running.")
    threading.Thread(target=_run_demand_job, args=([],), daemon=True).start()
    return {"status": "started"}

@router.get("/status")
def forecast_status() -> dict:
    """Forecast service status: running job, active model, latest forecast date."""
    models = sorted(config.MODELS_DIR.glob("demand-*.joblib"))
    latest = str(models[-1]) if models else None
    forecast_to = None
    report_path = config.REPORTS_DIR / "demand_forecast_metrics.json"
    if report_path.exists():
        forecast_to = json.loads(report_path.read_text()).get("forecast_to")
    return {"running": _forecast_lock.locked(), "latest_model": latest, "forecast_to": forecast_to}
