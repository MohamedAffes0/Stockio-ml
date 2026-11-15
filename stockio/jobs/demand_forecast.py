"""
M2 training and forecast: units sold per product and per day, over the next N days (admin page).

    uv run python -m stockio.jobs.demand_forecast [--days N | --month] [--dry-run] [--model-version V]
    uv run python -m stockio.jobs.demand_forecast --model-file models/demand-*.joblib [--days N | --month]

--days N      : forecast the N days starting TODAY (system date; default 28: 7 = one week, 30 = thirty days).
--month       : forecast the whole next calendar month (1st to last day).
--model-file F: skip training; load an existing .joblib and jump straight to forecasting (a few seconds).
If the data stop before today (e.g. last order 3 weeks ago), the model forecasts from the end of the data and the
rows before the requested start are dropped: the longer the gap, the less precise the forecast.

Steps: weekly origins -> validation (early stopping) -> test on the last origins (rolling origin) ->
final model on all origins -> forecast from "now" -> table `demand_forecasts`.
Without DATABASE_URL, or with --dry-run, nothing is written to the database (CSV only).
"""

import argparse
import json
import time

import joblib
import pandas as pd

from stockio import config, db
from stockio.features import demand as F
from stockio.models import demand as M
from stockio.plots import demand as plots

REPORT_FILE = config.REPORTS_DIR / "demand_forecast_metrics.json"
CSV_FILE = config.PROCESSED_DIR / "demand_forecasts.csv"

def _round(obj, n: int = 4):
    if isinstance(obj, dict):
        return {k: _round(v, n) for k, v in obj.items()}
    return round(obj, n) if isinstance(obj, float) else obj

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--model-version", help="nom de la version (défaut : demand-AAAAMMJJ, date des données)")
    ap.add_argument("--model-file", metavar="FICHIER", help="charger ce .joblib au lieu de réentraîner (~1 s)")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--days", type=int, default=F.HORIZON, help=f"nombre de jours à prévoir (1 à {F.MAX_HORIZON}, défaut {F.HORIZON})")
    group.add_argument("--month", action="store_true", help="prévoir tout le mois suivant")
    ap.add_argument("--dry-run", action="store_true", help="n'écrit pas dans la base (CSV seulement)")
    ap.add_argument("--model-file", metavar="FICHIER", help="charger ce .joblib au lieu de réentraîner (quelques secondes)")
    args = ap.parse_args(argv)
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    data = F.load_data()
    data_end = data.date(data.n_days)  # first day without data
    today = pd.Timestamp.now(tz=db.TIMEZONE).tz_localize(None).normalize()
    first = max(today, data_end)  # first forecast day
    if args.month:
        first = first + pd.offsets.MonthBegin(1)
        last = first + pd.offsets.MonthEnd(0)
    else:
        last = first + pd.Timedelta(days=args.days - 1)
    days = (last - first).days + 1  # days written
    total = (last - data_end).days + 1  # days forecast from the end of the data (includes the gap)
    if not 1 <= total <= F.MAX_HORIZON:
        ap.error(f"{total} jours à prévoir depuis la fin des données ({data_end.date()}) : maximum {F.MAX_HORIZON}")
    data.horizon = total
    version = args.model_version or f"demand-{first:%Y%m%d}-{days}j"

    # Fast path: load an existing model instead of retraining (~1 s vs ~2 min).
    if args.model_file:
        saved = joblib.load(args.model_file)
        final = saved["model"]
        log(f"modèle chargé : {args.model_file} (trained_until {saved.get('trained_until', '?')})")
        forecast = M.forecast(data, final, version)
        forecast = forecast[forecast["target_date"] >= first].reset_index(drop=True)
        log(f"prévision du {forecast['target_date'].min().date()} au {forecast['target_date'].max().date()}")
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        forecast.to_csv(CSV_FILE, index=False)
        log(f"CSV : {CSV_FILE}")
        written = 0
        if db.use_database() and not args.dry_run:
            written = db.write_demand_forecasts(forecast)
            log(f"{written:,} lignes écrites dans demand_forecasts")
        else:
            log("base non modifiée (--dry-run ou DATABASE_URL absent)")
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        # Update only the forecast range in the existing report (keep test metrics).
        report = {}
        if REPORT_FILE.exists():
            report = json.loads(REPORT_FILE.read_text())
        report.update({"forecast_from": str(first.date()), "forecast_to": str(last.date()), "rows_written_to_db": written})
        REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        log(f"rapport mis à jour : {REPORT_FILE}")
        return

    splits = M.split_origins(data)
    log(f"{data.units.shape[1]} produits, {data.n_days} jours, {int(data.units.sum()):,} unités | version {version}")

    if args.model_file:
        # --- mode sans réentraînement ---
        saved = joblib.load(args.model_file)
        final = saved["model"]
        log(f"modèle chargé : {args.model_file} (trained_until {saved['trained_until']})")
        forecast = M.forecast(data, final, version)
        forecast = forecast[forecast["target_date"] >= first].reset_index(drop=True)
        log(f"prévision du {forecast['target_date'].min().date()} au {forecast['target_date'].max().date()}")

        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = config.MODELS_DIR / f"{version}.joblib"
        joblib.dump({**saved, "version": version}, model_path)
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        forecast.to_csv(CSV_FILE, index=False)
        log(f"CSV : {CSV_FILE}")

        written = 0
        if db.use_database() and not args.dry_run:
            written = db.write_demand_forecasts(forecast)
            log(f"{written:,} lignes écrites dans demand_forecasts")
        else:
            log("base non modifiée (--dry-run ou DATABASE_URL absent)")

        gain = pd.Series(final.booster_.feature_importance("gain"), index=F.FEATURES)
        report = {
            "model_version": version, "loaded_from": args.model_file,
            "data_end": str((data_end - pd.Timedelta(days=1)).date()), "forecast_from": str(first.date()), "forecast_to": str(last.date()),
            "horizon_days": days, "horizon_from_data_end": total,
            "feature_importance_top15": (gain / gain.sum()).sort_values(ascending=False).head(15).to_dict(),
            "model_file": str(model_path), "rows_written_to_db": written,
        }
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_FILE.write_text(json.dumps(_round(report), indent=2, ensure_ascii=False))
        log(f"rapport : {REPORT_FILE}")
        return

    # --- mode entraînement complet ---
    splits = M.split_origins(data)
    log(f"origines hebdomadaires : {len(splits['train'])} entraînement, {len(splits['valid'])} validation, {len(splits['test'])} test | horizon {total} jours depuis la fin des données ({data_end.date()}), prévision écrite du {first.date()} au {last.date()}")

    train, valid = M.build_dataset(data, splits["train"]), M.build_dataset(data, splits["valid"])
    model = M.fit(train, valid)
    n_trees = M.best_iteration(model)
    log(f"entraînement : {len(train):,} lignes, {n_trees} arbres")

    stockouts = pd.read_csv(config.RAW_DIR / "ground_truth" / "stockout_episodes.csv", parse_dates=["start", "end"])  # evaluation only
    test = M.evaluate(data, model, splits["test"], stockouts)
    frame = test.pop("_frame")
    overall = test["overall"]
    per_product = test["total_per_product"]
    best_baseline = min(M.BASELINES, key=lambda k: per_product[k]["wape"])
    log(f"TEST total par produit sur {total} jours (depuis la fin des données) : WAPE {per_product['model']['wape']:.3f} vs {per_product[best_baseline]['wape']:.3f} ({best_baseline}) | biais {per_product['model']['bias']:+.1%}")
    by_level = test["total_by_level"]
    log("TEST même total à trois niveaux (modèle vs " + best_baseline + ") : " + ", ".join(f"{k} {v['model']['wape']:.1%} vs {v[best_baseline]['wape']:.1%}" for k, v in by_level.items()))
    log(f"TEST par jour : WAPE {overall['model']['wape']:.3f} vs {min(v['wape'] for k, v in overall.items() if k != 'model'):.3f} (bruit de Poisson élevé sur les petits comptes)")

    promo = M.discount_test(data, model, int(splits["test"][-1]))
    log(f"remise de {promo['discount_percent']:.0f} % : ventes prévues x{promo['ratio_total']:.2f} (attendu 1,5 à 1,9)")

    # Final model: all origins whose forecast days have been observed (including validation and test).
    full_train = M.build_dataset(data, F.origins(data))
    final = M.fit(full_train, None, n_estimators=int(n_trees * 1.1) + 1)
    forecast = M.forecast(data, final, version)
    forecast = forecast[forecast["target_date"] >= first].reset_index(drop=True)  # drop the days before today
    log(f"modèle final : {len(full_train):,} lignes ; prévision du {forecast['target_date'].min().date()} au {forecast['target_date'].max().date()}")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.MODELS_DIR / f"{version}.joblib"
    joblib.dump({"model": final, "features": F.FEATURES, "version": version, "trained_until": str(data.date(data.n_days - 1).date())}, model_path)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(CSV_FILE, index=False)
    log(f"CSV : {CSV_FILE}")

    written = 0
    if db.use_database() and not args.dry_run:
        written = db.write_demand_forecasts(forecast)
        log(f"{written:,} lignes écrites dans demand_forecasts")
    else:
        log("base non modifiée (--dry-run ou DATABASE_URL absent)")

    gain = pd.Series(final.booster_.feature_importance("gain"), index=F.FEATURES)
    report = {
        "model_version": version, "data_end": str((data_end - pd.Timedelta(days=1)).date()), "forecast_from": str(first.date()), "forecast_to": str(last.date()),
        "horizon_days": days, "horizon_from_data_end": total,
        "demand_definition": "unités des lignes de commandes non annulées (les commandes retournées comptent comme vendues)",
        "split": {k: [str(data.date(int(v[0])).date()), str(data.date(int(v[-1])).date())] for k, v in splits.items()},
        "params": {**M.PARAMS, "n_estimators_validation": n_trees},
        "test": test, "discount_test": promo,
        "feature_importance_top15": (gain / gain.sum()).sort_values(ascending=False).head(15).to_dict(),
        "figure": plots.total_forecast(frame, data, test["total_by_level"], best_baseline),
        "model_file": str(model_path), "rows_written_to_db": written,
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(_round(report), indent=2, ensure_ascii=False))
    log(f"rapport : {REPORT_FILE}")

if __name__ == "__main__":
    main()
