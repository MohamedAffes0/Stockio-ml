"""
M4 delivery delay risk: train model, evaluate, write alerts for open deliveries.

    uv run python -m stockio.jobs.delivery_alerts [--dry-run] [--model-version V]

Steps:
    1. Load completed deliveries with temporal split (train / val / test).
    2. Train LightGBM binary classifier with early stopping on validation set.
    3. Evaluate on test set (AUC ROC, AUC PR, Brier, F1, baselines).
    4. Train final model on train+val, choose threshold on validation set.
    5. Save model to models/delivery-AAAAMMJJ.joblib.
    6. Score open deliveries (assigned / in_transit) and write alerts.
    7. Write report to reports/delivery_metrics.json.

Without DATABASE_URL, or with --dry-run, nothing is written to the database.
"""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from stockio import config, db
from stockio.features.delivery import FEATURES, build_features, load_data
from stockio.models import delivery as M

REPORT_FILE = config.REPORTS_DIR / "delivery_metrics.json"

MIN_TRAIN_ROWS = 500
MIN_EVAL_ROWS = 100  # per month, for validation and test

def _compute_split_dates(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """
    Compute split dates dynamically from the data:
        test  = latest month with enough deliveries, as well as the month before
        valid = month before test
        train = everything before valid
    A few recent deliveries (tests in the application, start of a month) must not become the test set.
    Returns (valid_start, test_start, test_end).
    """
    counts = df["shipped_at"].dt.to_period("M").value_counts()
    usable = [m for m in counts.index if counts[m] >= MIN_EVAL_ROWS and counts.get(m - 1, 0) >= MIN_EVAL_ROWS]
    if not usable:
        raise ValueError(f"Données insuffisantes : il faut deux mois consécutifs d'au moins {MIN_EVAL_ROWS} livraisons.")
    test_month = max(usable)
    test_start = test_month.to_timestamp()
    test_end = (test_month + 1).to_timestamp() - pd.Timedelta(days=1)
    valid_start = (test_month - 1).to_timestamp()
    return valid_start, test_start, test_end

def _split(df: pd.DataFrame, valid_start: pd.Timestamp, test_start: pd.Timestamp,
            test_end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df[df["shipped_at"] < valid_start]
    valid = df[(df["shipped_at"] >= valid_start) & (df["shipped_at"] < test_start)]
    test  = df[(df["shipped_at"] >= test_start)  & (df["shipped_at"] <= test_end)]
    return train, valid, test

def _carrier_delay_rate_for_open(completed: pd.DataFrame, open_df: pd.DataFrame,
                                    global_rate: float) -> pd.Series:
    """
    Compute carrier_delay_rate for open deliveries using only completed deliveries as history.
    Returns a Series indexed like open_df.
    """
    rates = completed.groupby("carrier_id")["is_delayed"].mean()
    return open_df["carrier_id"].map(rates).fillna(global_rate)

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dry-run", action="store_true", help="n'écrit pas dans la base (CSV seulement)")
    ap.add_argument("--model-version", help="nom de la version (défaut : delivery-AAAAMMJJ)")
    args = ap.parse_args(argv)
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    # --- Load completed deliveries ---
    log("chargement des données...")
    df = load_data()
    version = args.model_version or f"delivery-{pd.Timestamp.now():%Y%m%d}"

    valid_start, test_start, test_end = _compute_split_dates(df)
    train_df, valid_df, test_df = _split(df, valid_start, test_start, test_end)
    log(f"découpe : train < {valid_start.date()} | valid {valid_start.date()} → {test_start.date()} | test {test_start.date()} → {test_end.date()}")
    log(
        f"découpe temporelle : train {len(train_df):,} / valid {len(valid_df):,} / test {len(test_df):,} livraisons | "
        f"taux de retard : train {train_df['is_delayed'].mean():.1%}, valid {valid_df['is_delayed'].mean():.1%}, "
        f"test {test_df['is_delayed'].mean():.1%}"
    )

    if len(train_df) < MIN_TRAIN_ROWS or len(valid_df) < MIN_EVAL_ROWS or len(test_df) < MIN_EVAL_ROWS:
        raise ValueError("Données insuffisantes pour la découpe temporelle.")

    X_train, y_train = build_features(train_df)
    X_valid, y_valid = build_features(valid_df)
    X_test,  y_test = build_features(test_df)

    # --- Train ---
    log("entraînement...")
    model = M.fit(X_train, y_train, X_valid, y_valid)
    n_trees = int(model.best_iteration_ or model.n_estimators)
    log(f"best iteration : {n_trees} arbres")

    # --- Evaluate on test ---
    threshold = M.best_threshold(model, X_valid, y_valid)
    metrics = M.evaluate(model, X_test, y_test, threshold)
    baselines = M.evaluate_baselines(X_test, y_test)

    log(
        f"TEST : AUC ROC {metrics['auc_roc']:.3f} vs {baselines['mean_rate']['auc_roc']:.3f} (taux moyen), "
        f"{baselines['logistic_distance']['auc_roc']:.3f} (logistique distance) | "
        f"AUC PR {metrics['auc_pr']:.3f} | Brier {metrics['brier_score']:.3f} | "
        f"F1 {metrics['f1']:.3f} (seuil {threshold:.2f})"
    )

    # Sanity check: Aïd eve should have higher average risk
    test_eid = test_df[test_df["is_before_eid"] == 1]
    test_norm = test_df[test_df["is_before_eid"] == 0]
    if len(test_eid) > 0:
        risk_eid  = M.predict_proba(model, build_features(test_eid)[0]).mean()
        risk_norm = M.predict_proba(model, build_features(test_norm)[0]).mean()
        log(f"contrôle de bon sens : risque moyen veille Aïd {risk_eid:.3f} vs jours normaux {risk_norm:.3f} "
            f"(attendu ×1,8 — ratio {risk_eid / risk_norm:.2f})")

    # --- Final model on train + valid ---
    log("modèle final sur train+val...")
    df_trainval = pd.concat([train_df, valid_df], ignore_index=True)
    X_tv, y_tv = build_features(df_trainval)
    final = M.fit(X_tv, y_tv, X_valid, y_valid)
    final_threshold = M.best_threshold(final, X_valid, y_valid)

    gain = pd.Series(final.booster_.feature_importance("gain"), index=FEATURES)
    importance = (gain / gain.sum()).sort_values(ascending=False).head(10).to_dict()

    # --- Save model ---
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.MODELS_DIR / f"{version}.joblib"
    joblib.dump({
        "model": final,
        "features": FEATURES,
        "threshold": final_threshold,
        "version": version,
        "trained_until": str(df_trainval["shipped_at"].max().date()),
    }, model_path)
    log(f"modèle sauvegardé : {model_path}")

    # --- Score open deliveries ---
    log("chargement des livraisons ouvertes...")
    tables = db.load_tables("deliveries", "orders", "order_items", "carriers", "calendar_days")
    open_df = tables["deliveries"][tables["deliveries"]["status"].isin(["assigned", "in_transit"])].copy()
    log(f"{len(open_df)} livraisons ouvertes à scorer")

    n_alerts = 0
    alert_rows = []
    if len(open_df) > 0:
        # Build features for open deliveries (same join as load_data, but without target)
        orders = tables["orders"]
        items = tables["order_items"]
        carriers = tables["carriers"]
        cal = tables["calendar_days"]

        # carrier_delay_rate from completed deliveries
        global_rate = float(df["is_delayed"].mean())
        open_df["carrier_delay_rate"] = _carrier_delay_rate_for_open(df, open_df, global_rate)

        # Joins
        from stockio.features.delivery import _black_friday_mask, VEHICLE_TYPES
        from stockio.features.profile import REGION as _REGION
        import numpy as _np

        n_items = items.groupby("order_id")["quantity"].sum().rename("n_items")
        orders_aug = orders[["id", "governorate", "total"]].merge(n_items, left_on="id", right_index=True, how="left")
        open_df = open_df.merge(orders_aug.rename(columns={"id": "order_id"}), on="order_id", how="left")

        carriers_sm = carriers[["user_id", "vehicle_type", "zone"]].rename(columns={"user_id": "carrier_id"})
        open_df = open_df.merge(carriers_sm, on="carrier_id", how="left")

        cal["day"] = pd.to_datetime(cal["day"]).dt.normalize()
        shipped_day = open_df["shipped_at"].dt.normalize()
        cal_map = cal.set_index("day")

        open_df["shipped_dow"] = shipped_day.dt.day_of_week
        open_df["is_weekend"] = (open_df["shipped_dow"] >= 5).astype(int)

        _ramadan = cal_map["is_ramadan"] if "is_ramadan" in cal_map.columns else pd.Series(dtype=float)
        open_df["is_ramadan"] = shipped_day.map(_ramadan).fillna(0).astype(int)

        if "days_to_next_eid" in cal_map.columns:
            open_df["days_to_next_eid"] = shipped_day.map(cal_map["days_to_next_eid"]).fillna(60).clip(upper=60)
            open_df["is_before_eid"] = (open_df["days_to_next_eid"] <= 1).astype(int)
        else:
            open_df["days_to_next_eid"] = 60.0
            open_df["is_before_eid"] = 0

        _holiday = cal_map["is_public_holiday"] if "is_public_holiday" in cal_map.columns else pd.Series(dtype=float)
        open_df["is_holiday"] = shipped_day.map(_holiday).fillna(0).astype(int)
        open_df["is_black_friday"] = _black_friday_mask(shipped_day).astype(int)

        open_df["promised_days"] = ((open_df["promised_at"] - open_df["shipped_at"]).dt.total_seconds() / 86400).clip(lower=0)
        open_df["governorate_region"] = open_df["governorate"].map(_REGION).fillna(1)
        open_df["vehicle_enc"] = open_df["vehicle_type"].map({v: i for i, v in enumerate(VEHICLE_TYPES)}).fillna(0)
        open_df["distance_km"] = open_df["distance_km"].fillna(open_df["distance_km"].median())
        open_df["n_items"] = open_df["n_items"].fillna(1)
        open_df["total"] = open_df["total"].fillna(open_df["total"].median())

        X_open = open_df[FEATURES]
        scores = M.predict_proba(final, X_open)
        open_df["risk_score"] = scores

        at_risk = open_df[scores >= final_threshold].copy()
        n_alerts = len(at_risk)
        log(f"{n_alerts} livraisons à risque sur {len(open_df)} ouvertes (seuil {final_threshold:.2f})")

        for row in at_risk.itertuples(index=False):
            X_row = pd.DataFrame([{f: getattr(row, f) for f in FEATURES}])
            factors = M.top_shap_factors(final, X_row, FEATURES)
            labels = M.factor_labels(factors)
            msg = f"Risque de retard {row.risk_score:.0%} — livraison #{row.id}. Facteurs : {', '.join(labels)}."
            alert_rows.append(("delivery_delay_risk", "delivery", int(row.id), "warning", msg))

    # Written even when empty: every open delivery was scored, so the other delay alerts are over.
    alerts_df = pd.DataFrame(alert_rows, columns=["alert_type", "entity_type", "entity_id", "severity", "message"])
    if db.use_database() and not args.dry_run:
        written = db.write_alerts(alerts_df, "delivery", complete_types=("delivery_delay_risk",))
        log(f"{written['created']} alertes créées, {written['updated']} mises à jour, {written['resolved']} résolues dans la base")
    else:
        csv_path = config.PROCESSED_DIR / "delivery_alerts.csv"
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        alerts_df.to_csv(csv_path, index=False)
        log(f"base non modifiée — CSV : {csv_path}")

    # --- Report ---
    report = {
        "model_version":  version,
        "split": {
            "train": [None, str(valid_start.date())],
            "valid": [str(valid_start.date()), str(test_start.date())],
            "test": [str(test_start.date()), str(test_end.date())],
        },
        "metrics": metrics,
        "baselines": baselines,
        "threshold": round(final_threshold, 4),
        "feature_importance_top10": {k: round(v, 4) for k, v in importance.items()},
        "open_deliveries": len(open_df),
        "alerts_created": n_alerts,
        "model_file": str(model_path),
        "note": (
            "Données synthétiques. Un bon score prouve que le pipeline retrouve les règles du générateur "
            "(retards ×1,8 la veille de l'Aïd, transporteurs lents), pas qu'il fonctionne sur de vraies données."
        ),
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    log(f"rapport : {REPORT_FILE}")


if __name__ == "__main__":
    main()
