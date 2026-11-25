"""
M3 stock alerts: stockout risk and overstock detection (admin page).

    uv run python -m stockio.jobs.alerts [--dry-run]

Reads demand forecasts from M2 (demand_forecasts table or data/processed/demand_forecasts.csv).
Writes to the `alerts` table (or CSV only with --dry-run / without DATABASE_URL).

Rules:
    cover_days = stock_quantity / mean_daily_forecast
    stockout_risk critical  : stock == 0  OR  cover_days < supplier_lead_days / 2
    stockout_risk warning   : cover_days < supplier_lead_days
    overstock warning       : cover_days > OVERSTOCK_DAYS (180 j)
"""

import argparse
import json
import math
import time

import pandas as pd

from stockio import config, db
from stockio.plots import alerts as plots

REPORT_FILE = config.REPORTS_DIR / "alerts_metrics.json"
CSV_FILE = config.PROCESSED_DIR / "alerts.csv"
OVERSTOCK_DAYS = 180
BUFFER_DAYS = 14  # safety buffer added to supplier_lead_days when computing suggested order qty

def compute_alerts(products: pd.DataFrame, mean_daily: pd.Series) -> pd.DataFrame:
    """
    Returns one row per alert for active products.

    products  : active products with id, name, stock_quantity, supplier_lead_days, reorder_point
    mean_daily: mean daily forecast per product_id (Series indexed by product_id)
    """
    p = products[["id", "name", "stock_quantity", "supplier_lead_days", "reorder_point"]].copy()
    p["mean_daily"] = p["id"].map(mean_daily).fillna(0).to_numpy()

    rows = []
    for r in p.itertuples(index=False):
        if r.stock_quantity == 0:
            needed = (
                math.ceil((r.supplier_lead_days + BUFFER_DAYS) * r.mean_daily)
                if r.mean_daily > 0
                else max(r.reorder_point, 10)
            )
            msg = f"Stock épuisé ({r.name}). Commander {needed} unités recommandé."
            rows.append(("stockout_risk", "product", int(r.id), "critical", msg))

        elif r.mean_daily > 0:
            cover = r.stock_quantity / r.mean_daily
            if cover < r.supplier_lead_days:
                severity = "critical" if cover < r.supplier_lead_days / 2 else "warning"
                needed = math.ceil((r.supplier_lead_days + BUFFER_DAYS) * r.mean_daily - r.stock_quantity)
                msg = (
                    f"Couverture {cover:.1f} j (délai fournisseur {r.supplier_lead_days} j). "
                    f"Commander {needed} unités recommandé."
                )
                rows.append(("stockout_risk", "product", int(r.id), severity, msg))
            elif cover > OVERSTOCK_DAYS:
                msg = f"Couverture {cover:.0f} j (seuil {OVERSTOCK_DAYS} j) — {r.name}."
                rows.append(("overstock", "product", int(r.id), "warning", msg))
        # mean_daily == 0 and stock > 0: demande inconnue, pas d'alerte

    return pd.DataFrame(rows, columns=["alert_type", "entity_type", "entity_id", "severity", "message"])


def evaluate(alerts: pd.DataFrame, gt_path) -> dict:
    """Precision, recall, F1 for stockout_risk against ground_truth/products_hidden.csv."""
    gt = pd.read_csv(gt_path)
    predicted = set(alerts.loc[alerts["alert_type"] == "stockout_risk", "entity_id"])
    gt["pred"] = gt["product_id"].isin(predicted)
    gt["actual"] = gt["stockout_risk"].astype(bool)
    tp = int((gt["pred"] & gt["actual"]).sum())
    fp = int((gt["pred"] & ~gt["actual"]).sum())
    fn = int((~gt["pred"] & gt["actual"]).sum())
    precision = tp / (tp + fp) if tp + fp > 0 else float("nan")
    recall    = tp / (tp + fn) if tp + fn > 0 else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else float("nan")
    return {
        "n_gt_products": len(gt),
        "n_stockout_true": int(gt["actual"].sum()),
        "n_stockout_predicted_in_gt": int(gt["pred"].sum()),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "note": (
            "Évaluation sur données synthétiques. "
            "Un bon score prouve que le pipeline retrouve les règles du générateur, "
            "pas qu'il fonctionne sur de vraies données."
        ),
    }

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dry-run", action="store_true", help="n'écrit pas dans la base (CSV seulement)")
    args = ap.parse_args(argv)
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    products = db.load_table("products")
    products = products[products["is_active"]].reset_index(drop=True)
    log(f"{len(products)} produits actifs chargés")

    forecasts = db.load_demand_forecasts()
    if forecasts.empty or forecasts["target_date"].isna().all():
        log("aucune prévision disponible — M3 ignoré (relancer après /forecast/retrain)")
        return
    log(
        f"{len(forecasts):,} lignes de prévisions chargées "
        f"({forecasts['target_date'].min().date()} → {forecasts['target_date'].max().date()})"
    )

    mean_daily = forecasts.groupby("product_id")["predicted_qty"].mean()
    alerts = compute_alerts(products, mean_daily)

    n_stockout = int((alerts["alert_type"] == "stockout_risk").sum())
    n_critical = int((alerts["severity"] == "critical").sum())
    n_overstock = int((alerts["alert_type"] == "overstock").sum())
    log(f"{n_stockout} alertes stockout_risk ({n_critical} critical), {n_overstock} alertes overstock")

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    alerts.to_csv(CSV_FILE, index=False)
    log(f"CSV : {CSV_FILE}")

    written = {"created": 0, "updated": 0, "resolved": 0}
    if db.use_database() and not args.dry_run:
        written = db.write_alerts(alerts, "product", complete_types=("stockout_risk", "overstock"))
        log(f"{written['created']} alertes créées, {written['updated']} mises à jour, {written['resolved']} résolues dans la base")
    else:
        log("base non modifiée (--dry-run ou DATABASE_URL absent)")

    metrics = evaluate(alerts, config.GROUND_TRUTH_DIR / "products_hidden.csv")
    log(
        f"évaluation (n={metrics['n_gt_products']}) : "
        f"précision {metrics['precision']:.2%}, rappel {metrics['recall']:.2%}, F1 {metrics['f1']:.2%}"
    )

    fig_cover = plots.cover_distribution(products, mean_daily, alerts)
    fig_breakdown = plots.alert_breakdown(alerts, products)
    fig_pr = plots.precision_recall_chart(metrics)
    log(f"figures : {fig_cover}, {fig_breakdown}, {fig_pr}")

    report = {
        "thresholds": {"overstock_days": OVERSTOCK_DAYS, "buffer_days": BUFFER_DAYS},
        "counts": {"stockout_risk": n_stockout, "overstock": n_overstock, "critical": n_critical},
        "db_write": written,
        "evaluation_vs_ground_truth": metrics,
        "figures": {
            "cover_distribution": fig_cover,
            "alert_breakdown": fig_breakdown,
            "precision_recall": fig_pr,
        },
        "csv_file": str(CSV_FILE),
        "note": "M3 est basé sur des règles, pas sur un modèle ML. Les données sont synthétiques.",
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    log(f"rapport : {REPORT_FILE}")

if __name__ == "__main__":
    main()
