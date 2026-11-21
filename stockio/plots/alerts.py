"""M3 report charts: stock alert coverage and evaluation. Titles state the conclusion."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from stockio import config  # noqa: E402

OVERSTOCK_DAYS = 180  # copie locale pour éviter l'import circulaire avec jobs.alerts

BLUE, ORANGE, RED, GREY = "#2a78d6", "#eb6834", "#c0392b", "#a8a7a2"
GREEN = "#27ae60"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"


def _save(fig, name: str) -> str:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return str(path)


def cover_distribution(products: pd.DataFrame, mean_daily: pd.Series,
                        alerts: pd.DataFrame) -> str:
    """
    Scatter: couverture en jours vs délai fournisseur, coloré par type d'alerte.
    Montre où se situent les produits à risque.
    """
    p = products[["id", "name", "category_id", "stock_quantity", "supplier_lead_days"]].copy()
    p["mean_daily"]  = p["id"].map(mean_daily).fillna(0)
    p["cover_days"]  = np.where(
        p["mean_daily"] > 0, p["stock_quantity"] / p["mean_daily"], np.nan
    )
    alert_map = alerts.set_index("entity_id")["alert_type"] if not alerts.empty else pd.Series(dtype=str)
    p["alert_type"] = p["id"].map(alert_map).fillna("ok")

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    color_map = {"ok": GREY, "overstock": BLUE, "stockout_risk": ORANGE}
    label_map = {"ok": "OK", "overstock": "surstock", "stockout_risk": "rupture imminente"}

    for atype, color in color_map.items():
        sub = p[p["alert_type"] == atype].dropna(subset=["cover_days"])
        ax.scatter(sub["supplier_lead_days"], sub["cover_days"],
                    color=color, alpha=0.55, s=18, label=label_map[atype], zorder=3)

    # Reference lines
    lead_range = np.linspace(0, p["supplier_lead_days"].max() + 5, 100)
    ax.plot(lead_range, lead_range, color=ORANGE, lw=1.2, ls="--", label="seuil rupture")
    ax.axhline(OVERSTOCK_DAYS, color=BLUE, lw=1.2, ls="--", label=f"seuil surstock ({OVERSTOCK_DAYS} j)")

    n_risk = int((p["alert_type"] == "stockout_risk").sum())
    n_over = int((p["alert_type"] == "overstock").sum())
    ax.set_title(
        f"{n_risk} produits en risque de rupture, {n_over} en surstock sur {len(p)} actifs",
        loc="left", color=INK, fontsize=10,
    )
    ax.set_xlabel("délai fournisseur (jours)", color=INK2)
    ax.set_ylabel("couverture actuelle (jours)", color=INK2)
    ax.set_ylim(bottom=0, top=min(p["cover_days"].quantile(0.98) * 1.1, OVERSTOCK_DAYS * 1.3))
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", color=GRID)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    return _save(fig, "alerts_cover_distribution.png")


def alert_breakdown(alerts: pd.DataFrame, products: pd.DataFrame) -> str:
    """
    Stacked horizontal bar per category: critical / warning / overstock / ok.
    """
    p = products[products["is_active"]][["id", "category_id"]].copy()
    p = p.rename(columns={"category_id": "category"})
    alert_map = alerts[["entity_id", "alert_type", "severity"]].copy() if not alerts.empty else pd.DataFrame(columns=["entity_id","alert_type","severity"])
    p = p.merge(alert_map.rename(columns={"entity_id": "id"}), on="id", how="left")
    p["label"] = "ok"
    p.loc[p["alert_type"] == "overstock",    "label"] = "surstock"
    p.loc[(p["alert_type"] == "stockout_risk") & (p["severity"] == "warning"),  "label"] = "rupture warning"
    p.loc[(p["alert_type"] == "stockout_risk") & (p["severity"] == "critical"), "label"] = "rupture critical"

    cats = p.groupby(["category", "label"]).size().unstack(fill_value=0)
    order = ["rupture critical", "rupture warning", "surstock", "ok"]
    for col in order:
        if col not in cats.columns:
            cats[col] = 0
    cats = cats[order].sort_values("rupture critical", ascending=True)

    colors = [RED, ORANGE, BLUE, GREY]
    fig, ax = plt.subplots(figsize=(8, max(4, len(cats) * 0.45)), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    left = np.zeros(len(cats))
    for col, color in zip(order, colors):
        vals = cats[col].values
        ax.barh(cats.index, vals, left=left, color=color, label=col, height=0.6)
        for i, (v, l) in enumerate(zip(vals, left)):
            if v > 0:
                ax.text(l + v / 2, i, str(int(v)), ha="center", va="center", fontsize=8, color="white" if color != GREY else INK2)
        left += vals

    n_alert = int((alerts["alert_type"] == "stockout_risk").sum()) if not alerts.empty else 0
    ax.set_title(f"Répartition des alertes par catégorie — {n_alert} ruptures imminentes", loc="left", color=INK, fontsize=10)
    ax.set_xlabel("nombre de produits actifs", color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(axis="x", color=GRID)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()

    return _save(fig, "alerts_breakdown.png")


def precision_recall_chart(metrics: dict) -> str:
    """
    Bar chart: précision, rappel, F1 du modèle vs ground truth.
    """
    labels = ["précision", "rappel", "F1"]
    values = [metrics["precision"], metrics["recall"], metrics["f1"]]
    colors = [BLUE, ORANGE, GREEN]

    fig, ax = plt.subplots(figsize=(5, 3.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    bars = ax.bar(labels, values, color=colors, width=0.5)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.0%}",
                ha="center", va="bottom", fontsize=11, color=INK)

    ax.set_ylim(0, 1.1)
    ax.set_title(
        f"M3 vs ground truth : précision {metrics['precision']:.0%}, rappel {metrics['recall']:.0%}",
        loc="left", color=INK, fontsize=10,
    )
    ax.set_ylabel("score", color=INK2)
    ax.grid(axis="y", color=GRID)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    return _save(fig, "alerts_precision_recall.png")
