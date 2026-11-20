"""
M5 — Product affinity score for product-specific coupon targeting.

Used by POST /coupon/product_candidates: for a slow-moving product,
identifies the clients most likely to buy it when sent a coupon.
"""

import numpy as np
import pandas as pd

from stockio import db
from stockio.features.coupon_helpers import _parse_orders


def score_product_affinity(
    product_id: int,
    cutoff: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Product affinity score for all clients with at least one order.

    Columns: client_id, affinity_score (0–1), bought_product_before, category_purchases_count

    Delegates to _compute_product_affinity to be testable without a database.
    """
    tables = db.load_tables("orders", "order_items", "products")
    return _compute_product_affinity(tables, product_id, cutoff)


def _compute_product_affinity(
    tables: dict,
    product_id: int,
    cutoff: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Compute affinity for a given product from the supplied tables.

    Formula: category_ratio × recency_factor × novelty_factor × price_affinity (clipped to 1.0)
        category_ratio  : fraction of orders containing the category (last 6 months)
        recency_factor  : exp(−days/60) decay, 0 if the client never bought in the category
        novelty_factor  : 1.5 if the client never bought this product (discovery bonus), else 1.0
        price_affinity  : min(avg_cat_price, product_price) / max(...) — same price range

    price_affinity differentiates products within the same category at different price points.
    Orders after cutoff are excluded (no temporal leakage).
    """
    cutoff = cutoff or pd.Timestamp.now().normalize()

    products = tables["products"].copy()
    products["id"] = products["id"].astype(int)
    product_row = products[products["id"] == product_id]
    if product_row.empty:
        return pd.DataFrame(
            columns=["client_id", "affinity_score", "bought_product_before", "category_purchases_count"]
        )
    category_id = int(product_row.iloc[0]["category_id"])

    orders = _parse_orders(tables["orders"])
    nc = orders[orders["status"] != "cancelled"]
    nc = nc[nc["ordered_at"] < cutoff].copy()
    nc["id"] = nc["id"].astype(int)
    nc["client_id"] = nc["client_id"].astype(int)

    if nc.empty:
        return pd.DataFrame(
            columns=["client_id", "affinity_score", "bought_product_before", "category_purchases_count"]
        )

    # Order lines enriched with the product category
    items = tables["order_items"].copy()
    items["order_id"] = items["order_id"].astype(int)
    items["product_id"] = items["product_id"].astype(int)
    items = items[items["order_id"].isin(set(nc["id"].unique()))]

    products_slim = products[["id", "category_id"]].rename(columns={"id": "product_id"})
    items = items.merge(products_slim, on="product_id", how="left")
    items = items.merge(
        nc[["id", "client_id", "ordered_at"]].rename(columns={"id": "order_id"}),
        on="order_id",
        how="left",
    )
    items["client_id"] = items["client_id"].astype(int)

    # Items in the target category over the last 6 months
    cutoff_6m = cutoff - pd.Timedelta(days=180)
    cat_items = items[items["category_id"] == category_id].copy()
    cat_items_6m = cat_items[cat_items["ordered_at"] >= cutoff_6m]

    # Per-client metrics — always DataFrames to avoid reset_index column-name issues
    total_6m_df = (
        nc[nc["ordered_at"] >= cutoff_6m]
        .groupby("client_id")["id"]
        .nunique()
        .rename("total_6m")
        .reset_index()
    )
    cat_6m_df = (
        cat_items_6m.groupby("client_id")["order_id"]
        .nunique()
        .rename("cat_6m")
        .reset_index()
        if not cat_items_6m.empty
        else pd.DataFrame(columns=["client_id", "cat_6m"])
    )
    last_cat_df = (
        cat_items.groupby("client_id")["ordered_at"]
        .max()
        .rename("last_cat_date")
        .reset_index()
        if not cat_items.empty
        else pd.DataFrame(columns=["client_id", "last_cat_date"])
    )
    product_items = items[items["product_id"] == product_id]
    bought_before_df = (
        product_items.groupby("client_id")
        .size()
        .gt(0)
        .rename("bought_before")
        .reset_index()
        if not product_items.empty
        else pd.DataFrame(columns=["client_id", "bought_before"])
    )

    result = pd.DataFrame({"client_id": nc["client_id"].unique()})
    result = result.merge(cat_6m_df, on="client_id", how="left")
    result = result.merge(total_6m_df, on="client_id", how="left")
    result = result.merge(last_cat_df, on="client_id", how="left")
    result = result.merge(bought_before_df, on="client_id", how="left")

    result["cat_6m"] = result["cat_6m"].fillna(0).astype(int)
    result["total_6m"] = result["total_6m"].fillna(1).clip(lower=1).astype(int)
    result["bought_before"] = result["bought_before"].fillna(False)

    result["category_ratio"] = (result["cat_6m"] / result["total_6m"]).clip(0, 1)

    days_since = (cutoff - result["last_cat_date"]).dt.days.fillna(999)
    result["recency_factor"] = np.where(
        result["cat_6m"] > 0,
        np.exp(-days_since.clip(lower=0) / 60),
        0.0,
    )
    novelty = np.where(result["bought_before"], 1.0, 1.5)

    # Price affinity: does the client usually buy in this price range?
    # Differentiates products within the same category (e.g. entry-level vs premium).
    product_price = float(product_row.iloc[0]["unit_price"])
    if not cat_items.empty and "unit_price" in cat_items.columns:
        avg_price_df = (
            cat_items.groupby("client_id")["unit_price"]
            .mean()
            .rename("avg_cat_price")
            .reset_index()
        )
    else:
        avg_price_df = pd.DataFrame(columns=["client_id", "avg_cat_price"])

    result = result.merge(avg_price_df, on="client_id", how="left")
    result["avg_cat_price"] = result["avg_cat_price"].fillna(product_price)

    p = product_price if product_price > 0 else 1.0
    avg = result["avg_cat_price"].clip(lower=0.01)
    result["price_affinity"] = (np.minimum(avg, p) / np.maximum(avg, p)).clip(0, 1)

    result["affinity_score"] = (
        result["category_ratio"] * result["recency_factor"] * novelty * result["price_affinity"]
    ).clip(0, 1)
    result["bought_product_before"] = result["bought_before"]
    result["category_purchases_count"] = result["cat_6m"]

    return result[
        ["client_id", "affinity_score", "bought_product_before", "category_purchases_count"]
    ]
