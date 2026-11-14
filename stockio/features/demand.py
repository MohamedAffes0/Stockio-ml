"""
Demand forecast variables (M2): units sold per product and per day.

Prediction origin D (day number): history variables only use days < D, and we forecast days D .. D + horizon - 1
(`horizon` = number of days, 28 by default, 1 to MAX_HORIZON; it is stored in the data).
What is known in advance about the target day (weekday, calendar, planned promotion) is allowed.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd

from stockio import config, db
from stockio.features.calendar import day_index, load_calendar, promo_matrix

HORIZON = 28  # default number of days forecast from the origin
MAX_HORIZON = 90  # forecast days counted from the end of the data (stale days + days asked); beyond, too few origins
MIN_HISTORY = 91  # first origin: 91 days of history (longer windows use what exists)
WINDOWS = (7, 14, 28, 56, 91, 182, 364)

# Product-level variables (history at origin D), then variables of the target day.
HISTORY_FEATURES = [f"h_mean{w}" for w in WINDOWS] + ["h_zero28", "h_since_sale", "h_dow8", "h_last_year", "h_ly_window", "h_ly_ratio", "h_promo28", "h_age"]
TARGET_FEATURES = ["t_h", "t_dow", "t_month", "t_ram", "t_eid", "t_eid_days", "t_school", "t_summer", "t_sales", "t_bf",
                    "t_holiday", "t_promo", "t_promo_next7"]
PRODUCT_FEATURES = ["p_price", "p_cat", "p_perishable"]
FEATURES = HISTORY_FEATURES + TARGET_FEATURES + PRODUCT_FEATURES

@dataclass
class DemandData:
    units: np.ndarray  # (days, products): units sold; days 0 .. n_days - 1
    promo: np.ndarray  # (days + MAX_HORIZON + 7, products): discount % (known in advance, including the future)
    cal: SimpleNamespace
    holiday: np.ndarray  # (days + MAX_HORIZON + 7,)
    product_ids: np.ndarray
    cat_of_p: np.ndarray
    cat_names: list
    price: np.ndarray
    perishable: np.ndarray
    created_day: np.ndarray
    start: pd.Timestamp
    n_days: int  # number of days with data; "now" = day n_days
    horizon: int = HORIZON  # number of days forecast

    def date(self, day: int) -> pd.Timestamp:
        return self.start + pd.Timedelta(days=int(day))

def load_data(horizon: int = HORIZON) -> DemandData:
    """Load orders, promotions and calendar. Sales = lines of non-cancelled orders (returned orders were sold)."""
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError(f"horizon entre 1 et {MAX_HORIZON} jours (reçu : {horizon})")
    t = db.load_tables("orders", "order_items", "products", "categories", "promotions", "calendar_days")
    start = pd.Timestamp(config.DATA_START)
    products = t["products"][t["products"]["is_active"]].sort_values("id").reset_index(drop=True)
    pidx = pd.Series(np.arange(len(products)), index=products["id"].to_numpy())

    orders = t["orders"][t["orders"]["status"] != "cancelled"]
    lines = t["order_items"].merge(orders[["id", "ordered_at"]], left_on="order_id", right_on="id")
    lines = lines[lines["product_id"].isin(pidx.index)]
    n_days = int(day_index(orders["ordered_at"], start).max()) + 1
    units = np.zeros((n_days, len(products)), np.float32)
    np.add.at(units, (day_index(lines["ordered_at"], start), pidx[lines["product_id"]].to_numpy()), lines["quantity"].to_numpy())

    cal = load_calendar(t["calendar_days"], start)
    cal_df = t["calendar_days"][t["calendar_days"]["day"] >= start].sort_values("day")
    holiday = cal_df["is_public_holiday"].to_numpy(float)[: n_days + MAX_HORIZON + 7]
    cats = t["categories"].sort_values("id").reset_index(drop=True)
    cat_idx = pd.Series(np.arange(len(cats)), index=cats["id"].to_numpy())
    return DemandData(
        units=units, promo=promo_matrix(t["promotions"], pidx, start, n_days + MAX_HORIZON + 7), cal=cal, holiday=holiday,
        product_ids=products["id"].to_numpy(), cat_of_p=cat_idx[products["category_id"]].to_numpy(), cat_names=cats["name"].tolist(),
        price=products["unit_price"].to_numpy(np.float32), perishable=products["is_perishable"].to_numpy(np.float32),
        created_day=day_index(products["created_at"], start), start=start, n_days=n_days, horizon=horizon,
    )

def origins(data: DemandData, step: int = 7) -> np.ndarray:
    """Weekly origins aligned on "now" (same weekday as the final forecast), whose forecast days have all been observed."""
    last = data.n_days - data.horizon
    return np.arange(last, MIN_HISTORY - 1, -step)[::-1]

def build_rows(data: DemandData, D: int, with_target: bool = True, promo_override: float | None = None) -> pd.DataFrame:
    """One row per (product, target day) for the origin D. `promo_override`: force the discount of the target days."""
    units, n_products = data.units, data.units.shape[1]
    hist = units[:D]
    hist_feats = {f"h_mean{w}": hist[-w:].mean(0) for w in WINDOWS}
    # same period last year: mean over the forecast window, and its ratio to the 28 days that preceded it
    ly_anchor = D - 364
    if ly_anchor >= 28:
        last_year_win = hist[ly_anchor: ly_anchor + data.horizon].mean(0)
        hist_feats["h_ly_window"] = last_year_win
        hist_feats["h_ly_ratio"] = (last_year_win + 0.05) / (hist[ly_anchor - 28: ly_anchor].mean(0) + 0.05)
    else:
        hist_feats["h_ly_window"] = hist_feats["h_ly_ratio"] = np.full(n_products, np.nan, np.float32)
    hist_feats["h_zero28"] = (hist[-28:] == 0).mean(0)
    sold = hist > 0
    # days since the last sale (capped at 365)
    last_sale_idx = np.where(sold, np.arange(D)[:, None], -1).max(0)
    hist_feats["h_since_sale"] = np.minimum(np.where(last_sale_idx < 0, 365, D - last_sale_idx), 365).astype(np.float32)
    hist_feats["h_promo28"] = data.promo[max(D - 28, 0):D].mean(0)
    hist_feats["h_age"] = np.minimum(D - data.created_day, 3 * 365).astype(np.float32)

    horizon = data.horizon
    day_offset = np.arange(horizon)
    target_days = D + day_offset
    n_rows = horizon * n_products
    row = {k: np.tile(v, horizon) for k, v in hist_feats.items()}  # layout: horizon-major, product-minor
    dow = (data.start + pd.to_timedelta(target_days, unit="D")).day_of_week.to_numpy()
    # mean of the same weekday over the last 8 weeks — vectorised: build (horizon, 8) index matrix, gather, nanmean.
    last_same = target_days - 7 * (day_offset // 7 + 1)
    dow_idx = last_same[:, None] - 7 * np.arange(8)  # (horizon, 8)
    valid_dow = dow_idx >= 0
    gathered_dow = units[np.where(valid_dow, dow_idx, 0)].astype(np.float32)  # (horizon, 8, n_products)
    gathered_dow[~valid_dow] = np.nan
    row["h_dow8"] = np.nanmean(gathered_dow, axis=1).ravel()

    # same period last year: mean over a ±3-day window — vectorised.
    last_year_days = target_days - 364  # (horizon,)
    valid_ly = (last_year_days >= 3) & (last_year_days + 4 <= D)  # window fully observed before D
    ly_idx = last_year_days[:, None] + np.arange(-3, 4)  # (horizon, 7)
    gathered_ly = units[np.clip(ly_idx, 0, len(units) - 1)].astype(np.float32)  # (horizon, 7, n_products)
    mean_ly = gathered_ly.mean(axis=1)  # (horizon, n_products)
    mean_ly[~valid_ly] = np.nan
    row["h_last_year"] = mean_ly.ravel()
    cal = data.cal
    day_feats = {
        "t_h": day_offset, "t_dow": dow,
        "t_month": cal.month[target_days], "t_ram": cal.ram[target_days],
        "t_eid": cal.eid[target_days], "t_eid_days": cal.eid_days[target_days],
        "t_school": cal.school[target_days], "t_summer": cal.summer[target_days],
        "t_sales": cal.sales[target_days], "t_bf": cal.bf[target_days],
        "t_holiday": data.holiday[target_days],
    }
    for k, v in day_feats.items():
        row[k] = np.repeat(np.asarray(v, np.float32), n_products)
    promo = data.promo[target_days] if promo_override is None else np.full((horizon, n_products), promo_override, np.float32)
    row["t_promo"] = promo.ravel()
    # promotion in the 7 days that follow: customers sometimes wait for it — vectorised.
    nxt = data.promo[target_days[:, None] + np.arange(1, 8)].mean(axis=1) if promo_override is None else promo  # (horizon, n_products)
    row["t_promo_next7"] = nxt.ravel()
    row["p_price"] = np.tile(data.price, horizon)
    row["p_cat"] = np.tile(data.cat_of_p, horizon)
    row["p_perishable"] = np.tile(data.perishable, horizon)

    df = pd.DataFrame(row)[FEATURES].astype(np.float32)
    df.insert(0, "p", np.tile(np.arange(n_products), horizon))
    df.insert(1, "day", np.repeat(target_days, n_products))
    df.insert(2, "origin", D)
    if with_target:
        assert D + horizon <= data.n_days, "target days not observed yet"
        df["y"] = units[target_days].ravel()
    assert len(df) == n_rows
    return df
