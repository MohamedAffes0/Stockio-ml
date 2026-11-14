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
    u, n_p = data.units, data.units.shape[1]
    hist = u[:D]
    hf = {f"h_mean{w}": hist[-w:].mean(0) for w in WINDOWS}
    # same period last year: mean over the forecast window, and its ratio to the 28 days that preceded it
    a = D - 364
    if a >= 28:
        win = hist[a: a + data.horizon].mean(0)
        hf["h_ly_window"] = win
        hf["h_ly_ratio"] = (win + 0.05) / (hist[a - 28: a].mean(0) + 0.05)
    else:
        hf["h_ly_window"] = hf["h_ly_ratio"] = np.full(n_p, np.nan, np.float32)
    hf["h_zero28"] = (hist[-28:] == 0).mean(0)
    sold = hist > 0
    # days since the last sale (capped at 365)
    idx = np.where(sold, np.arange(D)[:, None], -1).max(0)
    hf["h_since_sale"] = np.minimum(np.where(idx < 0, 365, D - idx), 365).astype(np.float32)
    hf["h_promo28"] = data.promo[max(D - 28, 0):D].mean(0)
    hf["h_age"] = np.minimum(D - data.created_day, 3 * 365).astype(np.float32)

    H = data.horizon
    h = np.arange(H)
    t = D + h  # target days
    n = H * n_p
    row = {k: np.tile(v, H) for k, v in hf.items()}  # layout: horizon-major, product-minor
    dow = (data.start + pd.to_timedelta(t, unit="D")).dayofweek.to_numpy()
    # mean of the same weekday over the last 8 weeks: the target weekday's last occurrences before D
    last_same = t - 7 * (h // 7 + 1)
    row["h_dow8"] = np.concatenate([
        np.mean([u[ld - 7 * k] for k in range(8) if ld - 7 * k >= 0], axis=0) for ld in last_same])
    ly = [t_ - 364 for t_ in t]
    row["h_last_year"] = np.concatenate([
        u[max(a - 3, 0): a + 4].mean(0) if a >= 3 and a + 4 <= D else np.full(n_p, np.nan, np.float32) for a in ly])
    cal = data.cal
    day_feats = {"t_h": h, "t_dow": dow, "t_month": cal.month[t], "t_ram": cal.ram[t], "t_eid": cal.eid[t], "t_eid_days": cal.eid_days[t],
                    "t_school": cal.school[t], "t_summer": cal.summer[t], "t_sales": cal.sales[t], "t_bf": cal.bf[t], "t_holiday": data.holiday[t]}
    for k, v in day_feats.items():
        row[k] = np.repeat(np.asarray(v, np.float32), n_p)
    promo = data.promo[t] if promo_override is None else np.full((H, n_p), promo_override, np.float32)
    row["t_promo"] = promo.ravel()
    # promotion in the 7 days that follow: customers sometimes wait for it
    nxt = np.stack([data.promo[x + 1: x + 8].mean(0) for x in t]) if promo_override is None else promo
    row["t_promo_next7"] = nxt.ravel()
    row["p_price"] = np.tile(data.price, H)
    row["p_cat"] = np.tile(data.cat_of_p, H)
    row["p_perishable"] = np.tile(data.perishable, H)

    df = pd.DataFrame(row)[FEATURES].astype(np.float32)
    df.insert(0, "p", np.tile(np.arange(n_p), H))
    df.insert(1, "day", np.repeat(t, n_p))
    df.insert(2, "origin", D)
    if with_target:
        assert D + H <= data.n_days, "target days not observed yet"
        df["y"] = u[t].ravel()
    assert len(df) == n
    return df
