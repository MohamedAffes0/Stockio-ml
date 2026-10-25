"""
Calendar and promotions, day by day from the first day of the data (day 0).
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

def day_index(series: pd.Series, start: pd.Timestamp) -> np.ndarray:
    """Day number (0 = start) for each date."""
    return (series.dt.normalize() - start).dt.days.to_numpy()

def load_calendar(calendar_days: pd.DataFrame, start: pd.Timestamp) -> SimpleNamespace:
    """Day-by-day vectors (Ramadan, Eid, back-to-school, summer, sales, Black Friday, month) from `start`."""
    cal_df = calendar_days[calendar_days["day"] >= start].sort_values("day").reset_index(drop=True)
    days = cal_df["day"]
    # Black Friday: use the week around the last Friday of November.
    bf = np.zeros(len(cal_df), bool)
    for y in days.dt.year.unique():
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30")
        friday = nov[nov.day_of_week == 4][-1]
        bf |= ((days >= friday - pd.Timedelta(days=3)) & (days <= friday + pd.Timedelta(days=3))).to_numpy()
    return SimpleNamespace(
        ram=cal_df["is_ramadan"].to_numpy(float), eid=cal_df["is_eid_period"].to_numpy(float),
        eid_days=cal_df["days_to_next_eid"].fillna(60).clip(upper=60).to_numpy(float),
        school=cal_df["is_back_to_school"].to_numpy(float), summer=cal_df["is_summer_season"].to_numpy(float),
        sales=cal_df["is_sales_period"].to_numpy(float), bf=bf.astype(float), month=days.dt.month.to_numpy(float),
    )

def window_features(cal: SimpleNamespace, D: int, horizon: int) -> dict:
    """Calendar summary for the [D, D + horizon) window: share of holiday, sales, and other days."""
    win = slice(D, D + horizon)
    return {
        "k_month": cal.month[D], "k_ram": cal.ram[win].mean(), "k_eid_days": cal.eid_days[D], "k_eid": cal.eid[win].mean(),
        "k_school": cal.school[win].mean(), "k_summer": cal.summer[win].mean(), "k_sales": cal.sales[win].mean(),
        "k_bf": cal.bf[win].mean(),
    }

def promo_matrix(promotions: pd.DataFrame, product_index: pd.Series, start: pd.Timestamp, n_days: int) -> np.ndarray:
    """Matrix (day, product): maximum discount percentage on that day (0 = no promotion)."""
    promo = np.zeros((n_days, len(product_index)), np.float32)
    for r in promotions.itertuples():
        if r.product_id not in product_index.index:
            continue
        d0 = max((r.starts_at.normalize() - start).days, 0)
        d1 = min((r.ends_at.normalize() - start).days, n_days - 1)
        j = product_index[r.product_id]
        promo[d0:d1 + 1, j] = np.maximum(promo[d0:d1 + 1, j], r.discount_percent)
    return promo
