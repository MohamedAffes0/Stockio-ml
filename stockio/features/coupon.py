"""
M5 — Features for the coupon-targeting uplift model.

Builds treatment/control cohorts from personal coupon campaigns.
Each monthly batch provides:
    - Treated  (T=1): clients who received a coupon
    - Controls (T=0): eligible clients not selected (subsampled at CONTROL_RATIO × n_treated)
    - Outcome  (Y=1): non-cancelled order within 14 days of starts_at
"""

import numpy as np
import pandas as pd

from stockio import config, db
from stockio.features.coupon_helpers import (
    _build_profile_df,
    _build_rows,
    _calendar_features,
    _compute_coupon_history,
    _compute_rfm,
    _parse_orders,
    _parse_personal_coupons,
    _redeemed_coupon_ids,
)

FEATURES = [
    "recency_days", # days since last order
    "frequency_90d", # orders in the last 90 days
    "frequency_total", # total orders
    "avg_order_value", # average basket value
    "total_spend", # total spend
    "return_rate", # return rate
    "discount_sensitivity", # fraction of orders using a coupon or discount (price-hunter proxy)
    "n_prior_coupons", # personal coupons received before this batch
    "prior_redemption_rate", # redemption rate of past coupons
    "discount_percent", # coupon value (10/15/20/25 %)
    "min_order_amount", # minimum order amount (0/50/80)
    "c_age", # client age (if consent)
    "c_sex", # sex (0=M, 1=F) (if consent)
    "c_region", # region (0=north, 1=centre, 2=south) (if consent)
    "c_income", # ordinal income bracket (if consent)
    "cal_eid_days", # days to next Eid within the window
    "cal_ramadan_days", # fraction of Ramadan days in the window
    "cal_holiday_days", # fraction of public holiday / Eid days in the window
    "cal_weekend_days", # fraction of Black Friday days in the window
]

CONTROL_RATIO = 5 # control clients per treated in the training cohort
OUTCOME_WINDOW = 14 # days after starts_at used to measure the outcome
MIN_INACTIVE_DAYS = 1 # minimum inactivity to be eligible (1 = any client with at least 1 order)


def load_data(
    cutoff: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, float]:
    """
    Load all cohorts (treatment + control) up to cutoff.

    Returns (df, true_propensity) where true_propensity is the batch-averaged
    n_treated / n_eligible_total (before control subsampling).
    This corrected propensity is required for the X-learner.
    """
    tables = db.load_tables("coupons", "orders", "clients", "calendar_days")
    return _build_cohorts(tables, cutoff)


def build_candidate_features(
    cutoff: pd.Timestamp | None = None,
    discount_percent: int = 10,
    min_order_amount: int = 0,
) -> pd.DataFrame:
    """
    Build features for all eligible clients at cutoff.
    Used by the API to score candidates for the next campaign.

    Returns a DataFrame with columns: client_id, [FEATURES]
    """
    tables = db.load_tables("coupons", "orders", "clients", "calendar_days")
    cutoff = cutoff or pd.Timestamp.now().normalize()

    orders = _parse_orders(tables["orders"])
    nc_orders = orders[orders["status"] != "cancelled"]
    returned = orders[orders["status"] == "returned"]

    prior = nc_orders[nc_orders["ordered_at"] < cutoff]
    if prior.empty:
        return pd.DataFrame(columns=["client_id"] + FEATURES)

    last_order = prior.groupby("client_id")["ordered_at"].max()
    days_inactive = (cutoff - last_order).dt.days
    eligible = days_inactive[days_inactive >= MIN_INACTIVE_DAYS].index.tolist()
    if not eligible:
        return pd.DataFrame(columns=["client_id"] + FEATURES)

    rfm = _compute_rfm(prior, returned, cutoff)
    personal = _parse_personal_coupons(tables["coupons"])
    redeemed_ids = _redeemed_coupon_ids(nc_orders)
    coup_hist = _compute_coupon_history(personal, redeemed_ids, cutoff)
    profile_df = _build_profile_df(tables["clients"], batch_date=cutoff)
    cal_feats = _calendar_features(tables["calendar_days"], cutoff, OUTCOME_WINDOW)

    df = _build_rows(eligible, rfm, coup_hist, profile_df, cal_feats, cutoff, converters=set())
    df["discount_percent"] = discount_percent
    df["min_order_amount"] = min_order_amount

    for f in FEATURES:
        if f not in df.columns:
            df[f] = 0.0

    return df[["client_id"] + FEATURES].reset_index(drop=True)


def _build_cohorts(
    tables: dict,
    cutoff: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, float]:
    """
    Build treatment/control cohorts for all campaigns.

    Returns (df, true_propensity).
    true_propensity = mean(n_treated / n_eligible_total) across batches.
    The true propensity is much smaller than the subsampled dataset ratio
    (CONTROL_RATIO:1) and is required for a correctly weighted X-learner.
    """
    orders = _parse_orders(tables["orders"])
    nc_orders = orders[orders["status"] != "cancelled"]
    returned = orders[orders["status"] == "returned"]
    personal = _parse_personal_coupons(tables["coupons"])
    redeemed_ids = _redeemed_coupon_ids(nc_orders)

    batch_dates = sorted(personal["starts_at"].unique())
    if cutoff is not None:
        batch_dates = [d for d in batch_dates if d <= cutoff]

    rng = np.random.default_rng(config.SEED)
    all_dfs: list[pd.DataFrame] = []
    propensities: list[float] = []

    for batch_date in batch_dates:
        batch = personal[personal["starts_at"] == batch_date]
        treated_ids = batch["client_id"].astype(int).tolist()
        treated_set = set(treated_ids)

        prior = nc_orders[nc_orders["ordered_at"] < batch_date]
        eligible_ids = list(set(prior["client_id"].unique()) - treated_set)
        if not eligible_ids:
            continue

        # True propensity before control subsampling
        n_treated = len(treated_ids)
        n_eligible_total = n_treated + len(eligible_ids)
        propensities.append(n_treated / n_eligible_total)

        rfm = _compute_rfm(prior, returned, batch_date)
        coup_hist = _compute_coupon_history(personal, redeemed_ids, batch_date)
        profile_df = _build_profile_df(tables["clients"], batch_date=batch_date)
        cal_feats = _calendar_features(tables["calendar_days"], batch_date, OUTCOME_WINDOW)

        window_end = batch_date + pd.Timedelta(days=OUTCOME_WINDOW)
        converters = set(nc_orders[
            (nc_orders["ordered_at"] >= batch_date) &
            (nc_orders["ordered_at"] < window_end)
        ]["client_id"].unique())

        n_ctrl = min(len(eligible_ids), len(treated_ids) * CONTROL_RATIO)
        ctrl_sample = rng.choice(eligible_ids, size=n_ctrl, replace=False).tolist()
        med_disc = int(batch["discount_percent"].median())
        med_min = int(batch["min_order_amount"].median())

        t_df = _build_rows(treated_ids, rfm, coup_hist, profile_df, cal_feats, batch_date, converters)
        coupon_lookup = batch.set_index("client_id")[["discount_percent", "min_order_amount"]].astype(int)
        t_df["discount_percent"] = t_df["client_id"].map(coupon_lookup["discount_percent"]).fillna(med_disc).astype(int)
        t_df["min_order_amount"] = t_df["client_id"].map(coupon_lookup["min_order_amount"]).fillna(med_min).astype(int)
        t_df["treatment"] = 1

        c_df = _build_rows(ctrl_sample, rfm, coup_hist, profile_df, cal_feats, batch_date, converters)
        c_df["discount_percent"] = med_disc
        c_df["min_order_amount"] = med_min
        c_df["treatment"] = 0

        all_dfs.extend([t_df, c_df])

    true_propensity = float(np.mean(propensities)) if propensities else 0.02

    if not all_dfs:
        return pd.DataFrame(columns=["client_id", "batch_date", "treatment", "outcome"] + FEATURES), true_propensity

    result = pd.concat(all_dfs, ignore_index=True)
    cols = ["client_id", "batch_date", "treatment", "outcome"] + FEATURES
    for c in cols:
        if c not in result.columns:
            result[c] = 0

    # Cast all features to float (avoids object columns after merge/fillna)
    for f in FEATURES:
        result[f] = pd.to_numeric(result[f], errors="coerce").fillna(0).astype(float)

    return result[cols], true_propensity
