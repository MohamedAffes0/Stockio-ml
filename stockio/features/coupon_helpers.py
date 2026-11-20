"""
Shared utilities for coupon features (M5).

Imported by coupon.py (training cohorts) and coupon_affinity.py (product scoring).
"""

import numpy as np
import pandas as pd

from stockio.features.calendar import load_calendar, window_features
from stockio.features.profile import INCOME, REGION


def _parse_orders(orders: pd.DataFrame) -> pd.DataFrame:
    df = orders.copy()
    df["ordered_at"] = pd.to_datetime(df["ordered_at"])
    if "total" not in df.columns:
        df["total"] = 0.0
    if "discount_total" not in df.columns:
        df["discount_total"] = 0.0
    if "coupon_id" not in df.columns:
        df["coupon_id"] = None
    return df


def _parse_personal_coupons(coupons: pd.DataFrame) -> pd.DataFrame:
    df = coupons[coupons["client_id"].notna()].copy()
    df["client_id"] = df["client_id"].astype(int)
    df["starts_at"] = pd.to_datetime(df["starts_at"])
    df["ends_at"] = pd.to_datetime(df["ends_at"])
    return df


def _redeemed_coupon_ids(nc_orders: pd.DataFrame) -> set:
    used = nc_orders[nc_orders["coupon_id"].notna()]["coupon_id"]
    return set(used.astype(int).unique())


def _compute_rfm(prior: pd.DataFrame, returned: pd.DataFrame,
                    batch_date: pd.Timestamp) -> pd.DataFrame:
    """RFM metrics for all clients computed from past orders."""
    cutoff_90 = batch_date - pd.Timedelta(days=90)

    last_order = prior.groupby("client_id")["ordered_at"].max()
    recency = ((batch_date - last_order).dt.days).astype(int)
    freq_total = prior.groupby("client_id").size().rename("frequency_total")
    freq_90 = (prior[prior["ordered_at"] >= cutoff_90]
                .groupby("client_id").size()
                .rename("frequency_90d")
                .reindex(freq_total.index, fill_value=0))
    monetary = prior.groupby("client_id")["total"].agg(["mean", "sum"])
    monetary.columns = ["avg_order_value", "total_spend"]
    ret_cnt = returned.groupby("client_id").size().rename("ret_cnt")

    # Fraction of orders with coupon or discount — proxy for price-hunter behaviour
    disc_flag = prior["coupon_id"].notna()
    if "discount_total" in prior.columns:
        disc_flag = disc_flag | (prior["discount_total"].fillna(0) > 0)
    disc_sensitivity = (
        disc_flag.groupby(prior["client_id"]).sum() / freq_total.clip(lower=1)
    ).rename("discount_sensitivity")

    rfm = pd.concat([recency.rename("recency_days"), freq_total, freq_90, monetary], axis=1)
    rfm = rfm.join(ret_cnt, how="left")
    rfm["ret_cnt"] = rfm["ret_cnt"].fillna(0)
    rfm["return_rate"] = rfm["ret_cnt"] / rfm["frequency_total"].clip(lower=1)
    rfm = rfm.join(disc_sensitivity, how="left")
    rfm["discount_sensitivity"] = rfm["discount_sensitivity"].fillna(0.0)
    return rfm.drop(columns=["ret_cnt"])


def _compute_coupon_history(personal: pd.DataFrame, redeemed_ids: set,
                                batch_date: pd.Timestamp) -> pd.DataFrame:
    """Number of coupons received and redemption rate before batch_date."""
    prior_coups = personal[personal["starts_at"] < batch_date].copy()
    if prior_coups.empty:
        return pd.DataFrame(
            columns=["client_id", "n_prior_coupons", "prior_redemption_rate"]
        ).set_index("client_id")
    prior_coups["redeemed"] = prior_coups["id"].isin(redeemed_ids).astype(int)
    hist = prior_coups.groupby("client_id").agg(
        n_prior_coupons=("id", "count"),
        n_redeemed=("redeemed", "sum"),
    )
    hist["prior_redemption_rate"] = hist["n_redeemed"] / hist["n_prior_coupons"].clip(lower=1)
    return hist[["n_prior_coupons", "prior_redemption_rate"]]


def _build_profile_df(clients: pd.DataFrame, batch_date: pd.Timestamp) -> pd.DataFrame:
    """Encode profile variables (only when consent_profiling = TRUE)."""
    df = clients.copy()
    if "user_id" in df.columns:
        df = df.rename(columns={"user_id": "client_id"})
    df["c_sex"] = (df["sex"] == "F").astype(int)
    df["c_region"] = df["governorate"].map(REGION).fillna(1).astype(int)
    df["c_income"] = df["income_bracket"].map(INCOME).fillna(1).astype(int)
    df["birth_date"] = pd.to_datetime(df["birth_date"])
    df["c_age"] = ((batch_date - df["birth_date"]).dt.days / 365.25).fillna(30).clip(lower=10).astype(int)

    no_consent = ~df["consent_profiling"].fillna(False)
    df.loc[no_consent, ["c_sex", "c_region", "c_income", "c_age"]] = [0, 1, 1, 30]

    return df.set_index("client_id")[["c_age", "c_sex", "c_region", "c_income"]]


def _calendar_features(calendar_days: pd.DataFrame, batch_date: pd.Timestamp,
                        window_days: int = 14) -> dict:
    """Calendar features for a window starting at batch_date."""
    cal_start = batch_date.normalize()
    try:
        cal = load_calendar(calendar_days, cal_start)
        if len(cal.ram) >= window_days:
            wf = window_features(cal, 0, window_days)
            return {
                "cal_eid_days": float(wf.get("k_eid_days", 60.0)),
                "cal_ramadan_days": float(wf.get("k_ram", 0.0)),
                "cal_holiday_days": float(wf.get("k_eid", 0.0)),
                "cal_weekend_days": float(wf.get("k_bf", 0.0)),
            }
    except Exception:
        pass
    return {"cal_eid_days": 60.0, "cal_ramadan_days": 0.0,
            "cal_holiday_days": 0.0, "cal_weekend_days": 0.0}


def _build_rows(
    client_ids: list[int],
    rfm: pd.DataFrame,
    coup_hist: pd.DataFrame,
    profile_df: pd.DataFrame,
    cal_feats: dict,
    batch_date: pd.Timestamp,
    converters: set,
) -> pd.DataFrame:
    """Build a feature DataFrame for a list of clients (vectorised)."""
    base = pd.DataFrame({"client_id": client_ids})

    rfm_reset = rfm.reset_index() if rfm.index.name == "client_id" else rfm.reset_index(drop=True)
    if "client_id" not in rfm_reset.columns:
        rfm_reset.insert(0, "client_id", rfm.index)

    coup_reset = coup_hist.reset_index() if coup_hist.index.name == "client_id" else coup_hist
    prof_reset = profile_df.reset_index() if profile_df.index.name == "client_id" else profile_df

    base = base.merge(rfm_reset, on="client_id", how="left")
    base = base.merge(coup_reset, on="client_id", how="left")
    base = base.merge(prof_reset, on="client_id", how="left")

    defaults = {
        "recency_days": 999, "frequency_total": 0, "frequency_90d": 0,
        "avg_order_value": 0.0, "total_spend": 0.0, "return_rate": 0.0,
        "discount_sensitivity": 0.0,
        "n_prior_coupons": 0, "prior_redemption_rate": 0.0,
        "c_age": 30, "c_sex": 0, "c_region": 1, "c_income": 1,
    }
    base = base.fillna(defaults)

    base["batch_date"] = batch_date
    base["outcome"] = base["client_id"].isin(converters).astype(int)
    for k, v in cal_feats.items():
        base[k] = v

    return base
