"""
Demand forecast model (M2): one global LightGBM with a Poisson loss, baselines and metrics.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from stockio import config
from stockio.features import demand as F

# Poisson loss: the target is a count with many zeros (79% of product-days have no sale).
PARAMS = dict(objective="poisson", n_estimators=6000, learning_rate=0.015, num_leaves=63, min_child_samples=200,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, random_state=config.SEED, n_jobs=-1, verbose=-1)

BASELINES = {
    "same weekday last week": "units sold on the same weekday, last week",
    "same weekday, 4 weeks": "mean of the same weekday over the last 4 weeks",
    "mean 28 days": "mean daily sales over the last 28 days",
}

def build_dataset(data: F.DemandData, origins) -> pd.DataFrame:
    return pd.concat([F.build_rows(data, int(D)) for D in origins], ignore_index=True)

def split_origins(data: F.DemandData, n_test: int = 10, n_valid: int = 9) -> dict:
    """Rolling origin, in time: test = the last weekly origins, valid = those before whose forecast days end before the test,
    train = those before whose forecast days end before the validation. A long horizon leaves fewer origins to train on."""
    o = F.origins(data)
    test = o[-n_test:]
    before_test = o[o + data.horizon <= test[0]]
    valid = before_test[-n_valid:]
    train = o[o + data.horizon <= valid[0]]
    if len(train) < 20:
        raise ValueError(f"horizon de {data.horizon} jours trop long : seulement {len(train)} origines d'entraînement")
    return {"train": train, "valid": valid, "test": test}

def fit(train: pd.DataFrame, valid: pd.DataFrame | None, n_estimators: int | None = None) -> lgb.LGBMRegressor:
    params = {**PARAMS, **({"n_estimators": n_estimators} if n_estimators else {})}
    model = lgb.LGBMRegressor(**params)
    if valid is None:
        return model.fit(train[F.FEATURES], train["y"], categorical_feature=["p_cat"])
    return model.fit(train[F.FEATURES], train["y"], eval_X=valid[F.FEATURES], eval_y=valid["y"], categorical_feature=["p_cat"],
                        callbacks=[lgb.early_stopping(50, verbose=False)])

def best_iteration(model: lgb.LGBMRegressor) -> int:
    return int(model.best_iteration_ or model.n_estimators)

def predict(model, rows: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict(rows[F.FEATURES]), 0, None)

def baseline_predictions(data: F.DemandData, rows: pd.DataFrame) -> dict:
    """The three baselines, from the same history as the model (days < origin)."""
    D = int(rows["origin"].iloc[0])
    t, p = rows["day"].to_numpy(), rows["p"].to_numpy()
    last = t - 7 * ((t - D) // 7 + 1)  # same weekday, last occurrence before D
    return {
        "same weekday last week": data.units[last, p],
        "same weekday, 4 weeks": np.mean([data.units[last - 7 * k, p] for k in range(4)], axis=0),
        "mean 28 days": rows["h_mean28"].to_numpy(),
    }

def scores(y: np.ndarray, pred: np.ndarray) -> dict:
    """WAPE (error / sales), MAE and bias (predicted / actual - 1) over a set of product-days."""
    total = float(y.sum())
    return {"wape": float(np.abs(y - pred).sum() / total) if total else float("nan"),
            "mae": float(np.abs(y - pred).mean()), "bias": float(pred.sum() / total - 1) if total else float("nan")}

def period_of(data: F.DemandData, day: np.ndarray) -> np.ndarray:
    """Period of the target day: Ramadan, back-to-school, sales, black friday or normal."""
    c = data.cal
    return np.select([c.ram[day] > 0, c.school[day] > 0, c.bf[day] > 0, c.sales[day] > 0], ["ramadan", "rentree", "black_friday", "soldes"], "normale")

def evaluate(data: F.DemandData, model, origins, stockouts: pd.DataFrame | None = None) -> dict:
    """Rolling origin: forecast the horizon from each origin and compare. Ground truth (stockouts) is only used to measure the bias."""
    frames = []
    for D in origins:
        rows = F.build_rows(data, int(D))
        rows["model"] = predict(model, rows)
        for k, v in baseline_predictions(data, rows).items():
            rows[k] = v
        frames.append(rows[["p", "day", "origin", "y", "model", "h_mean28", *BASELINES]])
    df = pd.concat(frames, ignore_index=True)
    methods = ["model", *BASELINES]
    y = df["y"].to_numpy()
    out = {"n_origins": len(origins), "n_product_days": len(df), "units_sold": float(y.sum()),
            "overall": {m: scores(y, df[m].to_numpy()) for m in methods}}

    # Per product over the horizon (what stock decisions need): total sold vs total forecast for each origin.
    per_prod = df.groupby(["origin", "p"])[["y", *methods]].sum()
    out["total_per_product"] = {m: scores(per_prod["y"].to_numpy(), per_prod[m].to_numpy()) for m in methods}
    # Same total over the horizon, at three levels: the error shrinks when sales are added up (random noise averages out).
    key = df["origin"].to_numpy() * 10_000
    levels = {"produit": key + df["p"].to_numpy(), "categorie": key + data.cat_of_p[df["p"].to_numpy()], "magasin": key}
    out["total_by_level"] = {}
    for name, k in levels.items():
        agg = df.assign(k=k).groupby("k")[["y", *methods]].sum()
        out["total_by_level"][name] = {m: scores(agg["y"].to_numpy(), agg[m].to_numpy()) for m in methods}
    # Per product and week (7 days after the origin, etc.): less noise than daily counts.
    wk = df.assign(w=(df["day"] - df["origin"]) // 7).groupby(["origin", "p", "w"])[["y", *methods]].sum()
    out["weekly_per_product"] = {m: scores(wk["y"].to_numpy(), wk[m].to_numpy()) for m in methods}
    # By horizon (first week vs last week).
    week = df["day"] - df["origin"]
    out["by_horizon"] = {
        f"jours {a + 1}-{a + 7}": {
            m: scores(y[(week >= a) & (week < a + 7)], df[m].to_numpy()[(week >= a) & (week < a + 7)])["wape"]
            for m in ("model", "same weekday, 4 weeks")
        }
        for a in range(0, data.horizon, 7)
    }
    cat = data.cat_of_p[df["p"].to_numpy()]
    out["by_category"] = {
        data.cat_names[cat_id]: {m: scores(y[cat == cat_id], df[m].to_numpy()[cat == cat_id]) for m in ("model", "same weekday, 4 weeks")}
        for cat_id in np.unique(cat)
    }
    period_labels = period_of(data, df["day"].to_numpy())
    out["by_period"] = {
        period: {
            "n_product_days": int((period_labels == period).sum()),
            **{m: scores(y[period_labels == period], df[m].to_numpy()[period_labels == period]) for m in ("model", "same weekday, 4 weeks")},
        }
        for period in np.unique(period_labels)
    }

    if stockouts is not None:
        # Stock-outs appear as days without sales: the forecast overestimates there. Measured, never corrected in training.
        inside = np.zeros(len(df), bool)
        for r in stockouts.itertuples():
            j = np.where(data.product_ids == r.product_id)[0]
            if len(j):
                d0, d1 = (r.start - data.start).days, (r.end - data.start).days
                inside |= (df["p"].to_numpy() == j[0]) & (df["day"].to_numpy() >= d0) & (df["day"].to_numpy() <= d1)
        out["stockout_days"] = {"share_of_product_days": float(inside.mean()),
                                "units_per_day_inside": {"actual": float(y[inside].mean()), "forecast": float(df["model"].to_numpy()[inside].mean())} if inside.any() else None,
                                "bias_outside": scores(y[~inside], df["model"].to_numpy()[~inside])["bias"]}
    out["_frame"] = df
    return out

def discount_test(data: F.DemandData, model, D: int, discount: float = 20.0) -> dict:
    """Forecast the same products with a 0% then 20% discount on all days: the ratio must be around 1.5 to 1.9."""
    base = F.build_rows(data, D, with_target=False, promo_override=0.0)
    promo = F.build_rows(data, D, with_target=False, promo_override=discount)
    a, b = predict(model, base), predict(model, promo)
    return {"discount_percent": discount, "ratio_total": float(b.sum() / a.sum()),
            "ratio_median_per_product": float(np.median(b.reshape(data.horizon, -1).sum(0) / np.maximum(a.reshape(data.horizon, -1).sum(0), 1e-9)))}

def forecast(data: F.DemandData, model, version: str) -> pd.DataFrame:
    """Final forecast from "now" (day n_days) over the horizon, for the table `demand_forecasts`."""
    rows = F.build_rows(data, data.n_days, with_target=False)
    return pd.DataFrame({"product_id": data.product_ids[rows["p"].to_numpy()], "target_date": data.start + pd.to_timedelta(rows["day"].to_numpy(), unit="D"),
                            "predicted_qty": predict(model, rows).astype(np.float32), "model_version": version})
