"""
M5 — Uplift model for coupon targeting.

X-learner (Künzel et al., 2019): imputes individual treatment effects, more robust
than the T-learner when the treated group is small (n≈140 per batch, 1:5 ratio).

Steps:
    1. Train model_T / model_C (classifiers, same logic as the T-learner).
    2. Impute individual effects: τ_T = Y_T − P_C(X_T),  τ_C = P_T(X_C) − Y_C.
    3. Fit regression meta-models on the imputed effects.
    4. Uplift = g × meta_T(X) + (1 − g) × meta_C(X),  g = propensity (n_treated/n_total).
"""

import numpy as np
import pandas as pd
import lightgbm as lgb

from stockio import config
from stockio.features.coupon import FEATURES

# A higher discount cannot lower the response and a higher minimum cannot raise it:
# without this, noise sometimes reverses the sense of an effect.
_SENSE = {"discount_percent": 1, "min_order_amount": -1}

# Base classifiers — more regularised than the original T-learner to limit overfitting
PARAMS = dict(
    objective="binary",
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=150,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=5.0,
    monotone_constraints=[_SENSE.get(f, 0) for f in FEATURES],
    random_state=config.SEED,
    n_jobs=-1,
    verbose=-1,
)

# Regression meta-models on imputed effects τ ∈ [−1, 1]
PARAMS_META = dict(
    objective="regression",
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=8,
    min_child_samples=50,
    reg_lambda=5.0,
    random_state=config.SEED,
    n_jobs=-1,
    verbose=-1,
)


def fit_tlearner(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
) -> tuple[lgb.LGBMClassifier, lgb.LGBMClassifier]:
    """
    Train two LightGBM classifiers: model_T on treated, model_C on controls.
    Early stopping on the corresponding validation split.
    """
    X_tt = df_train.loc[df_train["treatment"] == 1, FEATURES]
    y_tt = df_train.loc[df_train["treatment"] == 1, "outcome"]
    X_vt = df_val.loc[df_val["treatment"] == 1, FEATURES]
    y_vt = df_val.loc[df_val["treatment"] == 1, "outcome"]

    X_tc = df_train.loc[df_train["treatment"] == 0, FEATURES]
    y_tc = df_train.loc[df_train["treatment"] == 0, "outcome"]
    X_vc = df_val.loc[df_val["treatment"] == 0, FEATURES]
    y_vc = df_val.loc[df_val["treatment"] == 0, "outcome"]

    callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]

    model_t = lgb.LGBMClassifier(**PARAMS)
    model_t.fit(X_tt, y_tt, eval_X=X_vt, eval_y=y_vt, callbacks=callbacks)

    model_c = lgb.LGBMClassifier(**PARAMS)
    model_c.fit(X_tc, y_tc, eval_X=X_vc, eval_y=y_vc, callbacks=callbacks)

    return model_t, model_c


def predict_uplift(
    model_t: lgb.LGBMClassifier,
    model_c: lgb.LGBMClassifier,
    X: pd.DataFrame,
) -> np.ndarray:
    """T-learner uplift = P(Y|T=1,X) − P(Y|T=0,X), in [−1, 1]."""
    p_t = model_t.predict_proba(X[FEATURES])[:, 1]
    p_c = model_c.predict_proba(X[FEATURES])[:, 1]
    return p_t - p_c


def fit_xlearner(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
) -> tuple[lgb.LGBMClassifier, lgb.LGBMClassifier, lgb.LGBMRegressor, lgb.LGBMRegressor]:
    """
    Train an X-learner in four steps.

    Returns (model_t, model_c, model_tau_t, model_tau_c).
    """
    X_tt = df_train.loc[df_train["treatment"] == 1, FEATURES]
    y_tt = df_train.loc[df_train["treatment"] == 1, "outcome"]
    X_vt = df_val.loc[df_val["treatment"] == 1, FEATURES]
    y_vt = df_val.loc[df_val["treatment"] == 1, "outcome"]

    X_tc = df_train.loc[df_train["treatment"] == 0, FEATURES]
    y_tc = df_train.loc[df_train["treatment"] == 0, "outcome"]
    X_vc = df_val.loc[df_val["treatment"] == 0, FEATURES]
    y_vc = df_val.loc[df_val["treatment"] == 0, "outcome"]

    callbacks = [lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)]

    # Step 1: base classifiers
    model_t = lgb.LGBMClassifier(**PARAMS)
    model_t.fit(X_tt, y_tt, eval_X=X_vt, eval_y=y_vt, callbacks=callbacks)

    model_c = lgb.LGBMClassifier(**PARAMS)
    model_c.fit(X_tc, y_tc, eval_X=X_vc, eval_y=y_vc, callbacks=callbacks)

    # Step 2: impute individual treatment effects on train and validation
    tau_train_t = y_tt.to_numpy() - model_c.predict_proba(X_tt)[:, 1]
    tau_train_c = model_t.predict_proba(X_tc)[:, 1] - y_tc.to_numpy()
    tau_val_t   = y_vt.to_numpy() - model_c.predict_proba(X_vt)[:, 1]
    tau_val_c   = model_t.predict_proba(X_vc)[:, 1] - y_vc.to_numpy()

    # Step 3: regression meta-models
    callbacks_meta = [lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)]

    model_tau_t = lgb.LGBMRegressor(**PARAMS_META)
    model_tau_t.fit(X_tt, tau_train_t, eval_X=X_vt, eval_y=tau_val_t, callbacks=callbacks_meta)

    model_tau_c = lgb.LGBMRegressor(**PARAMS_META)
    model_tau_c.fit(X_tc, tau_train_c, eval_X=X_vc, eval_y=tau_val_c, callbacks=callbacks_meta)

    return model_t, model_c, model_tau_t, model_tau_c


def predict_uplift_xlearner(
    model_t: lgb.LGBMClassifier,
    model_c: lgb.LGBMClassifier,
    model_tau_t: lgb.LGBMRegressor,
    model_tau_c: lgb.LGBMRegressor,
    X: pd.DataFrame,
    propensity: float = 0.15,
) -> np.ndarray:
    """
    X-learner uplift = g × meta_T(X) + (1 − g) × meta_C(X).

    propensity: P(T=1) estimated from the data (n_treated / n_eligible ≈ 0.03).
    Closer to 0 → meta_C dominates (expected: n_control >> n_treated).
    """
    tau_t = model_tau_t.predict(X[FEATURES])
    tau_c = model_tau_c.predict(X[FEATURES])
    return propensity * tau_t + (1.0 - propensity) * tau_c


def qini_curve(
    uplift: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Qini curve following Radcliffe (2007).

    Sorts by descending predicted uplift and cumulates incremental conversions vs random targeting.

    Returns (fractions, qini_values, auuc).
        fractions[0] = 0, fractions[-1] = 1.
        auuc > 0: model beats random targeting.
    """
    order = np.argsort(-uplift)
    t = treatment[order].astype(float)
    y = outcome[order].astype(float)
    n = len(t)

    cum_ty = np.cumsum(t * y)
    cum_t  = np.cumsum(t)
    cum_cy = np.cumsum((1 - t) * y)
    cum_c  = np.cumsum(1 - t)

    # Net gain vs random (safe_c avoids division by zero)
    safe_c = np.where(cum_c > 0, cum_c, 1.0)
    qini = cum_ty - cum_cy * np.where(cum_c > 0, cum_t / safe_c, 0.0)

    fracs = np.arange(1, n + 1) / n
    total_q = float(qini[-1])
    random_q = fracs * total_q

    auuc = float(np.trapezoid(qini - random_q, fracs))

    return np.r_[0.0, fracs], np.r_[0.0, qini], auuc


def evaluate(
    model_t: lgb.LGBMClassifier,
    model_c: lgb.LGBMClassifier,
    df_test: pd.DataFrame,
    model_tau_t: lgb.LGBMRegressor | None = None,
    model_tau_c: lgb.LGBMRegressor | None = None,
    propensity: float = 0.15,
) -> dict:
    """
    Metrics on the test set.
    Uses the X-learner if model_tau_t/model_tau_c are provided, otherwise the T-learner.
    """
    X_test = df_test[FEATURES]
    if model_tau_t is not None and model_tau_c is not None:
        uplift = predict_uplift_xlearner(model_t, model_c, model_tau_t, model_tau_c, X_test, propensity)
    else:
        uplift = predict_uplift(model_t, model_c, X_test)
    t = df_test["treatment"].to_numpy()
    y = df_test["outcome"].to_numpy()

    fracs, qini, auuc = qini_curve(uplift, t, y)

    n_t = int((t == 1).sum())
    n_c = int((t == 0).sum())
    base_t = float(y[t == 1].mean()) if n_t > 0 else 0.0
    base_c = float(y[t == 0].mean()) if n_c > 0 else 0.0

    # Lift in the top 10 % by predicted uplift
    top10 = max(1, len(uplift) // 10)
    top10_idx = np.argsort(-uplift)[:top10]
    top10_t = t[top10_idx]
    top10_y = y[top10_idx]
    top10_rate_t = float(top10_y[top10_t == 1].mean()) if (top10_t == 1).sum() > 0 else 0.0

    return {
        "auuc": round(auuc, 4),
        "n_test": len(df_test),
        "n_treated": n_t,
        "n_control": n_c,
        "base_rate_treated": round(base_t, 4),
        "base_rate_control": round(base_c, 4),
        "ate_raw": round(base_t - base_c, 4),
        "uplift_mean": round(float(uplift.mean()), 4),
        "uplift_p75": round(float(np.percentile(uplift, 75)), 4),
        "top10_conversion_treated": round(top10_rate_t, 4),
    }


def evaluate_baselines(df_test: pd.DataFrame) -> dict:
    """
    Baseline: random targeting.
    Random noise with a fixed seed avoids bias from row ordering.
    """
    t = df_test["treatment"].to_numpy()
    y = df_test["outcome"].to_numpy()
    n = len(t)
    rng = np.random.default_rng(config.SEED)
    random_uplift = rng.standard_normal(n)
    fracs, qini_rand, auuc_rand = qini_curve(random_uplift, t, y)
    return {
        "random_auuc": round(auuc_rand, 4),
        "n_test": n,
    }
