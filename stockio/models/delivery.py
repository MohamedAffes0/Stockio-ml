"""
M4 delivery delay risk model: LightGBM binary classifier.
All variables must be known at dispatch time (shipped_at).
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, f1_score, precision_score

from stockio import config
from stockio.features.delivery import FEATURES

PARAMS = dict(
    objective="binary",
    n_estimators=2000,
    learning_rate=0.02,
    num_leaves=63,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=3.0,
    random_state=config.SEED,
    n_jobs=-1,
    verbose=-1,
)

def fit(X_train: pd.DataFrame, y_train: np.ndarray,
        X_val: pd.DataFrame, y_val: np.ndarray) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(**PARAMS)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return model

def best_threshold(model: lgb.LGBMClassifier, X_val: pd.DataFrame, y_val: np.ndarray) -> float:
    """Return the threshold that maximises F1 on the validation set."""
    proba = model.predict_proba(X_val)[:, 1]
    best_f1, best_t = 0.0, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        pred = (proba >= t).astype(int)
        f1 = f1_score(y_val, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t

def predict_proba(model: lgb.LGBMClassifier, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X[FEATURES])[:, 1]


def top_shap_factors(model: lgb.LGBMClassifier, X_row: pd.DataFrame,
                        feature_names: list[str], n: int = 3) -> list[str]:
    """
    Return the n feature names with the highest positive SHAP contribution.
    Uses LightGBM's built-in pred_contrib (no external shap library needed).
    contribs shape = (n_samples, n_features + 1); last column is bias.
    """
    contribs = model.booster_.predict(X_row[feature_names].values, pred_contrib=True)
    # contribs is (1, n_features+1) for a single row
    if contribs.ndim == 1:
        contribs = contribs.reshape(1, -1)
    shap_vals = contribs[0, :-1]  # drop bias
    # Sort by descending positive contribution
    ranked = sorted(
        ((feature_names[i], shap_vals[i]) for i in range(len(feature_names)) if shap_vals[i] > 0),
        key=lambda x: x[1],
        reverse=True,
    )
    return [name for name, _ in ranked[:n]]

# Human-readable labels for the alert message
_FACTOR_LABELS: dict[str, str] = {
    "distance_km": "distance élevée",
    "promised_days": "délai promis court",
    "shipped_dow": "jour d'expédition défavorable",
    "is_weekend": "expédition le week-end",
    "is_ramadan": "période de Ramadan",
    "is_before_eid": "veille de l'Aïd",
    "days_to_next_eid": "proche de l'Aïd",
    "is_holiday": "jour férié",
    "is_black_friday": "Black Friday",
    "governorate_region": "région éloignée",
    "vehicle_enc": "type de véhicule",
    "carrier_delay_rate": "historique du transporteur",
    "n_items": "grand nombre d'articles",
    "total": "montant élevé",
}

def factor_labels(factor_names: list[str]) -> list[str]:
    return [_FACTOR_LABELS.get(f, f) for f in factor_names]

def evaluate(model: lgb.LGBMClassifier, X_test: pd.DataFrame,
                y_test: np.ndarray, threshold: float) -> dict:
    """AUC ROC, AUC PR, Brier score, F1, recall at precision >= 50%."""
    proba = predict_proba(model, X_test)
    pred = (proba >= threshold).astype(int)

    auc_roc  = float(roc_auc_score(y_test, proba))
    auc_pr = float(average_precision_score(y_test, proba))
    brier = float(brier_score_loss(y_test, proba))
    f1 = float(f1_score(y_test, pred, zero_division=0))
    precision = float(precision_score(y_test, pred, zero_division=0))

    # Recall at precision >= 50 %: scan thresholds descending
    recall_at_p50 = 0.0
    for t in np.arange(0.95, 0.0, -0.01):
        p = (proba >= t).astype(int)
        prec = precision_score(y_test, p, zero_division=0)
        if prec >= 0.50:
            from sklearn.metrics import recall_score
            recall_at_p50 = float(recall_score(y_test, p, zero_division=0))
            break

    base_rate = float(y_test.mean())
    return {
        "auc_roc": round(auc_roc, 4),
        "auc_pr": round(auc_pr, 4),
        "brier_score": round(brier, 4),
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall_at_p50": round(recall_at_p50, 4),
        "threshold": round(threshold, 4),
        "base_rate": round(base_rate, 4),
        "n_test": len(y_test),
        "n_delayed": int(y_test.sum()),
    }

def evaluate_baselines(X_test: pd.DataFrame, y_test: np.ndarray) -> dict:
    """Two baselines: mean rate and logistic regression on distance alone."""
    from sklearn.linear_model import LogisticRegression

    base_rate = float(y_test.mean())
    proba_mean = np.full(len(y_test), base_rate)

    lr = LogisticRegression(max_iter=200)
    lr.fit(X_test[["distance_km"]], y_test)
    proba_lr = lr.predict_proba(X_test[["distance_km"]])[:, 1]

    def _metrics(proba):
        return {
            "auc_roc": round(float(roc_auc_score(y_test, proba)), 4),
            "auc_pr": round(float(average_precision_score(y_test, proba)), 4),
            "brier_score": round(float(brier_score_loss(y_test, proba)), 4),
        }

    return {
        "mean_rate": _metrics(proba_mean),
        "logistic_distance": _metrics(proba_lr),
    }
