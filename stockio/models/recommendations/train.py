"""LightGBM training: classifier (purchase probability) or lambdarank (product ranking)."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker, early_stopping

from stockio import config
from stockio.models.recommendations.dataset import prepare

PARAMS = {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 100,
            "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 5.0}

def fit(train: pd.DataFrame, valid: pd.DataFrame | None, objective: str, n_estimators: int | None = None):
    """Train a classifier (purchase probability) or a lambdarank model (product ranking)."""
    params = {**PARAMS, "random_state": config.SEED, "verbose": -1}
    if n_estimators:
        params["n_estimators"] = n_estimators
    if objective == "binary":
        # Average precision rather than log loss: training negatives are sampled,
        # unlike validation negatives, which would distort the loss.
        model = LGBMClassifier(**params)
        kwargs = {}
        if valid is not None:
            kwargs = {"eval_set": [(prepare(valid), valid["y"])], "eval_metric": "average_precision",
                        "callbacks": [early_stopping(40, first_metric_only=True, verbose=False)]}
        return model.fit(prepare(train), train["y"], **kwargs)

    # Lambdarank: examples from the same (date, client) pair must be contiguous.
    train = train.sort_values(["cutoff", "c"], kind="stable")
    model = LGBMRanker(objective="lambdarank", eval_at=[10], **params)
    kwargs = {"group": train.groupby(["cutoff", "c"], sort=False).size().to_numpy()}
    if valid is not None:
        valid = valid.sort_values(["cutoff", "c"], kind="stable")
        kwargs |= {"eval_set": [(prepare(valid), valid["y"])], "eval_group": [valid.groupby(["cutoff", "c"], sort=False).size().to_numpy()],
                    "callbacks": [early_stopping(40, verbose=False)]}
    return model.fit(prepare(train), train["y"], **kwargs)

def score(model, df: pd.DataFrame) -> np.ndarray:
    X = prepare(df)
    return model.predict_proba(X)[:, 1] if isinstance(model, LGBMClassifier) else model.predict(X)

def best_iteration(model) -> int:
    return int(model.best_iteration_ or model.n_estimators)
