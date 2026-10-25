"""Example dataset: one example = one customer x one candidate at a cutoff date."""

import numpy as np
import pandas as pd

from stockio import config
from stockio.features.recommendations import (
    CATEGORICAL, FEATURES, RecData, build_rows, candidate_pairs, cutoff_state, mask_profile, positives,
)

PROFILE_DROPOUT = (0.5, 0.5)  # during training: half of the customers lose, on average, half of their profile
NEG_FRACTION = 0.15  # proportion of negative examples kept during training (all positives are kept)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare input columns for LightGBM: categorical, numeric, without NaN values."""
    X = df[FEATURES].copy()
    for col, levels in CATEGORICAL.items():
        X[col] = pd.Categorical(X[col], categories=levels)
    return X

def build_dataset(data: RecData, cutoffs: list[int], neg_fraction: float = 1.0, seed: int = config.SEED,
                profile_dropout: tuple[float, float] | None = None) -> pd.DataFrame:
    """One example = one purchasing customer x one candidate at a cutoff date. y = did they purchase it?

    Only customers who purchase within the window are kept: ranking is meaningful
    only for them (a customer who buys nothing has no product to retrieve).
    profile_dropout = (p_client, p_field): erases part of the profile (see mask_profile) so that
    the model remains accurate when the API receives a partial profile.
    """
    rng = np.random.default_rng(seed)
    parts = []
    for D in cutoffs:
        st = cutoff_state(data, D)
        pos = positives(data, D)
        buyers = np.unique(pos["c"])
        c, p = candidate_pairs(data, st, buyers)
        seen = mask_profile(data, *profile_dropout, seed=seed + D) if profile_dropout else data
        rows = build_rows(seen, st, c, p)
        rows["y"] = np.isin(c.astype(np.int64) * data.n_products + p, pos["c"].to_numpy(np.int64) * data.n_products + pos["p"].to_numpy())
        rows["cutoff"] = D
        if neg_fraction < 1.0:
            rows = rows[rows["y"] | (rng.random(len(rows)) < neg_fraction)]
        parts.append(rows)
    return pd.concat(parts, ignore_index=True)
