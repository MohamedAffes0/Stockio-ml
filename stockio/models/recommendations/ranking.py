"""Final suggestion list: score-based ranking with reserved discovery slots."""

import numpy as np
import pandas as pd

from stockio.features.recommendations import RecData, build_rows, candidate_pairs, cutoff_state
from stockio.models.recommendations.train import score

TOP_K = 20  # number of suggestions per customer
DISCOVERY_SLOTS = 6  # guaranteed slots for products the customer has never purchased (otherwise repurchases fill the list)

def top_list(rows: pd.DataFrame, k: int = TOP_K, n_new: int = DISCOVERY_SLOTS) -> pd.DataFrame:
    """Final list: at least n_new products never purchased by the customer, with the rest ordered by score.

    Tuned on validation: up to 6 reserved slots leave overall recall and NDCG unchanged
    while improving the discovery of new products; beyond that, overall recall decreases.
    """
    r = rows.sort_values(["c", "score"], ascending=[True, False], kind="stable")
    new = r[r["cp_cnt"] == 0].groupby("c", sort=False).head(n_new)
    rest = r.drop(new.index).groupby("c", sort=False).head(k - n_new)
    out = pd.concat([new, rest])[["c", "p", "score"]].sort_values(["c", "score"], ascending=[True, False], kind="stable")
    return out.reset_index(drop=True)

def recommend(data: RecData, model, D: int, k: int = TOP_K) -> pd.DataFrame:
    """Top-k products for each customer at date D. Excludes inactive or out-of-stock products."""
    st = cutoff_state(data, D)
    mask = data.active & (data.stock > 0)
    c, p = candidate_pairs(data, st, np.arange(data.n_clients), mask)
    rows = build_rows(data, st, c, p)
    rows["score"] = score(model, rows)
    top = top_list(rows, k)
    top["rank"] = top.groupby("c", sort=False).cumcount() + 1
    return top
