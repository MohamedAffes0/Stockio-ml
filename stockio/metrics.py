"""
Ranking metrics (product recommendations).

A recommendation is an ordered list of products for each customer. It is
compared with the products the customer actually purchased during the
following window. Only customers who purchased at least one product are
evaluated: without a purchase, there is nothing to retrieve.
"""

import numpy as np
import pandas as pd

def ranking_metrics(
    recs: pd.DataFrame,
    positives: pd.DataFrame,
    n_products: int,
    recall_ks: tuple[int, ...] = (10, 20),
    ndcg_k: int = 10,
    map_k: int = 12,
) -> dict:
    """recs: columns c, p, score. positives: columns c, p (actual purchases).

    - recall@k: proportion of purchased products appearing in the top k.
    - ndcg@k: like recall, but products ranked higher count more.
    - map@k: average precision, which also rewards ordering.
    - hit_rate@20: proportion of customers for whom at least one product is found.
    - coverage: proportion of the catalog appearing in the recommendations.
    """

    # Deduplicate purchases and count each customer's positive products.
    pos = positives[["c", "p"]].drop_duplicates()
    n_pos = pos.groupby("c").size()
    clients = n_pos.index

    # Sort recommendations, assign a rank per customer, and limit the analyzed depth.
    top = (
        recs[recs["c"].isin(clients)]
        .sort_values(["c", "score"], ascending=[True, False], kind="stable")
        .assign(rank=lambda d: d.groupby("c").cumcount() + 1)
    )
    top = top[top["rank"] <= max(recall_ks + (ndcg_k, map_k))]
    # Identify recommendations matching an actual purchase.
    top = top.merge(pos.assign(hit=1), on=["c", "p"], how="left")
    top["hit"] = top["hit"].fillna(0).to_numpy()
    n = top["c"].map(n_pos).to_numpy()

    # Initialize results with the number of evaluated customers.
    out = {"n_clients": int(len(clients))}
    # Calculate recall for each requested value of k.
    for k in recall_ks:
        h = top[top["rank"] <= k].groupby("c")["hit"].sum().reindex(clients, fill_value=0)
        out[f"recall@{k}"] = float((h / n_pos).mean())
    # Calculate the proportion of customers with at least one relevant recommendation.
    h20 = top[top["rank"] <= max(recall_ks)].groupby("c")["hit"].sum().reindex(clients, fill_value=0)
    out[f"hit_rate@{max(recall_ks)}"] = float((h20 > 0).mean())

    # Compare observed cumulative gain with the ideal gain to calculate NDCG.
    gain = (top["hit"] / np.log2(top["rank"] + 1)).where(top["rank"] <= ndcg_k, 0.0)
    dcg = gain.groupby(top["c"]).sum().reindex(clients, fill_value=0.0)
    ideal_discounts = 1 / np.log2(np.arange(2, ndcg_k + 2))
    idcg = n_pos.clip(upper=ndcg_k).map(lambda m: ideal_discounts[:m].sum())
    out[f"ndcg@{ndcg_k}"] = float((dcg / idcg).mean())

    # Calculate average precision while accounting for result ordering.
    in_map = top["rank"] <= map_k
    cum_hits = top["hit"].where(in_map, 0.0).groupby(top["c"]).cumsum()
    precision_at_hit = (cum_hits / top["rank"]).where(in_map & (top["hit"] > 0), 0.0)
    ap = precision_at_hit.groupby(top["c"]).sum().reindex(clients, fill_value=0.0) / n_pos.clip(upper=map_k)
    out[f"map@{map_k}"] = float(ap.mean())

    # Calculate the proportion of the catalog appearing in the recommendations.
    out["coverage"] = float(recs["p"].nunique() / n_products)
    return out
