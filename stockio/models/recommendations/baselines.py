"""Non-learning baselines for measuring the model's contribution."""

import numpy as np
import pandas as pd

from stockio.features.recommendations import RecData
from stockio.models.recommendations.ranking import TOP_K


def _top_k(scores: np.ndarray, clients: np.ndarray, k: int = TOP_K) -> pd.DataFrame:
    idx = np.argpartition(-scores, k, axis=1)[:, :k]
    s = np.take_along_axis(scores, idx, 1)
    return pd.DataFrame({"c": np.repeat(clients, k), "p": idx.ravel(), "score": s.ravel()})

def baseline_recs(data: RecData, st, clients: np.ndarray, kind: str) -> pd.DataFrame:
    """Suggestions simples, sans apprentissage, pour mesurer ce que le modèle apporte."""
    n = len(clients)
    pop = st.pop_long[None, :] + st.pop30[None, :] / 1000  # six-month popularity
    tiny = pop / (pop.max() + 1)  # fills the list when the main signal is insufficient
    if kind == "popularity":
        scores = np.repeat(pop, n, axis=0)
    elif kind == "repurchase":  # products the client has already purchased, then popular products
        scores = np.where(st.cnt[clients] > 0, 1 + np.nan_to_num(st.rep_score[clients], neginf=0), 0) + tiny
    elif kind == "copurchase":  # products often purchased with the client's products
        scores = st.coscore[clients] + tiny * 1e-3
    elif kind == "svd":  # latent preferences (history factorization)
        scores = st.svd[clients] + tiny * 1e-3
    elif kind == "category":  # popular products in the client's preferred categories
        scores = st.aff[clients][:, data.cat_of_p] * st.pop_long[None, :] + tiny * 1e-3
    else:
        raise ValueError(kind)
    return _top_k(scores.astype(np.float32), clients)

BASELINES = {
    "popularity": "Popularité (6 mois)", "repurchase": "Rachat de l'historique",
    "copurchase": "Co-achats", "svd": "Factorisation matricielle", "category": "Catégories préférées",
}
