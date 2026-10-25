"""Temporal evaluation: the model against baselines, by segment, with a partial profile or a new customer."""

import copy
import dataclasses

import numpy as np

from stockio import config
from stockio.features.recommendations import (
    RecData, build_rows, candidate_pairs, cutoff_state, mask_profile, positives,
)
from stockio.metrics import ranking_metrics
from stockio.models.recommendations.baselines import BASELINES, baseline_recs
from stockio.models.recommendations.ranking import TOP_K, top_list
from stockio.models.recommendations.train import score


def evaluate_cutoff(data: RecData, D: int, model=None, k: int = TOP_K) -> dict:
    """Compare the model and baselines on the window following D. Also returns the segments."""
    st = cutoff_state(data, D)
    pos = positives(data, D)
    buyers = np.unique(pos["c"])
    P = data.n_products

    methods = {name: baseline_recs(data, st, buyers, name) for name in BASELINES}
    c, p = candidate_pairs(data, st, buyers)
    rows = build_rows(data, st, c, p)
    if model is not None:
        rows["score"] = score(model, rows)
        methods["model"] = top_list(rows)

    key = lambda d: d["c"].to_numpy(np.int64) * P + d["p"].to_numpy()
    in_candidates = np.isin(key(pos), c.astype(np.int64) * P + p)
    was_bought = st.cnt[pos["c"], pos["p"]] > 0
    n_prior = st.n_orders[pos["c"]]
    segments = {
        "tous": np.ones(len(pos), bool),
        "nouveaux clients (0 commande)": n_prior == 0,
        "1 à 2 commandes": (n_prior >= 1) & (n_prior <= 2),
        "3 commandes ou plus": n_prior >= 3,
        "produits déjà achetés": was_bought,
        "produits nouveaux pour le client": ~was_bought,
    }
    out = {"cutoff": str(data.date(D).date()), "candidates_recall": float(in_candidates.mean()), "methods": {}}
    for name, recs in methods.items():
        out["methods"][name] = {}
        for seg, mask in segments.items():
            pos_seg = pos[mask]
            if "produits" in seg:  # keep all customers; only the definition of a "good product" changes
                out["methods"][name][seg] = ranking_metrics(recs, pos_seg, P)
            else:
                clients_seg = set(np.unique(buyers[np.isin(buyers, pos_seg["c"])]))
                out["methods"][name][seg] = ranking_metrics(recs[recs["c"].isin(clients_seg)], pos_seg, P) if clients_seg else {}
    return out


def evaluate_partial_profile(data: RecData, D: int, model, p_client: float, p_field: float, cold_start: bool = False) -> dict:
    """Model quality when part of the profile is missing (including candidates), on the window following D.

    cold_start=True: evaluate consenting buyers **as if they were new customers** (their history
    before D is erased) and add the "popularity" baseline for the same customers.
    """
    pos = positives(data, D)
    buyers = np.unique(pos["c"])
    if cold_start:
        buyers = buyers[data.consent[buyers]]
        pos = pos[pos["c"].isin(buyers)]
        ev = data.events
        data = dataclasses.replace(data, events=ev[~(ev["c"].isin(buyers) & (ev["day"] < D))].reset_index(drop=True))
    st = cutoff_state(data, D)
    seen = mask_profile(data, p_client, p_field, seed=config.SEED)
    # Declared interests are also used to select candidates: remove them from affinity if erased.
    aff = st.cat_share + 0.5 * seen.interest
    aff[aff.sum(1) == 0] = 1.0 / data.n_cats
    st_seen = copy.copy(st)
    st_seen.aff = aff
    c, p = candidate_pairs(seen, st_seen, buyers)
    rows = build_rows(seen, st_seen, c, p)
    rows["score"] = score(model, rows)
    out = ranking_metrics(top_list(rows), pos, data.n_products)
    if cold_start:
        out["popularity"] = ranking_metrics(baseline_recs(data, st, buyers, "popularity"), pos, data.n_products)
    return out
