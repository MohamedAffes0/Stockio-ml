"""Suggestions linked to the current cart: products that complete it.

Score of a product p for a cart = the customer's personal score (M1 model) + WEIGHT x co-purchase
similarity between p and the cart products. The personal score matters because the missing item of
a basket is often a product the customer buys regularly; the co-purchase part adds what goes with
the cart (couscous -> harissa). The weight is chosen on the validation month by the training job.
"""

import numpy as np

from stockio.features.recommendations import HORIZON, RecData, build_rows, candidate_pairs, cutoff_state
from stockio.models.recommendations.train import score

CART_WEIGHT = 8.0  # default weight of the cart against the personal score (the job stores the validated value)
WEIGHT_GRID = (2, 4, 8, 16, 32, 64, 128, 256)  # the right scale depends on the model type
RELATED_MIN_SIM = 0.015  # display only: below it, "bought with X" would be misleading (95th percentile of the non-zero similarities)
CATEGORY_BONUS = 0.002  # small advantage for products of the cart categories (also breaks ties)

def popularity(st) -> np.ndarray:
    pop = st.pop_long + st.pop30 / 1000
    return pop / (pop.max() + 1)

def personal_scores(data: RecData, st, model, clients: np.ndarray, allowed: np.ndarray | None = None) -> np.ndarray:
    """Model score of each product for each client (0 outside the client's candidates). Shape (clients, products).

    `clients` must be sorted and unique.
    """
    c, p = candidate_pairs(data, st, clients, allowed)
    rows = build_rows(data, st, c, p)
    out = np.zeros((len(clients), data.n_products), np.float32)
    out[np.searchsorted(clients, c), p] = score(model, rows)
    return out

def cart_score(personal: np.ndarray, data: RecData, st, cart: np.ndarray, weight: float) -> np.ndarray:
    """Score of every product to complete `cart` (array of product indices). Cart products are not excluded here."""
    pop = popularity(st)
    in_cart_categories = np.isin(data.cat_of_p, np.unique(data.cat_of_p[cart]))
    return personal + weight * st.sim[cart].sum(0) + CATEGORY_BONUS * np.where(in_cart_categories, pop, 0) + 1e-6 * pop

def related_to(st, cart: np.ndarray, products: np.ndarray) -> np.ndarray:
    """For each product, the cart product it is most often bought with (-1 if the link is weak: similarity < RELATED_MIN_SIM)."""
    sim = st.sim[np.ix_(cart, products)]
    return np.where(sim.max(0) >= RELATED_MIN_SIM, cart[sim.argmax(0)], -1)

# ---------------------------------------------------------------- evaluation

def cart_cases(data: RecData, D: int) -> list[tuple[np.ndarray, int, int]]:
    """Real orders of the window [D, D + HORIZON) with at least 2 products: hide each product in turn.

    A case is (cart = the other products of the order, hidden product, client).
    """
    ev = data.events
    w = ev[(ev["day"] >= D) & (ev["day"] < D + HORIZON)].drop_duplicates(["order", "p"])
    cases = []
    for _, g in w.groupby("order"):
        items = g["p"].to_numpy()
        if len(items) >= 2:
            for t in items:
                cases.append((items[items != t], int(t), int(g["c"].iat[0])))
    return cases


def _metrics(ranks: list[int]) -> dict:
    r = np.array(ranks)
    return {"hit@5": float((r <= 5).mean()), "hit@10": float((r <= 10).mean()), "mrr": float((1 / r).mean()),
            "ndcg@10": float(np.where(r <= 10, 1 / np.log2(r + 1), 0).mean())}


def evaluate_cart(data: RecData, D: int, model, weights: tuple = WEIGHT_GRID) -> dict:
    """Can we find the hidden product of an order from the rest of the order? Compares the methods.

    Methods: popularity, personal score alone (no cart), cart alone (no personal score) and the
    blend for each weight. Hidden-product ranks are computed among all products except the cart.
    """
    cases = cart_cases(data, D)
    st = cutoff_state(data, D)
    clients = np.unique([c for *_, c in cases])
    personal = personal_scores(data, st, model, clients)
    row = {int(c): i for i, c in enumerate(clients)}
    pop = popularity(st)
    zero = np.zeros(data.n_products, np.float32)

    def run(fn) -> dict:
        ranks = []
        for cart, target, client in cases:
            s = fn(cart, personal[row[client]]).copy()
            s[cart] = -np.inf
            ranks.append(1 + int((s > s[target]).sum()))
        return _metrics(ranks)

    methods = {
        "popularity": run(lambda cart, own: pop),
        "personal score alone": run(lambda cart, own: own + 1e-6 * pop),
        "cart alone": run(lambda cart, own: cart_score(zero, data, st, cart, 1.0)),
    }
    for w in weights:
        methods[f"blend (weight {w:g})"] = run(lambda cart, own, w=w: cart_score(own, data, st, cart, w))
    return {"cutoff": str(data.date(D).date()), "n_cases": len(cases), "methods": methods}


def best_weight(valid_result: dict) -> float:
    blends = {k: v["ndcg@10"] for k, v in valid_result["methods"].items() if k.startswith("blend")}
    return float(max(blends, key=blends.get).split("weight ")[1].rstrip(")"))
