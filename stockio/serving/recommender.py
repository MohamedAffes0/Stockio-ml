"""
Real-time suggestions (M1): a known customer, a new customer, or an anonymous visitor.

At startup, the database is loaded, the state at the prediction date is computed (customer x product
matrices, SVD, co-purchases: a few seconds), and the model is loaded. Each request then takes only
a few milliseconds.
"""

import dataclasses
import glob
import os
import threading
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from stockio import config, db
from stockio.features import recommendations as F
from stockio.models import recommendations as R

# cutoff_state matrices and vectors with one row per customer.
CLIENT_STATE = ["cnt", "svd", "cat_rec", "cat_cnt90", "rec", "gap", "due", "rep_score", "coscore", "n_orders", "c_rec",
                "basket", "client_logp", "cat_cnt", "cat_share", "aff"]
# Customer profile in RecData (one value per customer).
CLIENT_DATA = F.PROFILE_FIELDS + ["interest", "interest_known", "consent", "created_day"]

def image_list(value) -> list[str]:
    """`products.images` is read as a PostgreSQL array literal ("{a,b}"); the CSV dataset has no such column."""
    if not isinstance(value, str):
        return []
    return [url for url in value.strip("{}").split(",") if url]


@dataclass
class Profile:
    """What the caller knows about the customer. Everything is optional; profiling consent is required."""

    sex: str | None = None  # "F" or "M"
    age: float | None = None  # years
    occupation: str | None = None
    education: str | None = None
    income: str | None = None  # "faible", "moyen", "eleve"
    household_size: int | None = None
    governorate: str | None = None
    interests: list[int] | None = None  # category identifiers

    def is_empty(self) -> bool:
        return all(v is None for v in dataclasses.asdict(self).values())

@dataclass
class Context:
    """Everything depending on the data date; replaced atomically on reload."""

    data: F.RecData
    state: object
    scratch: int  # virtual customer row index
    client_index: dict  # user_id -> index
    allowed: np.ndarray  # active and in-stock products
    cat_index: dict  # category identifier -> index
    product_index: dict  # product identifier -> index
    blank: dict = field(default_factory=dict)  # empty customer's working row (initial values)
    products: pd.DataFrame = None

def _with_scratch_client(data: F.RecData) -> F.RecData:
    """Append an empty customer: with no purchases or profile, created today."""
    def add(arr: np.ndarray, value) -> np.ndarray:
        row = np.full((1,) + arr.shape[1:], value, dtype=arr.dtype)
        return np.concatenate([arr, row])

    new = {f: add(getattr(data, f), np.nan) for f in F.PROFILE_FIELDS}
    return dataclasses.replace(
        data, **new, client_ids=add(data.client_ids, -1), consent=add(data.consent, False), interest=add(data.interest, 0.0),
        interest_known=add(data.interest_known, False), created_day=add(data.created_day, data.now_day),
    )

def build_context() -> Context:
    data = _with_scratch_client(F.load_data())
    scratch = data.n_clients - 1
    state = F.cutoff_state(data, data.now_day)
    for name in CLIENT_STATE:
        if getattr(state, name).shape[0] != data.n_clients:
            raise RuntimeError(f"cutoff_state.{name} n'a pas une ligne par client")

    products = db.load_table("products").sort_values("id").reset_index(drop=True)
    cats = db.load_table("categories").sort_values("id").reset_index(drop=True)
    ctx = Context(
        data=data, state=state, scratch=scratch, client_index={int(i): k for k, i in enumerate(data.client_ids[:-1])},
        allowed=data.active & (data.stock > 0), products=products,
        cat_index={int(i): k for k, i in enumerate(cats["id"])}, product_index={int(i): k for k, i in enumerate(products["id"])},
    )
    ctx.blank = _snapshot(ctx, scratch)
    return ctx

def _snapshot(ctx: Context, i: int) -> dict:
    return {"state": {n: getattr(ctx.state, n)[i].copy() for n in CLIENT_STATE},
            "data": {n: getattr(ctx.data, n)[i].copy() for n in CLIENT_DATA}}

def latest_model_path() -> str:
    path = os.environ.get("STOCKIO_MODEL")
    if path:
        return path
    found = sorted(glob.glob(str(config.MODELS_DIR / "recommendations-*.joblib")))
    if not found:
        raise FileNotFoundError("Aucun modèle dans models/. Lancer `uv run python -m stockio.jobs.recommendations`.")
    return found[-1]

class Recommender:
    def __init__(self, model_path: str | None = None):
        artifact = joblib.load(model_path or latest_model_path())
        if artifact["features"] != F.FEATURES:
            raise RuntimeError("Le modèle a été entraîné avec d'autres variables : le réentraîner.")
        self.model, self.version, self.trained_until = artifact["model"], artifact["version"], artifact["trained_until"]
        self.cart_weight = artifact.get("cart_weight", R.CART_WEIGHT)  # weight of the cart in the "complete your cart" score
        self.lock = threading.Lock()
        self.ctx = build_context()

    def reload(self) -> None:
        """Reload the database (new purchases, stock) without blocking requests during computation."""
        new = build_context()
        with self.lock:
            self.ctx = new

    # ------------------------------------------------------------------ request

    def _fill_scratch(self, ctx: Context, client_id: int | None, profile: Profile) -> str:
        """Fill the working row. Return the mode: history, profile, or anonymous."""
        s, d, st = ctx.scratch, ctx.data, ctx.state
        k = ctx.client_index.get(client_id) if client_id is not None else None
        src = ctx.blank if k is None else _snapshot(ctx, k)
        for n, v in src["state"].items():
            getattr(st, n)[s] = v
        for n, v in src["data"].items():
            getattr(d, n)[s] = v

        if profile.sex is not None:
            d.sex[s] = 1.0 if profile.sex == "F" else 0.0
        if profile.age is not None:
            d.birth_day[s] = ctx.data.now_day - profile.age * 365.25
        if profile.income is not None:
            d.income[s] = F.INCOME[profile.income]
        if profile.household_size is not None:
            d.hh[s] = profile.household_size
        if profile.occupation is not None:
            d.occ[s] = F.OCCUPATIONS.index(profile.occupation)
        if profile.education is not None:
            d.edu[s] = F.EDUCATION[profile.education]
        if profile.governorate is not None:
            d.region[s] = F.REGION[profile.governorate]
        if profile.interests is not None:
            d.interest[s] = 0.0
            d.interest[s, [ctx.cat_index[c] for c in profile.interests]] = 1.0
            d.interest_known[s] = True
        # Category affinity: purchase habits + interests, as in cutoff_state.
        aff = st.cat_share[s] + 0.5 * d.interest[s]
        st.aff[s] = aff if aff.sum() > 0 else 1.0 / d.n_cats

        if k is not None and st.n_orders[s] > 0:
            return "history"
        known_profile = not profile.is_empty() or (k is not None and d.consent[s])
        return "profile" if known_profile else "anonymous"

    def recommend(self, client_id: int | None = None, profile: Profile | None = None, k: int = R.TOP_K,
                    exclude_product_ids: list[int] | None = None, cart_product_ids: list[int] | None = None) -> dict:
        profile = profile or Profile()
        # Products to never suggest: explicit exclusions, the cart sent by the caller and, for a known client,
        # the cart stored in the database (read live: the cart changes with every click).
        excluded = list(exclude_product_ids or []) + list(cart_product_ids or [])
        # Snapshot ctx before I/O so the membership check is consistent with what we pass to load_cart.
        ctx_snap = self.ctx
        if client_id is not None and client_id in ctx_snap.client_index:
            excluded += db.load_cart(client_id)
        with self.lock:
            ctx = self.ctx
            mode = self._fill_scratch(ctx, client_id, profile)
            allowed = ctx.allowed.copy()
            allowed[[ctx.product_index[i] for i in excluded if i in ctx.product_index]] = False
            scratch_clients = np.array([ctx.scratch])
            c, p = F.candidate_pairs(ctx.data, ctx.state, scratch_clients, allowed)
            rows = F.build_rows(ctx.data, ctx.state, c, p)
            day = ctx.data.date(ctx.data.now_day)
        # LightGBM inference and ranking on a local DataFrame — no shared state needed.
        rows["score"] = R.score(self.model, rows)
        top = R.top_list(rows, k, n_new=min(R.DISCOVERY_SLOTS, k))
        repeat = (rows.set_index("p")["cp_cnt"] > 0).reindex(top["p"]).to_numpy()

        items = self._items(ctx, top["p"].to_numpy(), top["score"].to_numpy(), repeat)
        return {"mode": mode, "client_id": client_id if client_id in ctx.client_index else None, "model_version": self.version,
                "predicted_for": str(day.date()), "items": items}

    @staticmethod
    def _items(ctx: Context, idx: np.ndarray, scores: np.ndarray, repeat: np.ndarray, related: np.ndarray | None = None) -> list[dict]:
        """Response lines for the products `idx` (indices), in order."""
        names = np.array(ctx.data.cat_names)
        items = []
        for i, (j, r, sc, rep) in enumerate(zip(idx, ctx.products.iloc[idx].itertuples(), scores, repeat)):
            item = {"rank": i + 1, "product_id": int(r.id), "name": r.name, "category": names[ctx.data.cat_of_p[j]],
                    "description": None if pd.isna(r.description) else r.description,
                    "images": image_list(getattr(r, "images", None)),
                    "unit_price": float(r.unit_price), "score": float(sc), "already_bought": bool(rep)}
            if related is not None:
                item["related_to_product_id"] = None if related[i] < 0 else int(ctx.data.product_ids[related[i]])
            items.append(item)
        return items

    def recommend_for_cart(self, client_id: int | None = None, profile: Profile | None = None, k: int = R.TOP_K,
                            exclude_product_ids: list[int] | None = None, cart_product_ids: list[int] | None = None) -> dict:
        """Products that complete the current cart: the request cart plus, for a known client, the cart stored in the database."""
        profile = profile or Profile()
        ctx_snap = self.ctx
        cart_ids = list(cart_product_ids or [])
        if client_id is not None and client_id in ctx_snap.client_index:
            cart_ids += db.load_cart(client_id)
        with self.lock:
            ctx = self.ctx
            day = ctx.data.date(ctx.data.now_day)
            cart = np.unique([ctx.product_index[i] for i in cart_ids if i in ctx.product_index]).astype(int)
            head = {"client_id": client_id if client_id in ctx.client_index else None, "model_version": self.version,
                    "predicted_for": str(day.date()), "cart_product_ids": [int(ctx.data.product_ids[j]) for j in cart]}
            if len(cart) == 0:
                return {"mode": "empty_cart", **head, "items": []}
            mode = self._fill_scratch(ctx, client_id, profile)
            allowed = ctx.allowed.copy()
            allowed[[ctx.product_index[i] for i in (exclude_product_ids or []) if i in ctx.product_index]] = False
            allowed[cart] = False
            personal = R.personal_scores(ctx.data, ctx.state, self.model, np.array([ctx.scratch]), allowed)[0]
            scores = np.where(allowed, R.cart_score(personal, ctx.data, ctx.state, cart, self.cart_weight), -np.inf)
            top = np.argsort(-scores, kind="stable")[:k]
            top = top[np.isfinite(scores[top])]
            related = R.related_to(ctx.state, cart, top)
            repeat = ctx.state.cnt[ctx.scratch, top] > 0
            items = self._items(ctx, top, scores[top], repeat, related)
        return {"mode": mode, **head, "items": items}
