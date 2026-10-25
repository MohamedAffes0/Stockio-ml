"""
Recommendation model features (M1).

Steps:
1. cutoff_state   : client x product matrices at date D (historical data only).
2. candidate_pairs: a short list of plausible products for each client.
3. build_rows     : features for each (client, product) pair.
"""

import dataclasses
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from stockio import config, db
from stockio.features.calendar import day_index, load_calendar, promo_matrix, window_features
from stockio.features.profile import EDUCATION, INCOME, OCCUPATIONS, REGION

HORIZON = 30  # days: prediction window length

# Number of candidates taken from each source, per client.
# Purchases are highly dispersed across the catalog: 80 candidates recover only 40%,
# while ~180 recover about 63%.
K_SOURCES = {"repurchase": 40, "copurchase": 70, "category": 90, "trending": 40, "seasonal": 40, "promo": 20, "svd": 60}
SVD_COMPONENTS = 24

# Features provided to the model, by group.
PAIR_FEATURES = [
    "cp_cnt", "cp_rec", "cp_gap", "cp_due", "cp_co", "cp_svd", "cp_cat_cnt", "cp_cat90", "cp_cat_rec", "cp_cat_share", "cp_interest",
    "cp_catpop", "cp_price_gap", "cp_sex_match", "cp_age_gap", "cp_inc_gap", "cp_hh_gap",
]
PRODUCT_FEATURES = [
    "p_cat", "p_logprice", "p_price_rel", "p_perish", "p_pop7", "p_pop30", "p_pop90", "p_pop180", "p_pop_all", "p_trend",
    "p_ly_cnt", "p_ly_lift", "p_promo_now", "p_promo_plan", "p_promo_days",
    "p_female", "p_age", "p_inc", "p_hh", "p_nbuyers",
]
CLIENT_FEATURES = [
    "c_sex", "c_age", "c_inc", "c_hh", "c_occ", "c_edu", "c_region",
    "c_norders", "c_rec", "c_basket", "c_tenure", "c_logp",
]
CALENDAR_FEATURES = ["k_month", "k_ram", "k_eid_days", "k_eid", "k_school", "k_summer", "k_sales", "k_bf"]
FEATURES = PAIR_FEATURES + PRODUCT_FEATURES + CLIENT_FEATURES + CALENDAR_FEATURES
# Categorical features and their values (fixed so encoding is identical everywhere).
CATEGORICAL = {"p_cat": list(range(12)), "c_occ": list(range(len(OCCUPATIONS))), "c_region": [0, 1, 2]}


@dataclass
class RecData:
    """Everything read from the database, represented as NumPy arrays."""

    start: pd.Timestamp
    client_ids: np.ndarray
    product_ids: np.ndarray
    cat_names: list[str]
    cat_of_p: np.ndarray
    log_price: np.ndarray
    cat_median_logp: np.ndarray
    perishable: np.ndarray
    active: np.ndarray
    stock: np.ndarray
    events: pd.DataFrame  # c, p, day, order: one purchase = one product in a non-cancelled order
    consent: np.ndarray
    sex: np.ndarray  # NaN without consent (same for the profile features below)
    birth_day: np.ndarray
    income: np.ndarray
    hh: np.ndarray
    occ: np.ndarray
    edu: np.ndarray
    region: np.ndarray
    interest: np.ndarray  # (clients, categories), 0 without consent
    interest_known: np.ndarray  # interests are known (consent or provided to the API); otherwise cp_interest is NaN
    created_day: np.ndarray
    promo: np.ndarray  # (days, products): maximum discount in % on that day
    cal: SimpleNamespace
    now_day: int  # first day without data: production prediction date

    @property
    def n_clients(self) -> int:
        return len(self.client_ids)

    @property
    def n_products(self) -> int:
        return len(self.product_ids)

    @property
    def n_cats(self) -> int:
        return len(self.cat_names)

    def date(self, day: int) -> pd.Timestamp:
        return self.start + pd.Timedelta(days=int(day))


def load_data(max_clients: int | None = None) -> RecData:
    t = db.load_tables("orders", "order_items", "products", "clients", "client_interests", "categories",
        "promotions", "calendar_days", "users")
    start = pd.Timestamp(config.DATA_START)

    clients = t["clients"].sort_values("user_id").reset_index(drop=True)
    if max_clients:
        clients = clients.iloc[:max_clients]
    cmap = pd.Series(np.arange(len(clients)), index=clients["user_id"])
    products = t["products"].sort_values("id").reset_index(drop=True)
    pmap = pd.Series(np.arange(len(products)), index=products["id"])
    cats = t["categories"].sort_values("id").reset_index(drop=True)
    cat_idx = pd.Series(np.arange(len(cats)), index=cats["id"])

    orders = t["orders"]
    orders = orders[(orders["status"] != "cancelled") & orders["client_id"].isin(cmap.index)]
    ev = t["order_items"].merge(orders[["id", "client_id", "ordered_at"]], left_on="order_id", right_on="id")
    events = pd.DataFrame({
        "c": cmap[ev["client_id"]].to_numpy(), "p": pmap[ev["product_id"]].to_numpy(),
        "day": day_index(ev["ordered_at"], start), "order": ev["order_id"].to_numpy(),
    }).sort_values("day", kind="stable").reset_index(drop=True)

    cat_of_p = cat_idx[products["category_id"]].to_numpy()
    log_price = np.log(products["unit_price"].to_numpy()).astype(np.float32)
    cat_median = np.array([np.median(log_price[cat_of_p == k]) for k in range(len(cats))], np.float32)

    consent = clients["consent_profiling"].to_numpy(bool)

    def profile(values: pd.Series | np.ndarray) -> np.ndarray:
        """Profile feature, replaced with NaN for clients without consent."""
        return np.where(consent, np.asarray(values, float), np.nan)

    birth = day_index(clients["birth_date"], start)
    interest = np.zeros((len(clients), len(cats)), np.float32)
    ci = t["client_interests"]
    ci = ci[ci["client_id"].isin(cmap.index)]
    interest[cmap[ci["client_id"]].to_numpy(), cat_idx[ci["category_id"]].to_numpy()] = 1.0
    interest[~consent] = 0.0

    created = t["users"].set_index("id")["created_at"].reindex(clients["user_id"])
    created_day = day_index(created, start).astype(np.float32)

    cal = load_calendar(t["calendar_days"], start)
    promo = promo_matrix(t["promotions"], pmap, start, len(cal.month))

    return RecData(
        start=start, client_ids=clients["user_id"].to_numpy(), product_ids=products["id"].to_numpy(),
        cat_names=cats["name"].tolist(), cat_of_p=cat_of_p, log_price=log_price, cat_median_logp=cat_median,
        perishable=products["is_perishable"].to_numpy(bool), active=products["is_active"].to_numpy(bool),
        stock=products["stock_quantity"].to_numpy(), events=events, consent=consent,
        sex=profile((clients["sex"] == "F").to_numpy(float)), birth_day=profile(birth),
        income=profile(clients["income_bracket"].map(INCOME)), hh=profile(clients["household_size"]),
        occ=profile(clients["occupation"].map({o: i for i, o in enumerate(OCCUPATIONS)})),
        edu=profile(clients["education_level"].map(EDUCATION)), region=profile(clients["governorate"].map(REGION)),
        interest=interest, interest_known=consent.copy(), created_day=created_day, promo=promo, cal=cal,
        now_day=int(events["day"].max()) + 1,
    )

PROFILE_FIELDS = ["sex", "birth_day", "income", "hh", "occ", "edu", "region"]

def mask_profile(data: RecData, p_client: float, p_field: float, seed: int = config.SEED) -> RecData:
    """Copy of `data` with part of the profile erased (NaN), as when the API receives few parameters.
    """

    rng = np.random.default_rng(seed)
    hit = rng.random(data.n_clients) < p_client
    new = {f: np.where(hit & (rng.random(data.n_clients) < p_field), np.nan, getattr(data, f)) for f in PROFILE_FIELDS}
    drop = hit & (rng.random(data.n_clients) < p_field)
    return dataclasses.replace(
        data, **new, interest=np.where(drop[:, None], 0.0, data.interest).astype(np.float32), interest_known=data.interest_known & ~drop,
    )

def cutoff_state(data: RecData, D: int) -> SimpleNamespace:
    """Client x product matrices at date D, computed using historical data only (days < D)."""
    C, P, K = data.n_clients, data.n_products, data.n_cats
    ev = data.events.iloc[: np.searchsorted(data.events["day"].to_numpy(), D)]
    c, p, day = ev["c"].to_numpy(), ev["p"].to_numpy(), ev["day"].to_numpy()

    # History for each (client, product) pair.
    g = ev.groupby(["c", "p"])["day"].agg(["size", "min", "max"])
    gi, gp = g.index.get_level_values(0).to_numpy(), g.index.get_level_values(1).to_numpy()
    cnt = np.zeros((C, P), np.float32)
    cnt[gi, gp] = g["size"]
    first = np.full((C, P), np.nan, np.float32)
    first[gi, gp] = g["min"]
    last = np.full((C, P), np.nan, np.float32)
    last[gi, gp] = g["max"]
    rec = D - last
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.where(cnt >= 2, (last - first) / np.maximum(cnt - 1, 1), np.nan).astype(np.float32)
        due = (rec / gap).astype(np.float32)
    rec0 = np.where(cnt > 0, rec, 0)
    rep_score = np.where(cnt > 0, np.log1p(cnt) * np.exp(-rec0 / 90), -np.inf).astype(np.float32)

    # Recent popularity of each product, and the same period last year (seasonality).
    pop = {w: np.bincount(p[day >= D - w], minlength=P).astype(np.float32) for w in (7, 30, 90, 180)}
    pop_all = (np.bincount(p, minlength=P) * 30 / max(D, 1)).astype(np.float32)  # average monthly rate since the beginning
    pop_long = pop[180] / 6  # monthly rate over 6 months: more stable than the last 30 days
    trend = (pop[30] + 1) / (pop[90] / 3 + 1)
    ly0 = D - 365
    ly_cnt = np.full(P, np.nan, np.float32)
    ly_lift = np.full(P, np.nan, np.float32)
    if ly0 >= 0:
        ly_cnt = np.bincount(p[(day >= ly0) & (day < ly0 + HORIZON)], minlength=P).astype(np.float32)
        if ly0 - 180 >= 0:
            base = np.bincount(p[(day >= ly0 - 180) & (day < ly0)], minlength=P) / 6
            ly_lift = ((ly_cnt + 0.5) / (base + 0.5)).astype(np.float32)

    # Activity for each client.
    orders_by_client = ev.groupby("c")["order"].nunique().reindex(range(C), fill_value=0).to_numpy(np.float32)
    lines_by_client = np.bincount(c, minlength=C).astype(np.float32)
    last_order = ev.groupby("c")["day"].max().reindex(range(C)).to_numpy(np.float32)
    lp_sum = np.bincount(c, weights=data.log_price[p], minlength=C)
    with np.errstate(divide="ignore", invalid="ignore"):
        client_logp = np.where(lines_by_client > 0, lp_sum / lines_by_client, np.nan).astype(np.float32)
        basket = np.where(orders_by_client > 0, lines_by_client / orders_by_client, np.nan).astype(np.float32)
    cat_cnt = np.bincount(c * K + data.cat_of_p[p], minlength=C * K).reshape(C, K).astype(np.float32)
    cat_share = cat_cnt / np.maximum(cat_cnt.sum(1, keepdims=True), 1)

    # Purchase rate by category: last purchase in the category and purchases in the last 90 days.
    cat_of_event = data.cat_of_p[p]
    g_cat = ev.groupby(["c", cat_of_event])["day"].max()
    cat_rec = np.full((C, K), np.nan, np.float32)
    cat_rec[g_cat.index.get_level_values(0).to_numpy(), g_cat.index.get_level_values(1).to_numpy()] = D - g_cat.to_numpy()
    recent = day >= D - 90
    cat_cnt90 = np.bincount(c[recent] * K + cat_of_event[recent], minlength=C * K).reshape(C, K).astype(np.float32)

    # Category affinity: purchasing habits + declared interests (consenting clients).
    aff = cat_share + 0.5 * data.interest
    empty = aff.sum(1) == 0
    aff[empty] = 1.0 / K

    # Average profile of buyers of each product (consenting clients), smoothed toward the overall average.
    cons = data.consent[c]

    # Average weighted by the number of purchases, smoothed toward the global average.
    def buyer_mean(values_by_client: np.ndarray, prior: float, strength: float = 20.0) -> np.ndarray:
        v = np.nan_to_num(values_by_client[c]) * cons
        n = np.bincount(p, weights=cons, minlength=P)
        return ((np.bincount(p, weights=v, minlength=P) + prior * strength) / (n + strength)).astype(np.float32)

    # Global average for products without consenting buyers.
    def global_mean(values_by_client: np.ndarray, default: float) -> float:
        v = values_by_client[c][cons]
        return float(np.mean(v)) if len(v) else default

    age_at_D = (D - data.birth_day) / 365.25
    p_female = buyer_mean(data.sex, global_mean(data.sex, 0.5))
    p_age = buyer_mean(age_at_D, global_mean(age_at_D, 35.0))
    p_inc = buyer_mean(data.income, global_mean(data.income, 1.0))
    p_hh = buyer_mean(data.hh, global_mean(data.hh, 3.0))
    p_nbuyers = np.bincount(p, weights=cons, minlength=P).astype(np.float32)

    # Co-purchases: two products often in the same order are "neighbors".
    codes = pd.factorize(ev["order"])[0]
    B = sparse.csr_matrix((np.ones(len(ev), np.float32), (codes, p)), shape=(max(codes.max() + 1, 1) if len(ev) else 1, P))
    co = (B.T @ B).toarray()
    n_i = np.diag(co).copy()
    np.fill_diagonal(co, 0)
    S = co / np.sqrt(np.maximum(np.outer(n_i, n_i), 1))
    W = np.where(cnt > 0, np.log1p(cnt) * np.exp(-rec0 / 120), 0).astype(np.float32)
    coscore = (W @ S.astype(np.float32)).astype(np.float32)

    # Latent preferences: factorization of history (clients with similar purchases => similar products).
    X = sparse.csr_matrix(np.log1p(cnt))
    if X.nnz > 100:
        svd = TruncatedSVD(min(SVD_COMPONENTS, P - 1), random_state=config.SEED)
        svd_score = (svd.fit_transform(X) @ svd.components_).astype(np.float32)
    else:
        svd_score = np.zeros((C, P), np.float32)

    # Promotions and calendar for the window.
    win = slice(D, D + HORIZON)
    calendar = window_features(data.cal, D, HORIZON)
    return SimpleNamespace(
        D=D, cnt=cnt, svd=svd_score, cat_rec=cat_rec, cat_cnt90=cat_cnt90, rec=rec, gap=gap, due=due, rep_score=rep_score, coscore=coscore, sim=S.astype(np.float32), pop7=pop[7], pop30=pop[30],
        pop90=pop[90], pop180=pop[180], pop_all=pop_all, pop_long=pop_long, trend=trend, ly_cnt=ly_cnt, ly_lift=ly_lift, n_orders=orders_by_client,
        c_rec=(D - last_order).astype(np.float32), basket=basket, client_logp=client_logp, cat_cnt=cat_cnt,
        cat_share=cat_share, aff=aff, p_female=p_female, p_age=p_age, p_inc=p_inc, p_hh=p_hh, p_nbuyers=p_nbuyers,
        promo_now=data.promo[D], promo_plan=data.promo[win].max(0), promo_days=(data.promo[win] > 0).sum(0).astype(np.float32),
        calendar=calendar,
    )

def candidate_pairs(data: RecData, st: SimpleNamespace, c_idx: np.ndarray, mask: np.ndarray | None = None):
    """Plausible products for each client: union of several sources.

    Six sources: previously purchased products, co-purchases, preferred categories, trends, same period
    last year, and promotions. `mask` (allowed products) is used in production (stock, active product).
    """
    n, P = len(c_idx), data.n_products
    allowed = np.ones(P, bool) if mask is None else mask
    keys = []

    def per_client(M: np.ndarray, k: int) -> None:
        M = np.where(allowed[None, :], M, -np.inf)
        idx = np.argpartition(-M, k, axis=1)[:, :k]
        ok = np.isfinite(np.take_along_axis(M, idx, 1))
        rows = np.broadcast_to(np.arange(n)[:, None], idx.shape)
        keys.append(rows[ok].astype(np.int64) * P + idx[ok])

    def same_for_all(score: np.ndarray, k: int) -> None:
        s = np.where(allowed & (np.nan_to_num(score) > 0), score, -np.inf)
        top = np.argpartition(-s, k)[:k]
        top = top[np.isfinite(s[top])]
        keys.append((np.arange(n, dtype=np.int64)[:, None] * P + top[None, :]).ravel())

    per_client(st.rep_score[c_idx], K_SOURCES["repurchase"])
    co = st.coscore[c_idx]
    per_client(np.where(co > 0, co, -np.inf), K_SOURCES["copurchase"])
    catpop = st.aff[c_idx][:, data.cat_of_p] * st.pop_long[None, :]
    per_client(np.where(catpop > 0, catpop, -np.inf), K_SOURCES["category"])
    sv = st.svd[c_idx]
    per_client(np.where(sv > 0, sv, -np.inf), K_SOURCES["svd"])
    same_for_all(st.pop30 * st.trend, K_SOURCES["trending"])
    same_for_all(np.nan_to_num(st.ly_cnt) * np.nan_to_num(st.ly_lift), K_SOURCES["seasonal"])
    same_for_all(st.promo_plan * st.pop30, K_SOURCES["promo"])
    uniq = np.unique(np.concatenate(keys))
    return c_idx[uniq // P], (uniq % P).astype(np.int64)

def build_rows(data: RecData, st: SimpleNamespace, c: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """Features for each (client c, product p) pair, at date st.D."""
    D = st.D
    cat = data.cat_of_p[p]
    age = (D - data.birth_day[c]) / 365.25
    p_female = st.p_female[p]
    sex = data.sex[c]
    f = {
        "cp_cnt": st.cnt[c, p], "cp_rec": st.rec[c, p], "cp_gap": st.gap[c, p], "cp_due": st.due[c, p],
        "cp_co": st.coscore[c, p], "cp_svd": st.svd[c, p], "cp_cat_cnt": st.cat_cnt[c, cat],
        "cp_cat90": st.cat_cnt90[c, cat], "cp_cat_rec": st.cat_rec[c, cat], "cp_cat_share": st.cat_share[c, cat],
        "cp_interest": np.where(data.interest_known[c], data.interest[c, cat], np.nan),
        "cp_catpop": st.aff[c, cat] * st.pop_long[p], "cp_price_gap": data.log_price[p] - st.client_logp[c],
        "cp_sex_match": np.where(np.isnan(sex), np.nan, np.where(sex == 1, p_female, 1 - p_female)), "cp_age_gap": np.abs(age - st.p_age[p]),
        "cp_inc_gap": data.income[c] - st.p_inc[p], "cp_hh_gap": data.hh[c] - st.p_hh[p],
        "p_cat": cat, "p_logprice": data.log_price[p], "p_price_rel": data.log_price[p] - data.cat_median_logp[cat],
        "p_perish": data.perishable[p], "p_pop7": st.pop7[p], "p_pop30": st.pop30[p], "p_pop90": st.pop90[p], "p_pop180": st.pop180[p], "p_pop_all": st.pop_all[p],
        "p_trend": st.trend[p], "p_ly_cnt": st.ly_cnt[p], "p_ly_lift": st.ly_lift[p], "p_promo_now": st.promo_now[p],
        "p_promo_plan": st.promo_plan[p], "p_promo_days": st.promo_days[p], "p_female": p_female, "p_age": st.p_age[p],
        "p_inc": st.p_inc[p], "p_hh": st.p_hh[p], "p_nbuyers": st.p_nbuyers[p],
        "c_sex": sex, "c_age": age, "c_inc": data.income[c], "c_hh": data.hh[c], "c_occ": data.occ[c],
        "c_edu": data.edu[c], "c_region": data.region[c], "c_norders": st.n_orders[c], "c_rec": st.c_rec[c],
        "c_basket": st.basket[c], "c_tenure": D - data.created_day[c], "c_logp": st.client_logp[c],
    }
    for name, value in st.calendar.items():
        f[name] = np.full(len(c), value)
    df = pd.DataFrame(f)[FEATURES].astype(np.float32)
    df["c"], df["p"] = c, p
    return df


def positives(data: RecData, D: int) -> pd.DataFrame:
    """Actual purchases (client, product) in the [D, D + HORIZON) window."""
    d = data.events["day"].to_numpy()
    ev = data.events[(d >= D) & (d < D + HORIZON)]
    return ev[["c", "p"]].drop_duplicates().reset_index(drop=True)
