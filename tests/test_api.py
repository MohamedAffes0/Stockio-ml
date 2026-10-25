"""Tests for the API endpoints for recommendation model (M1)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from stockio import config
from stockio.api.main import app
from stockio.features import recommendations as F
from stockio.models import recommendations as R

pytestmark = pytest.mark.skipif(
    not (config.RAW_DIR / "orders.csv").exists() or not list(config.MODELS_DIR.glob("recommendations-*.joblib")),
    reason="generated data or model missing (db/generate_data.py, python -m stockio.jobs.recommendations)",
)

@pytest.fixture(scope="module")
def api():
    with TestClient(app) as client:
        yield client

def ask(api, **body) -> dict:
    r = api.post("/recommendations", json=body)
    assert r.status_code == 200, r.text
    return r.json()

def product_ids(resp: dict) -> list[int]:
    return [i["product_id"] for i in resp["items"]]

def test_api_matches_batch_computation(api):
    """Same client, same model: the API must return exactly the batch computation list."""
    rec = app.state.recommender
    ctx = rec.ctx
    idx = np.array([0, 1, 2, 50])  # including a client without consent
    c, p = F.candidate_pairs(ctx.data, ctx.state, idx, ctx.allowed)
    rows = F.build_rows(ctx.data, ctx.state, c, p)
    rows["score"] = R.score(rec.model, rows)
    top = R.top_list(rows)
    for i in idx:
        expected = set(ctx.data.product_ids[top[top["c"] == i]["p"]])
        assert set(product_ids(ask(api, client_id=int(ctx.data.client_ids[i])))) == expected

def test_output_shape_and_rules(api):
    resp = ask(api, sex="F", age=30, k=12, exclude_product_ids=[1, 2, 3])
    ids = product_ids(resp)
    ctx = app.state.recommender.ctx
    assert len(ids) == len(set(ids)) == 12
    assert [i["rank"] for i in resp["items"]] == list(range(1, 13))
    assert not {1, 2, 3} & set(ids)
    assert ctx.allowed[[ctx.product_index[i] for i in ids]].all(), "inactive or out-of-stock product suggested"
    assert sum(not i["already_bought"] for i in resp["items"]) == 12, "a client without history has not bought anything yet"

def test_modes(api):
    ctx = app.state.recommender.ctx
    buyer = int(ctx.data.client_ids[np.argmax(ctx.state.n_orders[:-1])])
    assert ask(api, client_id=buyer)["mode"] == "history"
    assert ask(api)["mode"] == "anonymous"
    assert ask(api, client_id=10**9)["mode"] == "anonymous"
    assert ask(api, sex="M")["mode"] == "profile"

def test_interests_steer_new_client_suggestions(api):
    by_category = lambda r: sum(i["category"] == "beaute" for i in r["items"])  # noqa: E731
    assert by_category(ask(api, interests=[5])) > by_category(ask(api))

def test_requests_do_not_leak_into_each_other(api):
    """The workspace is shared: a request with a profile must not change the next one."""
    before = ask(api)
    ask(api, sex="F", age=22, interests=[5, 6], governorate="Tozeur")
    ask(api, client_id=int(app.state.recommender.ctx.data.client_ids[1]))
    assert ask(api) == before

def test_invalid_requests_are_rejected(api):
    assert api.post("/recommendations", json={"sex": "X"}).status_code == 422
    assert api.post("/recommendations", json={"interests": [999]}).status_code == 422
    assert api.post("/recommendations", json={"k": 0}).status_code == 422
    assert api.post("/recommendations", json={"governorate": "Paris"}).status_code == 422

def test_profile_dropout_masks_only_what_it_says():
    data = F.load_data(max_clients=300)
    none = F.mask_profile(data, 0.0, 0.0)
    np.testing.assert_array_equal(none.sex, data.sex)
    allout = F.mask_profile(data, 1.0, 1.0)
    assert np.isnan(allout.birth_day).all() and not allout.interest_known.any() and not allout.interest.any()
    half = F.mask_profile(data, 1.0, 0.5)
    share = np.isnan(half.income[data.consent]).mean()
    assert 0.35 < share < 0.65

def test_cart_products_are_never_suggested(api, monkeypatch):
    """Le panier enregistré en base et le panier envoyé par l'appelant sont exclus des suggestions."""
    from stockio import db

    carts, items = db.load_table("carts"), db.load_table("cart_items")
    hit = None
    monkeypatch.setattr(db, "load_cart", lambda client_id: [])  # sans le panier de la base
    for client_id in carts["client_id"].head(60):
        cart = set(items[items["cart_id"] == carts.loc[carts["client_id"] == client_id, "id"].iat[0]]["product_id"])
        overlap = cart & set(product_ids(ask(api, client_id=int(client_id), k=50)))
        if overlap:
            hit = (int(client_id), overlap)
            break
    assert hit, "aucun client de test n'a un produit de son panier dans ses suggestions : le test ne prouve rien"
    client_id, overlap = hit

    assert not overlap & set(product_ids(ask(api, client_id=client_id, k=50, cart_product_ids=list(overlap))))  # panier envoyé
    monkeypatch.undo()
    cart_in_db = set(db.load_cart(client_id))
    assert overlap <= cart_in_db and not cart_in_db & set(product_ids(ask(api, client_id=client_id, k=50)))  # panier en base


def test_cart_suggestions(api):
    cart = [1]  # couscous : les harissas s'achètent avec
    resp = api.post("/recommendations/cart", json={"cart_product_ids": cart, "k": 15}).json()
    ids = product_ids(resp)
    assert resp["cart_product_ids"] == cart and len(ids) == 15 and not set(cart) & set(ids)
    related = [i["related_to_product_id"] for i in resp["items"]]
    assert set(related) <= {None, 1} and any(r == 1 for r in related), "au moins un produit doit être lié au panier"
    assert api.post("/recommendations/cart", json={"cart_product_ids": [10**9]}).json()["mode"] == "empty_cart"
    empty = api.post("/recommendations/cart", json={}).json()
    assert empty["mode"] == "empty_cart" and empty["items"] == []


def test_cart_suggestions_use_the_stored_cart(api, monkeypatch):
    from stockio import db

    monkeypatch.setattr(db, "load_cart", lambda client_id: [95, 102])
    resp = api.post("/recommendations/cart", json={"client_id": 69, "cart_product_ids": [1], "k": 30}).json()
    assert resp["cart_product_ids"] == [1, 95, 102]
    assert not {1, 95, 102} & set(product_ids(resp))
