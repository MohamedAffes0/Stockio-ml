"""
Product recommendation API (M1).

    uv run uvicorn stockio.api.main:app --port 8000
    DATABASE_URL=postgresql://... uv run uvicorn stockio.api.main:app   # reads the database instead of CSV files
"""

import os
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from stockio.features.recommendations import EDUCATION, INCOME, OCCUPATIONS, REGION
from stockio.models.recommendations import TOP_K
from stockio.serving.recommender import Profile, Recommender

Governorate = Literal[tuple(REGION)]
Occupation = Literal[tuple(OCCUPATIONS)]
Education = Literal[tuple(EDUCATION)]
Income = Literal[tuple(INCOME)]

class RecommendationRequest(BaseModel):
    """All fields are optional. Send the profile only if the client has consented to profiling."""

    client_id: int | None = Field(None, description="Known client: their purchase history is read from the database.")
    sex: Literal["F", "M"] | None = None
    age: float | None = Field(None, ge=10, le=110)
    occupation: Occupation | None = None
    education: Education | None = None
    income: Income | None = None
    household_size: int | None = Field(None, ge=1, le=15)
    governorate: Governorate | None = None
    interests: list[int] | None = Field(None, description="Category identifiers (categories table).")
    exclude_product_ids: list[int] | None = Field(None, description="Products not to suggest.")
    cart_product_ids: list[int] | None = Field(None, description="Products in the current cart: never suggested. For a known client, "
                                                    "the cart stored in the database (carts, cart_items) is excluded too.")
    k: int = Field(TOP_K, ge=1, le=50, description="Number of suggestions.")

class Item(BaseModel):
    rank: int
    product_id: int
    name: str
    category: str
    description: str | None
    image_url: str | None
    unit_price: float
    score: float = Field(description="Ranking score, useful for comparing products, not a calibrated probability.")
    already_bought: bool = Field(description="The client has already bought this product: display it under 'your usuals'; otherwise, under 'discover'.")

class RecommendationResponse(BaseModel):
    mode: Literal["history", "profile", "anonymous"] = Field(description="What was used: purchase history, profile only, or nothing (popular and seasonal products).")
    client_id: int | None
    model_version: str
    predicted_for: str
    items: list[Item]

class CartItem(Item):
    related_to_product_id: int | None = Field(description="Cart product this one is often bought with (null if the link is weak): display 'often bought with ...' only when set.")


class CartResponse(BaseModel):
    mode: Literal["history", "profile", "anonymous", "empty_cart"] = Field(description="'empty_cart': no product in the cart, nothing to suggest.")
    client_id: int | None
    model_version: str
    predicted_for: str
    cart_product_ids: list[int] = Field(description="Cart used: the one sent plus, for a known client, the one stored in the database.")
    items: list[CartItem]


def _refresh_loop(rec: Recommender, seconds: float, stop: threading.Event) -> None:
    while not stop.wait(seconds):
        rec.reload()

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.recommender = Recommender()
    stop = threading.Event()
    seconds = float(os.environ.get("STOCKIO_REFRESH_SECONDS", "0"))
    if seconds > 0:
        threading.Thread(target=_refresh_loop, args=(app.state.recommender, seconds, stop), daemon=True).start()
    yield
    stop.set()

app = FastAPI(title="Stockio : suggestions de produits", version="1.0", lifespan=lifespan)

@app.get("/health")
def health() -> dict:
    """Return the service status and model version. Call before running recommendation tests."""
    rec: Recommender = app.state.recommender
    return {"status": "ok", "model_version": rec.version, "trained_until": rec.trained_until,
            "predicted_for": str(rec.ctx.data.date(rec.ctx.data.now_day).date())}

@app.post("/recommendations", response_model=RecommendationResponse)
def recommendations(req: RecommendationRequest) -> dict:
    """Return product recommendations for a given client."""
    rec: Recommender = app.state.recommender
    unknown = [c for c in req.interests or [] if c not in rec.ctx.cat_index]
    if unknown:
        raise HTTPException(422, f"Unknown categories: {unknown}")
    profile = Profile(sex=req.sex, age=req.age, occupation=req.occupation, education=req.education, income=req.income,
                        household_size=req.household_size, governorate=req.governorate, interests=req.interests)
    return rec.recommend(req.client_id, profile, req.k, req.exclude_product_ids, req.cart_product_ids)


@app.post("/recommendations/cart", response_model=CartResponse)
def cart_recommendations(req: RecommendationRequest) -> dict:
    """Products that go with the current cart (cart_product_ids and, for a known client, the cart stored in the database)."""
    rec: Recommender = app.state.recommender
    unknown = [c for c in req.interests or [] if c not in rec.ctx.cat_index]
    if unknown:
        raise HTTPException(422, f"Catégories inconnues : {unknown}")
    profile = Profile(sex=req.sex, age=req.age, occupation=req.occupation, education=req.education, income=req.income,
                        household_size=req.household_size, governorate=req.governorate, interests=req.interests)
    return rec.recommend_for_cart(req.client_id, profile, req.k, req.exclude_product_ids, req.cart_product_ids)


@app.post("/reload")
def reload() -> dict:
    """Reload the database (new purchases, inventory, promotions). Call after a major data change."""
    app.state.recommender.reload()
    return health()
