"""
M1 — product recommendation routes.
"""

import threading
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from stockio.features.recommendations import EDUCATION, INCOME, OCCUPATIONS, REGION
from stockio.models.recommendations import TOP_K
from stockio.serving.recommender import Profile, Recommender

router = APIRouter()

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
    cart_product_ids: list[int] | None = Field(None, description="Products in the current cart: never suggested. "
                                                "For a known client, the cart stored in the database is excluded too.")
    k: int = Field(TOP_K, ge=1, le=50, description="Number of suggestions.")

class Item(BaseModel):
    rank: int
    product_id: int
    name: str
    category: str
    description: str | None
    images: list[str] = Field(description="Image URLs, main one first; relative to the back-end address.")
    unit_price: float
    score: float = Field(description="Ranking score, useful for comparing products, not a calibrated probability.")
    already_bought: bool = Field(description="The client has already bought this product.")

class RecommendationResponse(BaseModel):
    mode: Literal["history", "profile", "anonymous"] = Field(
        description="What was used: purchase history, profile only, or nothing (popular and seasonal products).")
    client_id: int | None
    model_version: str
    predicted_for: str
    items: list[Item]

class CartItem(Item):
    related_to_product_id: int | None = Field(
        description="Cart product this one is often bought with (null if the link is weak).")

class CartResponse(BaseModel):
    mode: Literal["history", "profile", "anonymous", "empty_cart"] = Field(
        description="'empty_cart': no product in the cart, nothing to suggest.")
    client_id: int | None
    model_version: str
    predicted_for: str
    cart_product_ids: list[int] = Field(description="Cart used: the one sent plus, for a known client, the one stored in the database.")
    items: list[CartItem]

def _get_recommender(request: Request) -> Recommender:
    return request.app.state.recommender

def _refresh_loop(rec: Recommender, seconds: float, stop: threading.Event) -> None:
    while not stop.wait(seconds):
        rec.reload()

def _parse_request(req: RecommendationRequest, rec: Recommender) -> Profile:
    unknown = [c for c in req.interests or [] if c not in rec.ctx.cat_index]
    if unknown:
        raise HTTPException(422, f"Unknown categories: {unknown}")
    return Profile(sex=req.sex, age=req.age, occupation=req.occupation, education=req.education,
                    income=req.income, household_size=req.household_size,
                    governorate=req.governorate, interests=req.interests)

@router.post("/recommendations", response_model=RecommendationResponse)
def recommendations(req: RecommendationRequest, rec: Recommender = Depends(_get_recommender)) -> dict:
    """Return product recommendations for a given client."""
    return rec.recommend(req.client_id, _parse_request(req, rec), req.k, req.exclude_product_ids, req.cart_product_ids)

@router.post("/recommendations/cart", response_model=CartResponse)
def cart_recommendations(req: RecommendationRequest, rec: Recommender = Depends(_get_recommender)) -> dict:
    """Products that go with the current cart."""
    return rec.recommend_for_cart(req.client_id, _parse_request(req, rec), req.k, req.exclude_product_ids, req.cart_product_ids)

@router.post("/reload")
def reload(rec: Recommender = Depends(_get_recommender)) -> dict:
    """Reload the database (new purchases, inventory, promotions). Call after a major data change."""
    rec.reload()
    return {"status": "ok", "model_version": rec.version, "trained_until": rec.trained_until,
            "predicted_for": str(rec.ctx.data.date(rec.ctx.data.now_day).date())}
