"""
M5 — Coupon targeting routes (uplift model).
"""

import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from stockio import config, db
from stockio.features.coupon import FEATURES, build_candidate_features
from stockio.features.coupon_affinity import score_product_affinity
from stockio.models import coupon as M

router = APIRouter(prefix="/coupon")


class CouponModel:
    """M5 uplift model loaded at startup, reloadable without restarting the server."""

    def __init__(self, model_file: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._model_file: Path | None = None
        self._saved: dict | None = None
        self._load(model_file)

    def _load(self, model_file: str | Path | None = None) -> None:
        if model_file:
            path = Path(model_file)
        else:
            models = sorted(config.MODELS_DIR.glob("coupon-*.joblib"))
            if not models:
                self._saved = None
                return
            path = models[-1]
        saved = joblib.load(path)
        with self._lock:
            self._saved = saved
            self._model_file = path

    def reload(self, model_file: str | Path | None = None) -> str:
        self._load(model_file)
        return str(self._model_file)

    @property
    def available(self) -> bool:
        return self._saved is not None

    @property
    def version(self) -> str:
        return self._saved["version"] if self._saved else "none"

    @property
    def model_t(self):
        return self._saved["model_t"] if self._saved else None

    @property
    def model_c(self):
        return self._saved["model_c"] if self._saved else None

    def predict_uplift(self, X):
        return M.predict_uplift(self.model_t, self.model_c, X)


def _get_coupon_model(request: Request) -> CouponModel:
    return request.app.state.coupon_model


class CouponCandidate(BaseModel):
    client_id: int
    uplift_score: float
    p_treated: float
    p_control: float
    recency_days: int
    model_version: str


class CandidatesResponse(BaseModel):
    n_candidates: int
    top_k: int
    model_version: str
    candidates: list[CouponCandidate]


@router.post("/candidates", response_model=CandidatesResponse)
def coupon_candidates(
    k: int = 140,
    discount_percent: int = 10,
    min_order_amount: int = 0,
    dm: CouponModel = Depends(_get_coupon_model),
) -> dict:
    """
    Score all eligible clients and return the top k candidates sorted by uplift.

    Parameters:
        k                : number of candidates to return (default: 140, typical campaign size)
        discount_percent : planned coupon value (10/15/20/25 %)
        min_order_amount : planned coupon minimum order amount (0/50/80)
    """
    if not dm.available:
        raise HTTPException(
            503,
            "Modèle M5 non disponible. Lancer d'abord `uv run python -m stockio.jobs.coupon_targeting`.",
        )

    candidates_df = build_candidate_features(
        discount_percent=discount_percent,
        min_order_amount=min_order_amount,
    )

    if candidates_df.empty:
        return {
            "n_candidates": 0,
            "top_k": k,
            "model_version": dm.version,
            "candidates": [],
        }

    uplift = dm.predict_uplift(candidates_df)
    p_t = dm.model_t.predict_proba(candidates_df[FEATURES])[:, 1]
    p_c = dm.model_c.predict_proba(candidates_df[FEATURES])[:, 1]

    candidates_df = candidates_df.copy()
    candidates_df["uplift_score"] = uplift
    candidates_df["p_treated"] = p_t
    candidates_df["p_control"] = p_c
    candidates_df = candidates_df.sort_values("uplift_score", ascending=False).head(k)

    result = []
    for _, row in candidates_df.iterrows():
        result.append({
            "client_id": int(row["client_id"]),
            "uplift_score": round(float(row["uplift_score"]), 4),
            "p_treated": round(float(row["p_treated"]), 4),
            "p_control": round(float(row["p_control"]), 4),
            "recency_days": int(row.get("recency_days", 0)),
            "model_version": dm.version,
        })

    return {
        "n_candidates": len(candidates_df),
        "top_k": k,
        "model_version": dm.version,
        "candidates": result,
    }


class ProductCouponCandidate(BaseModel):
    client_id: int
    combined_score: float
    p_treated: float
    affinity_score: float
    bought_product_before: bool
    category_purchase_count: int
    model_version: str


class ProductCandidatesResponse(BaseModel):
    product_id: int
    n_candidates: int
    top_k: int
    model_version: str
    candidates: list[ProductCouponCandidate]


@router.post("/product_candidates", response_model=ProductCandidatesResponse)
def coupon_product_candidates(
    product_id: int,
    discount_percent: int = 20,
    min_order_amount: int = 0,
    k: int = 140,
    dm: CouponModel = Depends(_get_coupon_model),
) -> dict:
    """
    Clients most likely to buy product_id when sent a coupon.

    Combined score = product_affinity × p_treated (coupon responsiveness from the M5 model).
    Clients who regularly buy in the category but have never bought this product
    receive a discovery bonus (×1.5 on affinity).

    Falls back to p_treated alone if no client has category history.

    Parameters:
        product_id       : target product id (slow-moving product to promote)
        discount_percent : coupon value (10/15/20/25 %, default: 20)
        min_order_amount : minimum order amount (0/50/80, default: 0)
        k                : number of candidates to return (default: 140)
    """
    if not dm.available:
        raise HTTPException(
            503,
            "Modèle M5 non disponible. Lancer d'abord `uv run python -m stockio.jobs.coupon_targeting`.",
        )

    candidates_df = build_candidate_features(
        discount_percent=discount_percent,
        min_order_amount=min_order_amount,
    )
    if candidates_df.empty:
        raise HTTPException(422, "Aucun client éligible.")

    uplift = dm.predict_uplift(candidates_df)
    p_t = dm.model_t.predict_proba(candidates_df[FEATURES])[:, 1]
    candidates_df = candidates_df.copy()
    candidates_df["uplift_score"] = uplift
    candidates_df["p_treated"] = p_t

    affinity_df = score_product_affinity(product_id=product_id)
    if affinity_df.empty:
        raise HTTPException(404, f"Produit {product_id} introuvable.")

    merged = candidates_df[["client_id", "p_treated", "uplift_score"]].merge(
        affinity_df, on="client_id", how="left"
    )
    merged["affinity_score"] = merged["affinity_score"].fillna(0.0)
    merged["bought_product_before"] = merged["bought_product_before"].fillna(False)
    merged["category_purchases_count"] = (
        merged["category_purchases_count"].fillna(0).astype(int)
    )

    merged["combined_score"] = merged["affinity_score"] * merged["uplift_score"].clip(lower=0)
    # Fallback: if no client has affinity for this product, rank by uplift alone
    if merged["combined_score"].max() == 0:
        merged["combined_score"] = merged["uplift_score"]

    merged = merged.sort_values("combined_score", ascending=False).head(k)

    result = [
        {
            "client_id": int(row.client_id),
            "combined_score": round(float(row.combined_score), 4),
            "p_treated": round(float(row.p_treated), 4),
            "affinity_score": round(float(row.affinity_score), 4),
            "bought_product_before": bool(row.bought_product_before),
            "category_purchase_count": int(row.category_purchases_count),
            "model_version": dm.version,
        }
        for row in merged.itertuples(index=False)
    ]

    return {
        "product_id": product_id,
        "n_candidates": len(result),
        "top_k": k,
        "model_version": dm.version,
        "candidates": result,
    }


@router.post("/reload")
def coupon_reload(
    model_file: str | None = None,
    dm: CouponModel = Depends(_get_coupon_model),
) -> dict:
    """Reload the M5 model from disk. Optional parameter: model_file (.joblib path)."""
    path = dm.reload(model_file)
    return {"status": "ok", "model_version": dm.version, "model_file": path}
