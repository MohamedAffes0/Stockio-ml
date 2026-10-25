"""
Product recommendation model (M1).

Two stages:
1. Candidate generation (stockio.features.recommendations): ~100 plausible products per customer.
2. Ranking: LightGBM estimates the probability that a customer will purchase each candidate
    within 30 days, then keeps the top k.

The split is temporal. At the beginning of each month (the cutoff date), we predict
the following month's purchases using only prior history:
    training: cutoffs up to the one preceding validation;
    validation: August 2026 (tuning and early stopping);
    test: September 2026 (final measurement, never used to tune the model).
"""

from stockio.models.recommendations.baselines import BASELINES, baseline_recs  # noqa: F401
from stockio.models.recommendations.cart import CART_WEIGHT, WEIGHT_GRID, best_weight, cart_score, evaluate_cart, personal_scores, related_to  # noqa: F401
from stockio.models.recommendations.dataset import NEG_FRACTION, PROFILE_DROPOUT, build_dataset, prepare  # noqa: F401
from stockio.models.recommendations.evaluation import evaluate_cutoff, evaluate_partial_profile  # noqa: F401
from stockio.models.recommendations.ranking import DISCOVERY_SLOTS, TOP_K, recommend, top_list  # noqa: F401
from stockio.models.recommendations.split import FIRST_CUTOFF, month_cutoffs, split_cutoffs  # noqa: F401
from stockio.models.recommendations.train import PARAMS, best_iteration, fit, score  # noqa: F401
