"""
M1 training: product recommendations for the customer page.

    uv run python -m stockio.jobs.recommendations [--model-version V]

Steps: training datasets -> model type selection on the validation set ->
evaluation on the test set (once) -> final model on all data ->
saving the model and report.
"""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from stockio import config
from stockio.features import recommendations as F
from stockio.models import recommendations as R
from stockio.plots import recommendations as plots

REPORT_FILE = config.REPORTS_DIR / "recommendations_metrics.json"

# Incomplete profile scenarios: (share of affected customers, share of fields erased for them).
PARTIAL_SCENARIOS = {"profil complet": (0.0, 0.0), "la moitié des variables effacées": (1.0, 0.5), "aucun profil": (1.0, 1.0)}

def _round(obj, n: int = 4):
    if isinstance(obj, dict):
        return {k: _round(v, n) for k, v in obj.items()}
    return round(obj, n) if isinstance(obj, float) else obj

def profile_effects(data: F.RecData, top: pd.DataFrame, D: int) -> dict:
    """Sanity check: do the recommendations reflect the profile? (consenting customers)"""
    names = np.array(data.cat_names)[data.cat_of_p[top["p"]]]
    df = pd.DataFrame({"c": top["c"].to_numpy(), "cat": names})
    age = (D - data.birth_day) / 365.25

    def share(category: str, mask: np.ndarray) -> float:
        subset = df[df["c"].isin(np.where(mask)[0])]
        return float((subset["cat"] == category).mean()) if len(subset) else float("nan")

    consenting = data.consent
    return {
        "beaute : femmes vs hommes": [share("beaute", consenting & (data.sex == 1)), share("beaute", consenting & (data.sex == 0))],
        "sante : 45 ans et plus vs moins de 25 ans": [share("sante", consenting & (age >= 45)), share("sante", consenting & (age < 25))],
        "boissons : moins de 25 ans vs 45 ans et plus": [share("boissons", consenting & (age < 25)), share("boissons", consenting & (age >= 45))],
        "jouets_bebe : foyer de 4+ vs foyer seul": [share("jouets_bebe", consenting & (data.hh >= 4)), share("jouets_bebe", consenting & (data.hh == 1))],
    }

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--model-version", help="nom de la version (défaut : recommendations-AAAAMMJJ, date des données)")
    args = ap.parse_args(argv)
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    data = F.load_data()
    version = args.model_version or f"recommendations-{data.date(data.now_day):%Y%m%d}"
    splits = R.split_cutoffs(data)
    log(f"{data.n_clients:,} clients, {data.n_products} produits, {len(data.events):,} achats | version {version}")
    log(f"coupures : {len(splits['train'])} pour l'entraînement ({data.date(splits['train'][0]).date()} -> {data.date(splits['train'][-1]).date()}), "
        f"validation {data.date(splits['valid']).date()}, test {data.date(splits['test']).date()}")

    train = R.build_dataset(data, splits["train"], R.NEG_FRACTION, profile_dropout=R.PROFILE_DROPOUT)
    valid = R.build_dataset(data, [splits["valid"]])
    log(f"entraînement : {len(train):,} exemples dont {int(train['y'].sum()):,} achats | validation : {len(valid):,}")

    tried = {}
    for objective in ("binary", "lambdarank"):
        model = R.fit(train, valid, objective)
        metrics = R.evaluate_cutoff(data, splits["valid"], model)["methods"]["model"]["tous"]
        tried[objective] = {"model": model, "ndcg@10": metrics["ndcg@10"], "recall@20": metrics["recall@20"], "n_trees": R.best_iteration(model)}
        log(f"{objective:10s} validation : ndcg@10 {metrics['ndcg@10']:.3f}, rappel@20 {metrics['recall@20']:.3f} ({tried[objective]['n_trees']} arbres)")
    objective = max(tried, key=lambda o: tried[o]["ndcg@10"])
    chosen = tried[objective]

    test = R.evaluate_cutoff(data, splits["test"], chosen["model"])
    test_methods = test["methods"]
    best_base = max((k for k in test_methods if k != "model"), key=lambda k: test_methods[k]["tous"]["recall@20"])
    log(f"TEST ({test['cutoff']}) : rappel@20 {test_methods['model']['tous']['recall@20']:.3f} vs {test_methods[best_base]['tous']['recall@20']:.3f} "
        f"({R.BASELINES[best_base]}) | ndcg@10 {test_methods['model']['tous']['ndcg@10']:.3f} vs {test_methods[best_base]['tous']['ndcg@10']:.3f}")

    # Suggestions linked to the cart: weight of the cart chosen on the validation month, measured once on the test month.
    cart_valid = R.evaluate_cart(data, splits["valid"], chosen["model"])
    cart_weight = R.best_weight(cart_valid)
    cart_test = R.evaluate_cart(data, splits["test"], chosen["model"], (cart_weight,))
    cart_methods = cart_test["methods"]
    log(f"PANIER ({cart_test['cutoff']}, {cart_test['n_cases']:,} cas, poids {cart_weight:g}) : hit@10 "
        f"{cart_methods[f'blend (weight {cart_weight:g})']['hit@10']:.3f} vs {cart_methods['personal score alone']['hit@10']:.3f} (sans panier), "
        f"{cart_methods['cart alone']['hit@10']:.3f} (panier seul), {cart_methods['popularity']['hit@10']:.3f} (popularité)")

    # Final model: all cutoffs whose window has ended (including validation and test).
    first = (pd.Timestamp(R.FIRST_CUTOFF) - data.start).days
    final_cuts = list(range(first, data.now_day - F.HORIZON + 1, 15))
    full_train = R.build_dataset(data, final_cuts, R.NEG_FRACTION, profile_dropout=R.PROFILE_DROPOUT)
    final = R.fit(full_train, None, objective, n_estimators=int(chosen["n_trees"] * 1.1) + 1)
    log(f"modèle final : {len(full_train):,} exemples, {len(final_cuts)} coupures")

    # Robustness measures use the model trained BEFORE the validation month (the final model has seen the test month).
    # Partial profile: same test clients, with part of the profile erased (including candidates).
    partial = {}
    for name, (p_client, p_field) in PARTIAL_SCENARIOS.items():
        m = R.evaluate_partial_profile(data, splits["test"], chosen["model"], p_client, p_field)
        partial[name] = {k: m[k] for k in ("recall@20", "ndcg@10", "map@12")}
        log(f"profil partiel [{name}] : rappel@20 {m['recall@20']:.3f}, ndcg@10 {m['ndcg@10']:.3f}")

    # New client: consenting test buyers, without their history, with or without a profile.
    cold = {}
    for name, (p_client, p_field) in {"avec profil": (0.0, 0.0), "sans profil": (1.0, 1.0)}.items():
        m = R.evaluate_partial_profile(data, splits["test"], chosen["model"], p_client, p_field, cold_start=True)
        cold[name] = {k: m[k] for k in ("n_clients", "recall@20", "ndcg@10", "map@12")}
        cold["popularité"] = {k: m["popularity"][k] for k in ("n_clients", "recall@20", "ndcg@10", "map@12")}
        log(f"nouveau client [{name}] : rappel@20 {m['recall@20']:.3f}, ndcg@10 {m['ndcg@10']:.3f} | popularité {m['popularity']['recall@20']:.3f} / {m['popularity']['ndcg@10']:.3f}")

    top = R.recommend(data, final, data.now_day)  # only for the report's sanity check

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.MODELS_DIR / f"{version}.joblib"
    joblib.dump({"model": final, "objective": objective, "features": F.FEATURES, "version": version, "cart_weight": cart_weight,
                    "trained_until": str(data.date(data.now_day - 1).date())}, model_path)

    figures = [plots.comparison(test), plots.segments(test), plots.importance(final)]
    gain = pd.Series(final.booster_.feature_importance("gain"), index=F.FEATURES)
    report = {
        "model_version": version, "objective": objective, "predicted_on": str(data.date(data.now_day).date()),
        "horizon_days": F.HORIZON, "top_k": R.TOP_K,
        "split": {"train_cutoffs": len(splits["train"]), "valid": str(data.date(splits["valid"]).date()), "test": str(data.date(splits["test"]).date())},
        "params": {**R.PARAMS, "n_estimators_validation": chosen["n_trees"]},
        "validation": {o: {k: v for k, v in d.items() if k != "model"} for o, d in tried.items()},
        "test": test,
        "improvement_vs_best_baseline": {
            "baseline": best_base,
            **{k: test_methods["model"]["tous"][k] / test_methods[best_base]["tous"][k] - 1 for k in ("recall@20", "ndcg@10", "map@12")},
        },
        "feature_importance_top15": (gain / gain.sum()).sort_values(ascending=False).head(15).to_dict(),
        "cart": {"weight": cart_weight, "validation": cart_valid, "test": cart_test},
        "partial_profile_on_test": partial,
        "cold_start_on_test": cold,
        "profile_effects_on_recommendations": profile_effects(data, top, data.now_day),
        "figures": figures, "model_file": str(model_path),
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(_round(report), indent=2, ensure_ascii=False))
    log(f"rapport : {REPORT_FILE}")

if __name__ == "__main__":
    main()
