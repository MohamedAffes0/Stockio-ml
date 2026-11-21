"""
M5 — Coupon targeting with an uplift model (T-learner).

    uv run python -m stockio.jobs.coupon_targeting [--dry-run]

Steps:
    1. Load treatment/control cohorts (all past campaigns).
    2. Dynamic temporal split: test = last 2 batches, valid = batch before that.
    3. Train the T-learner on train+valid with early stopping on valid.
    4. Evaluate on test (Qini curve, AUUC).
    5. Save models/coupon-YYYYMMDD.joblib.
    6. Score eligible clients for the next campaign.
    7. Write reports/coupon_uplift_metrics.json.
"""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from stockio import config, db
from stockio.features.coupon import FEATURES, build_candidate_features, load_data
from stockio.models import coupon as M
from stockio.plots import uplift as plots

REPORT_FILE = config.REPORTS_DIR / "coupon_uplift_metrics.json"
CANDIDATES_FILE = config.PROCESSED_DIR / "coupon_uplift_candidates.csv"


def _compute_split_dates(
    df: pd.DataFrame,
) -> tuple[list[pd.Timestamp], list[pd.Timestamp], list[pd.Timestamp]]:
    """
    Dynamic batch split:
        test  = last 2 batches
        valid = batch before that
        train = everything else
    """
    batch_dates = sorted(df["batch_date"].unique())
    if len(batch_dates) < 4:
        raise ValueError(
            f"Not enough batches for train/valid/test split ({len(batch_dates)} batches)."
        )
    test_dates  = batch_dates[-2:]
    valid_dates = [batch_dates[-3]]
    train_dates = batch_dates[:-3]
    return train_dates, valid_dates, test_dates


def _split(
    df: pd.DataFrame,
    train_dates: list,
    valid_dates: list,
    test_dates: list,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df[df["batch_date"].isin(train_dates)]
    valid = df[df["batch_date"].isin(valid_dates)]
    test  = df[df["batch_date"].isin(test_dates)]
    return train, valid, test


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dry-run", action="store_true", help="do not write results to disk")
    ap.add_argument("--model-version", help="version name (default: coupon-YYYYMMDD)")
    args = ap.parse_args(argv)
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    # 1. Load cohorts
    log("chargement des cohortes...")
    df, true_propensity = load_data()
    version = args.model_version or f"coupon-{pd.Timestamp.now():%Y%m%d}"
    log(
        f"{len(df):,} observations chargées "
        f"({df['treatment'].sum():,} traités, {(~df['treatment'].astype(bool)).sum():,} contrôles)"
    )
    log(f"taux de conversion global : {df['outcome'].mean():.1%} "
        f"(traités {df.loc[df['treatment']==1,'outcome'].mean():.1%}, "
        f"contrôles {df.loc[df['treatment']==0,'outcome'].mean():.1%})")
    log(f"propension réelle (n_traités/n_éligibles) : {true_propensity:.4f}")

    # 2. Temporal split
    train_dates, valid_dates, test_dates = _compute_split_dates(df)
    train_df, valid_df, test_df = _split(df, train_dates, valid_dates, test_dates)
    log(
        f"découpe : train {len(train_dates)} batches | "
        f"valid {valid_dates[0].date()} | "
        f"test {[d.date() for d in test_dates]}"
    )
    log(f"train {len(train_df):,} | valid {len(valid_df):,} | test {len(test_df):,}")

    # 3. Train on train+valid (early stopping on valid)
    log("entraînement T-learner...")
    df_trainval = pd.concat([train_df, valid_df], ignore_index=True)
    model_t, model_c = M.fit_tlearner(df_trainval, valid_df)
    log(f"model_T : {model_t.best_iteration_} itérations | model_C : {model_c.best_iteration_} itérations")

    # 4. Evaluate on test
    metrics = M.evaluate(model_t, model_c, test_df)
    baselines = M.evaluate_baselines(test_df)
    log(
        f"test : AUUC {metrics['auuc']:.4f} vs random {baselines['random_auuc']:.4f} | "
        f"ATE brut {metrics['ate_raw']:.3f}"
    )

    # 5. Save model
    trained_until = max(train_dates + valid_dates)
    saved = {
        "model_t": model_t,
        "model_c": model_c,
        "features": FEATURES,
        "version": version,
        "trained_until": str(trained_until.date()),
    }
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.MODELS_DIR / f"{version}.joblib"
    joblib.dump(saved, model_path)
    log(f"modèle sauvegardé : {model_path}")

    # 6. Score eligible clients for the next campaign
    log("scoring des candidats pour la prochaine campagne...")
    candidates_df = build_candidate_features()
    if not candidates_df.empty:
        uplift = M.predict_uplift(model_t, model_c, candidates_df)
        candidates_df["uplift_score"] = uplift
        p_t = model_t.predict_proba(candidates_df[FEATURES])[:, 1]
        p_c = model_c.predict_proba(candidates_df[FEATURES])[:, 1]
        candidates_df["p_treated"] = p_t
        candidates_df["p_control"] = p_c
        candidates_df = candidates_df.sort_values("uplift_score", ascending=False)
        log(
            f"{len(candidates_df):,} clients éligibles scorés | "
            f"uplift médian {float(np.median(uplift)):.3f} | "
            f"top 140 uplift moyen {candidates_df['uplift_score'].head(140).mean():.3f}"
        )
    else:
        log("aucun client éligible trouvé")

    # 7. Figures
    fracs, qini_vals, auuc = M.qini_curve(
        M.predict_uplift(model_t, model_c, test_df[FEATURES]),
        test_df["treatment"].to_numpy(),
        test_df["outcome"].to_numpy(),
    )
    fig_qini = plots.qini_chart(fracs, qini_vals, metrics["auuc"])
    if not candidates_df.empty:
        fig_dist = plots.uplift_distribution(candidates_df["uplift_score"].to_numpy())
    else:
        fig_dist = ""
    log(f"figures : {fig_qini}, {fig_dist}")

    # 8. Rapport
    report = {
        "version": version,
        "trained_until": str(trained_until.date()),
        "split": {
            "train_batches": len(train_dates),
            "valid_batch": str(valid_dates[0].date()),
            "test_batches": [str(d.date()) for d in test_dates],
            "n_train": len(train_df),
            "n_valid": len(valid_df),
            "n_test": len(test_df),
        },
        "metrics": metrics,
        "baselines": baselines,
        "candidates": {
            "n_eligible": len(candidates_df),
            "top_140_mean_uplift": round(float(candidates_df["uplift_score"].head(140).mean()), 4)
            if len(candidates_df) >= 140 else None,
        },
        "figures": {"qini_chart": fig_qini, "uplift_distribution": fig_dist},
        "note": (
            "Synthetic data. The raw ATE (+0.22) is biased by selection; "
            "AUUC measures the marginal gain of model targeting over random."
        ),
    }

    if not args.dry_run:
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        log(f"rapport : {REPORT_FILE}")

        if not candidates_df.empty:
            config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
            candidates_df[["client_id", "uplift_score", "p_treated", "p_control",
                            "recency_days"]].to_csv(CANDIDATES_FILE, index=False)
            log(f"candidats : {CANDIDATES_FILE}")
    else:
        log("--dry-run : rapport non écrit")


if __name__ == "__main__":
    main()
