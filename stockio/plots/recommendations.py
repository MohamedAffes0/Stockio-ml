"""M1 report charts: one idea per figure, title = the conclusion, values written on the bars."""

import matplotlib

matplotlib.use("Agg")  # no display on a server: only write files

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from stockio import config  # noqa: E402
from stockio.features.recommendations import FEATURES  # noqa: E402
from stockio.models.recommendations import BASELINES  # noqa: E402

# Reference palette (blue / orange / gray), validated for readability (color blindness, contrast).
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#a8a7a2"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"

LABELS = {
    "cp_cnt": "Fois déjà acheté", "cp_rec": "Jours depuis le dernier achat", "cp_gap": "Écart habituel entre achats",
    "cp_due": "Rachat attendu (retard / écart)", "cp_co": "Co-achats avec l'historique", "cp_svd": "Préférences latentes (SVD)",
    "cp_cat_cnt": "Achats dans la catégorie", "cp_cat90": "Achats récents dans la catégorie", "cp_cat_rec": "Dernier achat dans la catégorie",
    "cp_cat_share": "Part de la catégorie", "cp_interest": "Catégorie d'intérêt déclaré", "cp_catpop": "Popularité x catégorie préférée",
    "cp_price_gap": "Écart au prix habituel", "cp_sex_match": "Produit adapté au sexe", "cp_age_gap": "Écart d'âge avec les acheteurs",
    "cp_inc_gap": "Écart de revenu avec les acheteurs", "cp_hh_gap": "Écart de foyer avec les acheteurs",
    "p_cat": "Catégorie du produit", "p_logprice": "Prix du produit", "p_price_rel": "Prix dans sa catégorie",
    "p_pop7": "Popularité 7 jours", "p_pop30": "Popularité 30 jours", "p_pop90": "Popularité 90 jours", "p_pop180": "Popularité 6 mois",
    "p_pop_all": "Popularité depuis le début", "p_trend": "Tendance", "p_ly_cnt": "Ventes à la même période l'an dernier",
    "p_ly_lift": "Saisonnalité (l'an dernier)", "p_promo_plan": "Promotion planifiée", "p_promo_now": "Promotion en cours",
    "p_promo_days": "Jours de promotion", "p_female": "Part de femmes parmi les acheteurs", "p_age": "Âge moyen des acheteurs",
    "p_inc": "Revenu moyen des acheteurs", "p_hh": "Foyer moyen des acheteurs", "p_nbuyers": "Nombre d'acheteurs",
    "c_age": "Âge du client", "c_sex": "Sexe du client", "c_inc": "Revenu du client", "c_hh": "Taille du foyer", "c_occ": "Profession",
    "c_edu": "Études", "c_region": "Région", "c_norders": "Commandes passées", "c_rec": "Jours depuis la dernière commande",
    "c_basket": "Taille du panier", "c_tenure": "Ancienneté du client", "c_logp": "Prix moyen habituel",
    "k_month": "Mois", "k_ram": "Ramadan", "k_eid_days": "Jours avant l'Aïd", "k_eid": "Aïd", "k_school": "Rentrée scolaire",
    "k_summer": "Été", "k_sales": "Soldes", "k_bf": "Black Friday",
}
SEGMENT_ORDER = ["nouveaux clients (0 commande)", "1 à 2 commandes", "3 commandes ou plus",
                    "produits déjà achetés", "produits nouveaux pour le client"]

def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlelocation": "left",
        "axes.titleweight": "bold", "axes.titlesize": 13,
    })

def _save(fig, name: str) -> str:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)

def _label(ax, bars, fmt: str = "{:.2f}") -> None:
    for b in bars:
        ax.annotate(fmt.format(b.get_width()), (b.get_width(), b.get_y() + b.get_height() / 2), xytext=(4, 0),
                    textcoords="offset points", va="center", color=INK2, fontsize=10)

def comparison(test: dict) -> str:
    """Compare the model with each baseline on three metrics."""
    _style()
    names = {**BASELINES, "model": "Modèle"}
    metrics = [("recall@20", "Rappel@20"), ("ndcg@10", "NDCG@10"), ("map@12", "MAP@12")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, (key, title) in zip(axes, metrics):
        vals = pd.Series({names[m]: d["tous"][key] for m, d in test["methods"].items()}).sort_values()
        colors = [BLUE if n == "Modèle" else GREY for n in vals.index]
        bars = ax.barh(vals.index, vals.values, color=colors, height=0.65)
        _label(ax, bars)
        ax.set_xlim(0, vals.max() * 1.22)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=11)
    m, best = test["methods"]["model"]["tous"]["recall@20"], max(v["tous"]["recall@20"] for k, v in test["methods"].items() if k != "model")
    fig.suptitle(f"Le modèle retrouve {m:.0%} des achats du mois (rappel@20), contre {best:.0%} pour la meilleure baseline",
                    x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _save(fig, "recommendations_comparison.png")

def segments(test: dict) -> str:
    """Compare the model's recall@20 with the best baseline for each segment."""
    _style()
    methods = test["methods"]
    segs = [s for s in SEGMENT_ORDER if methods["model"].get(s)]
    best = {s: max((k for k in methods if k != "model"), key=lambda k: methods[k][s]["recall@20"]) for s in segs}
    base_v = [methods[best[s]][s]["recall@20"] for s in segs]
    model_v = [methods["model"][s]["recall@20"] for s in segs]
    y = np.arange(len(segs))[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    b1 = ax.barh(y + 0.19, base_v, 0.36, color=GREY, label="Meilleure baseline du segment")
    b2 = ax.barh(y - 0.19, model_v, 0.36, color=BLUE, label="Modèle")
    for bar, s in zip(b1, segs):
        ax.annotate(f"{bar.get_width():.2f}  ({BASELINES[best[s]].lower()})", (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center", color=INK2, fontsize=9.5)
    _label(ax, b2)
    ax.set_yticks(y, [f"{s}  (n={methods['model'][s]['n_clients']:,})".replace(",", " ") for s in segs])
    ax.set_xlim(0, 1.15); ax.grid(axis="y", visible=False)
    lost = [s for s, m, b in zip(segs, model_v, base_v) if m < b]
    ax.set_title("Le modèle fait mieux dans tous les segments" if not lost else
                    f"Le modèle gagne dans {len(segs) - len(lost)} segments sur {len(segs)} ; point faible : {', '.join(lost)}")
    ax.legend(frameon=False, loc="lower right")
    return _save(fig, "recommendations_segments.png")

def importance(model) -> str:
    _style()
    gain = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
    top = (gain / gain.sum()).sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    bars = ax.barh([LABELS.get(f, f) for f in top.index], top.values, color=BLUE, height=0.65)
    _label(ax, bars, "{:.0%}")
    ax.set_xlim(0, top.max() * 1.18); ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title("Ce qui pèse le plus dans le classement des produits")
    return _save(fig, "recommendations_importance.png")
