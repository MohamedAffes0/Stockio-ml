"""M2 report chart: total forecast vs actual sales, one test origin; title = the conclusion."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from stockio import config  # noqa: E402

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#a8a7a2"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"

def total_forecast(frame, data, levels: dict, base: str) -> str:
    """Units per day, all products: actual vs forecast for the last test origin (whole horizon)."""
    origin = frame["origin"].max()
    d = frame[frame["origin"] == origin].groupby("day")[["y", "model"]].sum()
    dates = [data.date(x) for x in d.index]
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(dates, d["y"], color=GREY, lw=2)
    ax.plot(dates, d["model"], color=BLUE, lw=2)
    ax.text(dates[-1], d["y"].iloc[-1], " réel", color=INK2, va="center")
    ax.text(dates[-1], d["model"].iloc[-1], " prévision", color=BLUE, va="center")
    w = {k: v["model"]["wape"] for k, v in levels.items()}
    ax.set_title(f"Erreur sur {data.horizon} jours : {w['magasin']:.1%} pour le magasin, {w['categorie']:.1%} par catégorie, "
                    f"{w['produit']:.0%} par produit", loc="left", color=INK, fontsize=10)
    ax.set_ylabel("unités vendues par jour (tous produits)", color=INK2)
    ax.grid(axis="y", color=GRID)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.margins(x=0.12)
    fig.autofmt_xdate()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / "demand_forecast.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return str(path)
