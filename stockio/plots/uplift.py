"""M5 — Figures pour le modèle d'uplift de ciblage des coupons."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from stockio import config  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#27ae60", "#a8a7a2"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"


def _save(fig, name: str) -> str:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return str(path)


def qini_chart(
    fractions: np.ndarray,
    qini_values: np.ndarray,
    auuc: float,
) -> str:
    """Courbe Qini vs ciblage aléatoire (baseline linéaire)."""
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    # Baseline aléatoire : ligne droite de (0, 0) à (1, qini_max)
    q_max = float(qini_values[-1])
    ax.plot([0, 1], [0, q_max], color=GREY, lw=1.5, ls="--", label="ciblage aléatoire")
    ax.plot(fractions, qini_values, color=BLUE, lw=2, label=f"modèle uplift (AUUC={auuc:.4f})")

    # Zone de gain
    fracs_line = np.array([0.0, 1.0])
    random_at_fracs = np.interp(fractions, fracs_line, [0, q_max])
    ax.fill_between(fractions, random_at_fracs, qini_values,
                    where=(qini_values >= random_at_fracs),
                    alpha=0.12, color=BLUE, label="gain vs aléatoire")

    ax.set_title(
        f"Le modèle d'uplift améliore le ciblage (AUUC = {auuc:.4f})",
        loc="left", color=INK, fontsize=10,
    )
    ax.set_xlabel("fraction de la population ciblée", color=INK2)
    ax.set_ylabel("gain cumulé (Qini)", color=INK2)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", color=GRID)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    return _save(fig, "uplift_qini.png")


def uplift_distribution(uplift_scores: np.ndarray, threshold: float = 0.0) -> str:
    """Distribution des scores d'uplift pour les clients éligibles."""
    fig, ax = plt.subplots(figsize=(7, 4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    n_pos = int((uplift_scores > threshold).sum())
    n_total = len(uplift_scores)

    ax.hist(uplift_scores, bins=40, color=BLUE, alpha=0.75, edgecolor="none")
    ax.axvline(threshold, color=ORANGE, lw=1.5, ls="--", label=f"seuil uplift > {threshold}")

    ax.set_title(
        f"{n_pos}/{n_total} clients avec uplift > {threshold} ({n_pos/max(n_total,1):.0%})",
        loc="left", color=INK, fontsize=10,
    )
    ax.set_xlabel("score d'uplift prédit", color=INK2)
    ax.set_ylabel("nombre de clients", color=INK2)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", color=GRID)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    return _save(fig, "uplift_distribution.png")
