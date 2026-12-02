# ML Stockio

<p align="center">
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset="./docs/images/logo-dark.svg">
        <source media="(prefers-color-scheme: light)" srcset="./docs/images/logo-light.svg">
        <img src="./docs/images/logo-light.svg" width=450px>
    </picture>
</p>

<p align="center">
    <img src="https://img.shields.io/badge/Service-Python-3776AB?logo=python&logoColor=white">
    <img src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white">
    <img src="https://img.shields.io/badge/ML-LightGBM-9ACD32">
    <img src="https://img.shields.io/badge/Database-PostgreSQL-blue?logo=postgresql&logoColor=white">
    <img src="https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white">
</p>


Service d'apprentissage automatique de Stockio (e-commerce et gestion de stock pour la Tunisie), écrit en Python avec **FastAPI**, **LightGBM** et **scikit-learn**.

Il fournit au back-end (dépôt `Stockio-backend`) les suggestions de produits, les prévisions de demande, les alertes de stock, le risque de retard de livraison et le ciblage des coupons. Les données viennent du **dataset CSV** (`data/raw/`) ou de la **base PostgreSQL**.

## Modèles

| Modèle | Rôle | Documentation |
|---|---|---|
| M1 | Suggestions de produits pour la page client et le panier | [M1-suggestions.md](docs/M1-suggestions.md) · [commandes](docs/M1-commandes.md) |
| M2 | Prévision de la demande (admin) | [M2-prevision.md](docs/M2-prevision.md) · [commandes](docs/M2-commandes.md) |
| M3 | Alertes de rupture et de surstock (admin) | [M3-alertes.md](docs/M3-alertes.md) · [commandes](docs/M3-commandes.md) |
| M4 | Risque de retard de livraison | [M4-retard.md](docs/M4-retard.md) · [commandes](docs/M4-commandes.md) |
| M5 | Ciblage des coupons par modèle d'uplift | [M5-coupons.md](docs/M5-coupons.md) · [commandes](docs/M5-commandes.md) |

## Documentation

| Fichier | Contenu |
|---|---|
| [Référence de l'API](docs/api.md) | lancement, variables, routes et exemples |
| [Données](docs/dataset.md) | dataset CSV ou base PostgreSQL |
| [Génération des données](db/EFFETS.md) | effets injectés dans le jeu de données synthétique |

## Démarrage

**En local** (Python 3.13 et [uv](https://docs.astral.sh/uv/)) :

```bash
uv sync
uv run uvicorn stockio.api.main:app --port 8000      # dataset CSV
DATABASE_URL=postgresql://user:MOT_DE_PASSE@localhost:5432/stockio \
  uv run uvicorn stockio.api.main:app --port 8000    # base PostgreSQL
```

Documentation interactive sur `http://localhost:8000/docs`. Les modèles se trouvent dans `models/` ; leur entraînement est décrit dans les fichiers `M*-commandes.md`.

**Avec Docker** : le `docker-compose.yml` du dossier parent (qui contient `Stockio-backend`, `Stockio-frontend` et `Stockio-ml`) lance le service avec le back-end et PostgreSQL. Le service n'est pas exposé, car l'API n'a pas d'authentification : seul le back-end l'atteint sur `http://ml:8000`. Les modèles sont montés en lecture seule, il faut donc les entraîner avant de démarrer.

## Structure

```
Stockio-ml/
├── stockio/
│   ├── api/        routes FastAPI
│   ├── features/   variables des modèles
│   ├── models/     entraînement et prédiction
│   ├── jobs/       tâches : prévisions, alertes, coupons
│   └── plots/      graphiques des rapports
├── db/             schéma, import et génération des données
├── data/           dataset CSV
├── models/         modèles entraînés (.joblib)
├── reports/        métriques et figures
├── tests/          tests pytest
└── docs/           documentation
```

## Tests

```bash
uv run pytest
```
