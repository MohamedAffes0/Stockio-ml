# M1 : commandes pour préparer, entraîner et lancer

Depuis la racine du projet (`~/Desktop/Stockio`). Syntaxe fish ; sous bash : `export NOM=valeur`.

Modèle : [M1-suggestions.md](M1-suggestions.md) · API : [M1-api.md](M1-api.md) · PostgreSQL : [dataset.md](dataset.md)

## Résumé : le chemin le plus court

```fish
uv sync                                                    # 1. installer
uv run python -m stockio.jobs.recommendations              # 2. entraîner (~2 min)
uv run uvicorn stockio.api.main:app --port 8000            # 3. lancer l'API
curl -s localhost:8000/health                              # 4. vérifier
```

Avec `data/raw/` présent (sans base PostgreSQL), ces quatre commandes suffisent.

---

## 1. Prérequis

| Outil | Version |
|---|---|
| Python | 3.13+ |
| [uv](https://docs.astral.sh/uv/) | récent |
| PostgreSQL | 13+ — facultatif, voir [dataset.md](dataset.md) |

```fish
uv sync          # crée .venv/ et installe les dépendances
uv run pytest    # vérifier (tous les tests doivent passer, ≈ 3 s)
```

## 2. Données

- **Dataset CSV** (`data/raw/`) : par défaut, aucune config nécessaire.
- **Base PostgreSQL** : voir [dataset.md](dataset.md).

## 3. Entraîner le modèle

```fish
uv run python -m stockio.jobs.recommendations
```

Durée : environ 2 minutes. Journal attendu :

```
[    0s] 8,000 clients, 755 produits, 217,911 achats | version recommendations-20261001
...
[   57s] TEST (2026-09-01) : rappel@20 0.274 vs 0.234 (Rachat de l'historique) | ndcg@10 0.161 vs 0.121
...
[  100s] rapport : reports/recommendations_metrics.json
```

| Option | Effet |
|---|---|
| `--model-version NOM` | Nom de la version et du fichier `.joblib` |

Fichiers produits :

| Fichier | Contenu |
|---|---|
| `models/recommendations-AAAAMMJJ.joblib` | Modèle, variables, version, `trained_until` |
| `reports/recommendations_metrics.json` | Toutes les métriques |
| `reports/figures/recommendations_*.png` | 3 figures |

L'entraînement n'écrit rien dans la base (lecture seule, même avec `DATABASE_URL`).

Vérifier rapidement :
```fish
python3 -c "import json; m=json.load(open('reports/recommendations_metrics.json')); print(m['model_version'], m['objective']); print(m['improvement_vs_best_baseline'])"
```
Le gain sur `recall@20`, `ndcg@10` et `map@12` doit être positif.

## 4. Lancer l'API

Voir [M1-api.md](M1-api.md) pour les détails complets (routes, paramètres, exemples, variables d'environnement).

```fish
uv run uvicorn stockio.api.main:app --port 8000
```

## 5. Quand faire quoi

| Situation | Action |
|---|---|
| Nouveaux achats, stock ou promotions | `curl -X POST localhost:8000/reload` |
| Performances en baisse ou plusieurs mois passés | Réentraîner (section 3) **puis redémarrer l'API** |
| Dataset ou schéma changés | Si PostgreSQL : recréer la base ([dataset.md](dataset.md)) ; réentraîner |
| Réglage du modèle changé (`PARAMS`, `K_SOURCES`, `HORIZON`…) | Réentraîner et redémarrer l'API |

`/reload` **ne réentraîne pas** : il relit seulement la base. Pour un nouveau modèle, redémarrer l'API (elle prend le fichier `recommendations-*.joblib` le plus récent).

Exemple cron (1er du mois à 3 h) :
```cron
0 3 1 * *  cd /chemin/vers/Stockio && DATABASE_URL=... uv run python -m stockio.jobs.recommendations >> logs/train.log 2>&1
```

## 6. Tests

```fish
uv run pytest                       # tous les tests (≈ 3 s)
uv run pytest tests/test_api.py -v  # API seulement, en détail
uv run pytest -k future             # par mot-clé
```
Les tests nécessitent `data/raw/` et un modèle dans `models/`.

## 7. Dépannage

Problèmes PostgreSQL → [dataset.md](dataset.md). Problèmes API → [M1-api.md](M1-api.md).

| Message ou symptôme | Cause | Solution |
|---|---|---|
| `Aucun modèle dans models/` | Modèle non entraîné | Section 3 |
| `Le modèle a été entraîné avec d'autres variables` | Code des variables changé | Réentraîner |
| `data/raw/orders.csv introuvable` | Dataset absent | Placer les CSV ou définir `DATABASE_URL` ([dataset.md](dataset.md)) |
