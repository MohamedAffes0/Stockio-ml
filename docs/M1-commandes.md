# M1 : commandes pour préparer, entraîner et lancer

Toutes les commandes se lancent **depuis la racine du projet** (`~/Desktop/Stockio`). Elles sont écrites pour `fish` ; sous `bash`, remplacez `set -x NOM valeur` par `export NOM=valeur`.

Explications du modèle : [`M1-suggestions.md`](M1-suggestions.md).

## Résumé : le chemin le plus court

```fish
uv sync                                                    # 1. installer
uv run python -m stockio.jobs.recommendations              # 2. entraîner (~2 min, lit les CSV de data/raw/)
uv run uvicorn stockio.api.main:app --port 8000            # 3. lancer l'API
curl -s localhost:8000/health                              # 4. vérifier
```

Avec le dataset dans `data/raw/` (sans base PostgreSQL), ces quatre commandes suffisent. Les sections suivantes détaillent chaque étape.

---

## 1. Prérequis

| Outil | Version | Pour quoi |
|---|---|---|
| Python | 3.13 ou plus | Le code |
| [uv](https://docs.astral.sh/uv/) | récent | Gérer l'environnement et les dépendances |
| PostgreSQL | 13 ou plus | **Facultatif** : seulement pour lire les données dans une base |

Installer les dépendances (crée `.venv/` et lit `pyproject.toml`) :

```fish
uv sync
```

Vérifier que tout fonctionne :

```fish
uv run pytest
```
Attendu : tous les tests passent (une quinzaine, ≈ 3 secondes).

## 2. Préparer les données

Le modèle lit ses données de l'une de ces deux sources :

| Source | Quand | Comment |
|---|---|---|
| **Le dataset** (fichiers CSV) | Par défaut, pour travailler sans serveur | Les CSV sont dans `data/raw/`, un fichier par table |
| **La base PostgreSQL** | Quand les données vivent dans la base partagée avec le back-end | Définir `DATABASE_URL` (section 3) |

### 2.1 Le dataset
`data/raw/` doit contenir un fichier par table :
`categories`, `users`, `clients`, `client_interests`, `carriers`, `products`, `promotions`, `coupons`, `orders`, `order_items`, `transactions`, `deliveries`, `reviews`, `carts`, `cart_items` et `calendar_days` (tous en `.csv`).

Vérification rapide :
```fish
ls data/raw/*.csv
```
Le dossier `data/raw/ground_truth/`, s'il existe, n'est jamais lu par le modèle.

### 2.2 Mode CSV ou mode PostgreSQL
- **Sans** variable `DATABASE_URL` : le code lit `data/raw/*.csv`. C'est le mode par défaut, suffisant pour entraîner.
- **Avec** `DATABASE_URL` : le code lit les tables de PostgreSQL. À utiliser quand les données vivent dans la base partagée avec le back-end.

Les deux modes donnent les mêmes résultats si la base contient les mêmes données que le dataset.

## 3. (Facultatif) Préparer PostgreSQL

### 3.1 Créer le rôle et la base
Une seule fois, en administrateur :

```fish
sudo -u postgres psql
```
Puis dans `psql` :
```sql
CREATE ROLE medaffes WITH LOGIN CREATEDB PASSWORD 'choisissez-un-mot-de-passe';
CREATE DATABASE stockio OWNER medaffes;
\q
```
Si le rôle existe déjà : `ALTER ROLE medaffes WITH LOGIN PASSWORD '...';`.

> Ne mettez jamais ce mot de passe dans un fichier du dépôt ni dans un message de commit.

### 3.2 Créer les tables et importer le dataset
Les fichiers `schema.sql` (les tables) et `import.sql` (le chargement des CSV) sont dans le dossier local `db/`. Avec **votre** utilisateur (pas `postgres`) pour que ce soit lui le propriétaire des tables :

```fish
psql -d stockio -f db/schema.sql
psql -d stockio -f db/import.sql
```
`import.sql` utilise des chemins relatifs vers `data/raw/` : le lancer depuis la racine du projet. Le schéma doit passer avant l'import.

Vérifier :
```fish
psql -d stockio -c "select (select count(*) from orders) as commandes, (select count(*) from carriers) as carriers, (select count(*) from carts) as paniers"
```
Attendu : environ 90 000 commandes, 40 carriers, 480 paniers.

### 3.3 Recréer la base de zéro (changement de schéma)
Cela **supprime** toutes les données de la base `stockio` :

```fish
sudo -u postgres psql -c 'DROP DATABASE stockio WITH (FORCE);' -c 'CREATE DATABASE stockio OWNER medaffes;'
psql -d stockio -f db/schema.sql
psql -d stockio -f db/import.sql
```

### 3.4 Définir `DATABASE_URL`
La chaîne de connexion vient **uniquement** de cette variable d'environnement (jamais du code).

```fish
# pour la session en cours
set -x DATABASE_URL postgresql://medaffes:MOT_DE_PASSE@localhost:5432/stockio

# ou pour toujours (enregistrée dans votre dossier personnel, hors du dépôt)
set -Ux DATABASE_URL postgresql://medaffes:MOT_DE_PASSE@localhost:5432/stockio

# pour une seule commande
env DATABASE_URL=postgresql://medaffes:MOT_DE_PASSE@localhost:5432/stockio uv run python -m stockio.jobs.recommendations
```

Sans mot de passe dans la variable : mettez-le dans `~/.pgpass` (`chmod 600 ~/.pgpass`, ligne `localhost:5432:stockio:medaffes:MOT_DE_PASSE`) et utilisez `postgresql://medaffes@localhost:5432/stockio`.

Si le mot de passe contient `@ : / # %` ou un espace, encodez-les dans l'URL (`@` devient `%40`).

Retirer la variable (retour au mode CSV) : `set -e DATABASE_URL`.

## 4. Entraîner le modèle

```fish
uv run python -m stockio.jobs.recommendations
```

Durée : environ 2 minutes. Le journal ressemble à ceci :

```
[    0s] 8,000 clients, 755 produits, 217,911 achats | version recommendations-20261001
[    0s] coupures : 49 pour l'entraînement (2024-07-01 -> 2026-06-21), validation 2026-08-01, test 2026-09-01
[   24s] entraînement : 2,414,483 exemples dont 202,573 achats | validation : 358,166
[   39s] binary     validation : ndcg@10 0.171, rappel@20 0.296 (83 arbres)
[   55s] lambdarank validation : ndcg@10 0.171, rappel@20 0.298 (125 arbres)
[   57s] TEST (2026-09-01) : rappel@20 0.274 vs 0.234 (Rachat de l'historique) | ndcg@10 0.161 vs 0.121
[   58s] PANIER (2026-09-01, 7,126 cas, poids 8) : hit@10 0.208 vs 0.186 (sans panier), 0.108 (panier seul), 0.090 (popularité)
[   93s] modèle final : 2,650,472 exemples, 53 coupures
...
[  100s] rapport : reports/recommendations_metrics.json
```

Les avertissements de LightGBM sur `eval_set` sont sans conséquence.

### Option

| Option | Effet |
|---|---|
| `--model-version NOM` | Nom de la version, donc du fichier. Par défaut `recommendations-AAAAMMJJ`, avec la date du lendemain des dernières données. |

```fish
uv run python -m stockio.jobs.recommendations --model-version recommendations-essai1
```

### Ce que l'entraînement produit

| Fichier | Contenu |
|---|---|
| `models/recommendations-AAAAMMJJ.joblib` | Le modèle (LightGBM), la liste des variables, la version, `trained_until` |
| `reports/recommendations_metrics.json` | Toutes les métriques : validation, test, baselines, segments, robustesse, importance des variables, suggestions de panier (poids choisi) |
| `reports/figures/recommendations_comparison.png` | Le modèle contre les baselines |
| `reports/figures/recommendations_segments.png` | Résultats par segment de clients |
| `reports/figures/recommendations_importance.png` | Variables les plus influentes |

**L'entraînement n'écrit rien dans la base** (même avec `DATABASE_URL`, il y fait seulement de la lecture).

Le résultat est reproductible : même données, même graine (42), mêmes chiffres.

### Vérifier le résultat

```fish
python3 -c "import json; m=json.load(open('reports/recommendations_metrics.json')); print(m['model_version'], m['objective']); print(m['improvement_vs_best_baseline'])"
```
Le modèle doit battre la meilleure baseline (rachat de l'historique) : gain positif sur `recall@20`, `ndcg@10` et `map@12`.

## 5. Lancer l'API

```fish
uv run uvicorn stockio.api.main:app --port 8000
```
Attendre « Application startup complete » (quelques secondes : chargement du modèle et calcul de l'état de tous les clients).

| Adresse | Contenu |
|---|---|
| `http://localhost:8000/docs` | Documentation interactive : on peut y tester les appels |
| `http://localhost:8000/health` | État du service |

Avec la base :
```fish
env DATABASE_URL=postgresql://medaffes:MOT_DE_PASSE@localhost:5432/stockio uv run uvicorn stockio.api.main:app --port 8000
```

Autres options :

| Variable ou option | Effet |
|---|---|
| `STOCKIO_MODEL=models/recommendations-essai1.joblib` | Utiliser ce modèle au lieu du plus récent |
| `STOCKIO_REFRESH_SECONDS=3600` | Relire la base toutes les heures |
| `--host 0.0.0.0` | Accepter les connexions d'autres machines (par défaut : seulement locales) |
| `--reload` | Redémarrer à chaque modification du code (développement) |

### Exemples d'appels

```fish
# santé
curl -s localhost:8000/health

# client connu (client 45 : 28 commandes, profil consenti)
curl -s -X POST localhost:8000/recommendations -H 'content-type: application/json' -d '{"client_id": 45}'

# nouveau client avec un profil partiel
curl -s -X POST localhost:8000/recommendations -H 'content-type: application/json' \
  -d '{"sex": "F", "age": 28, "interests": [5, 6], "k": 10}'

# visiteur anonyme
curl -s -X POST localhost:8000/recommendations -H 'content-type: application/json' -d '{}'

# avec le panier en cours (ces produits ne seront pas suggérés)
curl -s -X POST localhost:8000/recommendations -H 'content-type: application/json' \
  -d '{"client_id": 45, "cart_product_ids": [102, 104, 230]}'

# produits qui complètent le panier (le panier enregistré en base d'un client connu est ajouté)
curl -s -X POST localhost:8000/recommendations/cart -H 'content-type: application/json' \
  -d '{"cart_product_ids": [1], "k": 8}'
curl -s -X POST localhost:8000/recommendations/cart -H 'content-type: application/json' \
  -d '{"client_id": 45, "cart_product_ids": [1, 19], "k": 8}'

# relire la base sans réentraîner
curl -s -X POST localhost:8000/reload
```

Pour une sortie lisible, ajoutez `| python3 -m json.tool`. Les paramètres acceptés sont décrits dans `M1-suggestions.md`, section 10.

## 6. Quand faire quoi

| Situation | Commande |
|---|---|
| De nouveaux achats, du stock ou des promotions sont arrivés | `curl -X POST localhost:8000/reload` (souvent, par exemple chaque heure) |
| Les performances baissent, ou une période de plusieurs mois a passé | Réentraîner (section 4) **puis redémarrer l'API** |
| Le dataset ou le schéma ont changé | Si vous utilisez PostgreSQL, recréer la base (3.3) ; puis réentraîner |
| Un réglage du modèle a changé (`PARAMS`, `K_SOURCES`, `HORIZON`…) | Réentraîner et redémarrer l'API |

`/reload` **ne réentraîne pas** : le modèle reste celui chargé au démarrage. Pour utiliser un nouveau modèle, il faut redémarrer l'API (elle choisit le fichier `recommendations-*.joblib` le plus récent).

### Planification (exemple cron)
Réentraîner le 1er de chaque mois à 3 h, sans oublier de redémarrer l'API après :

```cron
0 3 1 * *  cd /chemin/vers/Stockio && DATABASE_URL=... uv run python -m stockio.jobs.recommendations >> logs/train.log 2>&1
```
La variable `DATABASE_URL` se place dans l'environnement du service, pas dans le dépôt.

## 7. Tests

```fish
uv run pytest                       # tous les tests (≈ 3 secondes)
uv run pytest tests/test_api.py -v  # seulement l'API, en détail
uv run pytest -k future             # par mot-clé (ici : le test de fuite temporelle)
```
Les tests ont besoin du dataset (`data/raw/`) et d'un modèle dans `models/`. Sinon, ils sont ignorés avec un message.

## 8. Dépannage

| Message ou symptôme | Cause probable | Solution |
|---|---|---|
| `Aucun modèle dans models/` au démarrage de l'API | Le modèle n'a pas été entraîné | Section 4 |
| `Le modèle a été entraîné avec d'autres variables` | Le code des variables a changé depuis l'entraînement | Réentraîner |
| `data/raw/orders.csv introuvable` | Le dataset est absent | Placer les CSV dans `data/raw/` (section 2.1) ou définir `DATABASE_URL` (section 3.4) |
| `password authentication failed for user "medaffes"` | Mot de passe du rôle absent ou différent | `ALTER ROLE medaffes WITH LOGIN PASSWORD '...';` (section 3.1) |
| `permission denied for table ...` pendant l'import | Les tables appartiennent à un autre rôle (créées avec `postgres`) | Recréer la base (3.3) puis rejouer schéma et import avec votre utilisateur |
| `relation "carriers" does not exist` ou `column "carrier_id" ... does not exist` | Base créée avec un ancien schéma | Recréer la base (3.3) |
| `database "stockio" is being accessed by other users` | Des connexions sont ouvertes | `DROP DATABASE stockio WITH (FORCE)` ou fermer l'outil connecté |
| L'API répond mais lit les CSV alors que vous voulez la base | `DATABASE_URL` absente de **ce** terminal | `echo $DATABASE_URL`, puis la définir (3.4) |
| `Table introuvable dans la base : ...` | Schéma non chargé | `psql -d stockio -f db/schema.sql` |
| Réponse **422** de l'API | Valeur refusée (sexe, gouvernorat, catégorie inconnue…) | Voir les valeurs acceptées dans `M1-suggestions.md`, section 10 |
| `Address already in use` au lancement | Le port 8000 est occupé | `--port 8001`, ou arrêter l'ancien serveur |
| Les suggestions ne changent pas après un achat | L'API n'a pas relu la base | `POST /reload` |
