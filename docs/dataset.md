# Données : dataset CSV ou base PostgreSQL

Les modèles lisent leurs données depuis le **dataset CSV** (`data/raw/`) ou la **base PostgreSQL**, selon la présence de la variable `DATABASE_URL`. La base est gérée par le back-end ; ce document couvre uniquement l'accès côté Python.

---

## 1. Les deux modes

| Mode | Quand | Activation |
|---|---|---|
| **Dataset CSV** | Par défaut, sans serveur | Aucune variable à définir |
| **Base PostgreSQL** | Données partagées avec le back-end | Définir `DATABASE_URL` |

Les deux modes donnent les mêmes résultats si la base contient les mêmes données que le dataset.

## 2. Dataset CSV

`data/raw/` doit contenir un fichier par table : `categories`, `users`, `clients`, `client_interests`, `carriers`, `products`, `promotions`, `coupons`, `orders`, `order_items`, `transactions`, `deliveries`, `reviews`, `carts`, `cart_items` et `calendar_days` (tous en `.csv`).

```fish
ls data/raw/*.csv    # vérification rapide
```

Le dossier `data/raw/ground_truth/` n'est jamais lu par les modèles.

## 3. Définir DATABASE_URL

La chaîne de connexion vient **uniquement** de cette variable d'environnement — ne jamais l'écrire dans le dépôt.

```fish
# session en cours
set -x DATABASE_URL postgresql://medaffes:MOT_DE_PASSE@localhost:5432/stockio

# permanent (enregistré dans votre dossier personnel, hors du dépôt)
set -Ux DATABASE_URL postgresql://medaffes:MOT_DE_PASSE@localhost:5432/stockio

# pour une seule commande
env DATABASE_URL=postgresql://medaffes:MOT_DE_PASSE@localhost:5432/stockio \
  uv run python -m stockio.jobs.recommendations
```

Sans mot de passe dans la variable : `~/.pgpass` (`chmod 600`, ligne `localhost:5432:stockio:medaffes:MOT_DE_PASSE`) et URL `postgresql://medaffes@localhost:5432/stockio`.

Si le mot de passe contient `@ : / # %` ou un espace, encodez-les (`@` → `%40`).

Retour au mode CSV : `set -e DATABASE_URL`.

## 4. Dépannage

| Message | Cause | Solution |
|---|---|---|
| `data/raw/orders.csv introuvable` | Dataset absent et `DATABASE_URL` non définie | Placer les CSV dans `data/raw/` ou définir `DATABASE_URL` (section 3) |
| Le modèle lit les CSV alors que vous voulez la base | `DATABASE_URL` absente du terminal | `echo $DATABASE_URL` puis section 3 |
