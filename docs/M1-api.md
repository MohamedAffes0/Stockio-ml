# M1 : référence de l'API

L'API sert les suggestions produit à la demande. Documentation interactive : `http://localhost:8000/docs`.

Modèle et évaluation : [M1-suggestions.md](M1-suggestions.md) · Commandes : [M1-commandes.md](M1-commandes.md)

---

## 1. Lancer l'API

```fish
uv run uvicorn stockio.api.main:app --port 8000
```

Attendre « Application startup complete » (quelques secondes : chargement du modèle et calcul de l'état de tous les clients).

Avec la base :
```fish
env DATABASE_URL=postgresql://medaffes:MOT_DE_PASSE@localhost:5432/stockio \
  uv run uvicorn stockio.api.main:app --port 8000
```

| Variable / option | Effet |
|---|---|
| `DATABASE_URL` | Connexion PostgreSQL (ne jamais écrire dans le dépôt) |
| `STOCKIO_MODEL=models/recommendations-essai1.joblib` | Choisir un modèle précis |
| `STOCKIO_REFRESH_SECONDS=3600` | Relire la base toutes les heures |
| `STOCKIO_RETRAIN_SECONDS=604800` | Réentraîner M2 automatiquement (ex. 604800 = hebdomadaire) |
| `--host 0.0.0.0` | Accepter les connexions extérieures |
| `--reload` | Redémarrer au changement de code (dev) |

## 2. Routes

| Route | Rôle |
|---|---|
| `POST /recommendations` | Suggestions pour la page client |
| `POST /recommendations/cart` | Produits qui complètent le panier |
| `GET /health` | Version du modèle M1, fin des données, date de prédiction |
| `POST /reload` | Relit la base (achats, stock, promotions) sans réentraîner M1 |
| `POST /forecast/refresh` | Regénère les prévisions M2 sans réentraîner (~1 s) — bouton admin |
| `POST /forecast/retrain` | Réentraîne le modèle M2 (~1–2 min) — normalement via scheduler |
| `GET /forecast/status` | État du job M2 : en cours, modèle actif, dernière date prévue |

## 3. `POST /recommendations`

Tous les champs sont facultatifs.

| Champ | Type | Rôle |
|---|---|---|
| `client_id` | entier | Client connu : historique lu en base. Inconnu → nouveau client. |
| `sex` | `F` ou `M` | Profil |
| `age` | 10–110 | Profil |
| `occupation` | `etudiant`, `employe`, `fonctionnaire`, `independant`, `ouvrier`, `sans_emploi`, `retraite`, `autre` | Profil |
| `education` | `primaire`, `secondaire`, `baccalaureat`, `licence`, `master`, `doctorat` | Profil |
| `income` | `faible`, `moyen`, `eleve` | Profil |
| `household_size` | 1–15 | Profil |
| `governorate` | un des 24 gouvernorats tunisiens | Profil |
| `interests` | liste d'ids de catégories (1–12) | Profil |
| `cart_product_ids` | liste d'ids de produits | Panier en cours — exclu des suggestions |
| `exclude_product_ids` | liste d'ids de produits | Autres produits à ne jamais suggérer |
| `k` | 1–50 (défaut : 20) | Nombre de suggestions |

Valeur invalide → **422** (sexe inconnu, gouvernorat inexistant, catégorie inconnue…).

Le panier enregistré en base est **toujours lu en direct** pour un client connu : un produit ajouté au panier disparaît aussitôt des suggestions, sans `/reload`.

### Réponse

```json
{
  "mode": "history",
  "client_id": 45,
  "model_version": "recommendations-20261001",
  "predicted_for": "2026-10-01",
  "items": [
    {
      "rank": 1,
      "product_id": 102,
      "name": "...",
      "category": "boissons",
      "description": "...",
      "image_url": "https://...",
      "unit_price": 1.3,
      "score": 0.21,
      "already_bought": true
    }
  ]
}
```

| Champ | Sens |
|---|---|
| `mode` | `history` (client connu avec achats), `profile` (profil fourni ou client consentant sans achat), `anonymous` (rien) |
| `score` | Classement seulement, **pas une probabilité calibrée** |
| `already_bought` | Permet d'afficher « vos habituels » / « à découvrir » |

## 4. `POST /recommendations/cart`

Mêmes paramètres. `cart_product_ids` est le panier ; pour un client connu, le panier enregistré en base est ajouté. Un `k` de 6–10 convient pour un bandeau « complétez votre panier ».

```json
{
  "mode": "history",
  "client_id": 45,
  "model_version": "recommendations-20261001",
  "predicted_for": "2026-10-01",
  "cart_product_ids": [1, 19],
  "items": [
    {
      "rank": 1,
      "product_id": 13,
      "name": "Harissa Carthage Select 1 kg",
      "category": "alimentaire",
      "description": "...",
      "image_url": "...",
      "unit_price": 3.2,
      "score": 0.31,
      "already_bought": false,
      "related_to_product_id": 1
    }
  ]
}
```

- `mode` : comme `/recommendations`, ou `empty_cart` si le panier est vide → `items` vide (à l'interface de masquer le bandeau).
- `cart_product_ids` : panier effectivement utilisé (requête + base).
- `related_to_product_id` : produit du panier le plus lié à la suggestion (nul si similarité < 0,015). Afficher « souvent acheté avec … » seulement quand ce champ est renseigné.

## 5. Différences entre les deux routes

| | `/recommendations` | `/recommendations/cart` |
|---|---|---|
| Rôle | Page client, blocs « Pour vous » | Page panier uniquement |
| Effet du panier sur le classement | Aucun (exclu seulement) | Oriente la liste vers les co-achats |
| Places découverte | 6 (produits jamais achetés) | Non — triée par score |
| Champs propres | `already_bought` | + `related_to_product_id`, `cart_product_ids` |

## 6. Fonctionnement interne

- **Au démarrage** : chargement du modèle le plus récent de `models/`, calcul de l'état de tous les clients (quelques secondes).
- **À chaque requête** (~10 ms) : client virtuel rempli, ~190 candidats générés et notés, liste construite.
- **Verrou** : une requête à la fois dans la ligne de calcul partagée (un test vérifie qu'une requête n'influence pas la suivante).
- **`/reload`** : reconstruit l'état dans le fond puis le remplace d'un coup — les requêtes ne sont pas bloquées. Ne réentraîne pas.

## 7. Exemples d'appels

### M1 — suggestions

```bash
# état du service
curl -s localhost:8000/health | python3 -m json.tool

# client connu
curl -s -X POST localhost:8000/recommendations \
  -H 'content-type: application/json' -d '{"client_id": 45}' | python3 -m json.tool

# nouveau client avec profil (consentement requis côté back-end)
curl -s -X POST localhost:8000/recommendations \
  -H 'content-type: application/json' \
  -d '{"sex": "F", "age": 28, "governorate": "Tunis", "interests": [5, 6], "k": 10}' \
  | python3 -m json.tool

# visiteur anonyme
curl -s -X POST localhost:8000/recommendations \
  -H 'content-type: application/json' -d '{}' | python3 -m json.tool

# exclure des produits (panier en cours)
curl -s -X POST localhost:8000/recommendations \
  -H 'content-type: application/json' \
  -d '{"client_id": 45, "cart_product_ids": [102, 104, 230], "k": 5}' \
  | python3 -m json.tool

# compléments de panier
curl -s -X POST localhost:8000/recommendations/cart \
  -H 'content-type: application/json' \
  -d '{"client_id": 45, "cart_product_ids": [1, 19], "k": 8}' | python3 -m json.tool

# relire la base M1 sans réentraîner
curl -s -X POST localhost:8000/reload | python3 -m json.tool
```

### M2 — prévisions (depuis le back-end ou le dashboard admin)

```bash
# état du job M2 (running, modèle actif, dernière date prévue)
curl -s localhost:8000/forecast/status | python3 -m json.tool

# bouton "Actualiser les prévisions" (~1 s, sans réentraîner)
curl -s -X POST localhost:8000/forecast/refresh | python3 -m json.tool

# polling jusqu'à la fin
until [ "$(curl -s localhost:8000/forecast/status | python3 -c \
  'import sys,json; print(json.load(sys.stdin)["running"])')" = "False" ]; do
  echo "en cours..." && sleep 2
done && echo "terminé"

# forcer un réentraînement complet (~2 min, normalement fait par le scheduler)
curl -s -X POST localhost:8000/forecast/retrain | python3 -m json.tool
```

## 8. Dépannage

| Message ou symptôme | Cause | Solution |
|---|---|---|
| `Aucun modèle dans models/` | Modèle non entraîné | Entraîner ([M1-commandes.md](M1-commandes.md), section 3) |
| `Le modèle a été entraîné avec d'autres variables` | Code des variables changé | Réentraîner |
| Réponse **422** | Valeur invalide | Voir les valeurs acceptées, section 3 ci-dessus |
| `Address already in use` | Port 8000 occupé | `--port 8001` ou arrêter l'ancien serveur |
| Les suggestions ne changent pas après un achat | Base non relue | `POST /reload` |
| L'API répond mais lit les CSV alors que vous voulez la base | `DATABASE_URL` absente | `echo $DATABASE_URL` ; voir [dataset.md](dataset.md) section 3.4 |
