# Référence de l'API Stockio

Documentation interactive : `http://localhost:8000/docs`

Modèles : [M1-suggestions.md](M1-suggestions.md) · [M2-prevision.md](M2-prevision.md) · [M3-alertes.md](M3-alertes.md) · [M4-retard.md](M4-retard.md)

---

## 1. Lancer l'API

```bash
uv run uvicorn stockio.api.main:app --port 8000
```

Attendre « Application startup complete » (quelques secondes : chargement du modèle et calcul de l'état de tous les clients).

Avec la base :
```bash
DATABASE_URL=postgresql://user:MOT_DE_PASSE@localhost:5432/stockio \
  uv run uvicorn stockio.api.main:app --port 8000
```

| Variable / option | Effet |
|---|---|
| `DATABASE_URL` | Connexion PostgreSQL (ne jamais écrire dans le dépôt) |
| `STOCKIO_MODEL=models/recommendations-20261001.joblib` | Choisir un modèle M1 précis |
| `STOCKIO_REFRESH_SECONDS=3600` | Relire la base M1 toutes les heures |
| `STOCKIO_RETRAIN_SECONDS=604800` | Réentraîner M2 automatiquement (ex. 604800 = hebdomadaire) |
| `STOCKIO_ALERTS_SECONDS=3600` | Recalculer les alertes de stock (M3) toutes les heures |
| `--host 0.0.0.0` | Accepter les connexions extérieures |
| `--reload` | Redémarrer au changement de code (dev) |

### Avec Docker

Le `docker-compose.yml` du dossier parent construit ce dépôt (`Dockerfile`) et lance le service avec le back-end et PostgreSQL. Le service n'est **pas exposé** : seul le back-end l'atteint, sur `http://ml:8000`, car l'API n'a pas d'authentification. Les modèles ne sont pas dans l'image : `models/` est monté en lecture seule, entraînez-les avant de démarrer.

---

## 2. Routes

| Route | Modèle | Rôle |
|---|---|---|
| `GET /health` | — | État du service, version du modèle M1, date de prédiction |
| `POST /recommendations` | M1 | Suggestions pour la page client |
| `POST /recommendations/cart` | M1 | Produits qui complètent le panier |
| `POST /reload` | M1 | Relit la base (achats, stock, promotions) sans réentraîner |
| `POST /forecast/refresh` | M2+M3 | Regénère les prévisions sans réentraîner (~1 s) — bouton admin |
| `POST /forecast/alerts` | M3 | Recalcule les alertes de stock seules (~1 s), sans relancer M2 |
| `POST /forecast/retrain` | M2+M3 | Réentraîne le modèle M2 (~1–2 min) — normalement via scheduler |
| `GET /forecast/status` | M2 | État du job : en cours, modèle actif, dernière date prévue |
| `POST /delivery/risk` | M4 | Score de risque de retard pour une livraison au moment de l'expédition |
| `POST /delivery/reload` | M4 | Recharge le modèle M4 depuis le disque |
| `POST /coupon/candidates` | M5 | Liste des clients les plus réceptifs à un coupon (triés par uplift) |
| `POST /coupon/reload` | M5 | Recharge le modèle M5 depuis le disque |

---

## 3. `GET /health`

```bash
curl -s localhost:8000/health | python3 -m json.tool
```

**Réponse :**
```json
{
  "status": "ok",
  "model_version": "recommendations-20261001",
  "trained_until": "2026-09-30",
  "predicted_for": "2026-10-01"
}
```

---

## 4. M1 — Suggestions produit

### `POST /recommendations`

Tous les champs sont facultatifs. Envoyer le profil uniquement si `consent_profiling = TRUE` côté back-end.

| Champ | Type | Rôle |
|---|---|---|
| `client_id` | entier | Client connu : historique lu en base |
| `sex` | `"F"` ou `"M"` | Profil |
| `age` | 10–110 | Profil |
| `occupation` | `etudiant`, `employe`, `fonctionnaire`, `independant`, `ouvrier`, `sans_emploi`, `retraite`, `autre` | Profil |
| `education` | `primaire`, `secondaire`, `baccalaureat`, `licence`, `master`, `doctorat` | Profil |
| `income` | `faible`, `moyen`, `eleve` | Profil |
| `household_size` | 1–15 | Profil |
| `governorate` | un des 24 gouvernorats tunisiens | Profil |
| `interests` | liste d'ids de catégories (1–12) | Profil |
| `cart_product_ids` | liste d'ids | Panier en cours — exclu des suggestions |
| `exclude_product_ids` | liste d'ids | Produits à ne jamais suggérer |
| `k` | 1–50 (défaut : 20) | Nombre de suggestions |

**Exemples :**

```bash
# client connu
curl -s -X POST localhost:8000/recommendations \
  -H 'content-type: application/json' \
  -d '{"client_id": 45}' | python3 -m json.tool

# nouveau client avec profil (consentement requis)
curl -s -X POST localhost:8000/recommendations \
  -H 'content-type: application/json' \
  -d '{"sex": "F", "age": 28, "governorate": "Tunis", "interests": [5, 6], "k": 10}' \
  | python3 -m json.tool

# visiteur anonyme
curl -s -X POST localhost:8000/recommendations \
  -H 'content-type: application/json' -d '{}'

# exclure des produits du panier
curl -s -X POST localhost:8000/recommendations \
  -H 'content-type: application/json' \
  -d '{"client_id": 45, "cart_product_ids": [102, 104], "k": 5}'
```

**Réponse :**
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
      "name": "Lait Viva Entier 1L",
      "category": "alimentaire",
      "description": "Lait entier UHT conditionné en briquette 1 litre.",
      "images": ["/uploads/products/102.webp"],
      "unit_price": 1.85,
      "score": 0.312,
      "already_bought": true
    },
    {
      "rank": 2,
      "product_id": 230,
      "name": "Yaourt Délice Nature 4x125g",
      "category": "alimentaire",
      "description": "Pack de 4 yaourts nature.",
      "images": ["/uploads/products/230.webp"],
      "unit_price": 2.1,
      "score": 0.278,
      "already_bought": false
    }
  ]
}
```

| Champ | Sens |
|---|---|
| `mode` | `history` (historique), `profile` (profil sans historique), `anonymous` (produits populaires) |
| `score` | Classement seulement, **pas une probabilité calibrée** |
| `already_bought` | Permet d'afficher « vos habituels » / « à découvrir » |

---

### `POST /recommendations/cart`

Mêmes paramètres. `cart_product_ids` est le panier ; pour un client connu, le panier en base est ajouté. Recommandé : `k` de 6 à 10.

```bash
curl -s -X POST localhost:8000/recommendations/cart \
  -H 'content-type: application/json' \
  -d '{"client_id": 45, "cart_product_ids": [1, 19], "k": 6}' | python3 -m json.tool
```

**Réponse :**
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
      "description": "Harissa traditionnelle en bocal.",
      "images": ["/uploads/products/13.webp"],
      "unit_price": 3.2,
      "score": 0.31,
      "already_bought": false,
      "related_to_product_id": 1
    }
  ]
}
```

- `related_to_product_id` : produit du panier le plus lié à la suggestion. Afficher « souvent acheté avec … » seulement quand ce champ est renseigné (nul si similarité < 0,015).
- `mode = "empty_cart"` si le panier est vide → `items` vide.

---

### `POST /reload`

Relit la base (achats, stock, promotions) sans réentraîner M1. Ne bloque pas les requêtes en cours.

```bash
curl -s -X POST localhost:8000/reload | python3 -m json.tool
```

**Réponse :**
```json
{
  "status": "ok",
  "model_version": "recommendations-20261001",
  "trained_until": "2026-09-30",
  "predicted_for": "2026-10-01"
}
```

---

## 5. M2 — Prévision de la demande / M3 — Alertes de stock

### `POST /forecast/refresh`

Regénère les prévisions M2 avec le modèle existant (~1 s), puis recalcule les alertes M3. Déclenché par le bouton admin « Actualiser ».

```bash
curl -s -X POST localhost:8000/forecast/refresh | python3 -m json.tool
```

**Réponse (job lancé en arrière-plan) :**
```json
{
  "status": "started",
  "model_file": "models/demand-20261101-28j.joblib"
}
```

Si un job est déjà en cours → **409** :
```json
{ "detail": "A forecast job is already running." }
```

Si aucun modèle n'existe → **404** :
```json
{ "detail": "No demand_forecast model found. Run /forecast/retrain first." }
```

---

### `POST /forecast/alerts`

Recalcule uniquement les alertes M3 à partir des prévisions déjà stockées (~1 s). Utile après une mise à jour manuelle du stock.

```bash
curl -s -X POST localhost:8000/forecast/alerts | python3 -m json.tool
```

**Réponse :**
```json
{ "status": "started" }
```

---

### `POST /forecast/retrain`

Réentraîne le modèle M2 sur toutes les données (~1–2 min), puis recalcule M3. Normalement déclenché par le scheduler hebdomadaire.

```bash
curl -s -X POST localhost:8000/forecast/retrain | python3 -m json.tool
```

**Réponse :**
```json
{ "status": "started" }
```

---

### `GET /forecast/status`

État du service de prévision.

```bash
curl -s localhost:8000/forecast/status | python3 -m json.tool
```

**Réponse :**
```json
{
  "running": false,
  "latest_model": "models/demand-20261101-28j.joblib",
  "forecast_to": "2026-11-28"
}
```

**Polling jusqu'à la fin d'un job :**
```bash
until [ "$(curl -s localhost:8000/forecast/status | python3 -c \
  'import sys,json; print(json.load(sys.stdin)["running"])')" = "False" ]; do
  echo "en cours..." && sleep 2
done && echo "terminé"
```

---

## 6. M4 — Risque de retard de livraison

### `POST /delivery/risk`

Score une livraison individuelle au moment de l'expédition. Si la probabilité dépasse le seuil, une alerte `delivery_delay_risk` est créée dans la table `alerts`.

```bash
curl -s -X POST "localhost:8000/delivery/risk?delivery_id=12345" | python3 -m json.tool
```

**Réponse :**
```json
{
  "delivery_id": 12345,
  "risk_score": 0.43,
  "risk_percent": 43,
  "risk_level": "high",
  "promised_at": "2026-09-30",
  "estimated_delivery_at": "2026-10-02",
  "factors": ["historique du transporteur", "veille de l'Aïd", "distance élevée"],
  "alert_created": true,
  "model_version": "delivery-20261115"
}
```

| Champ | Sens |
|---|---|
| `risk_score` | Probabilité de retard (0–1) |
| `risk_percent` | Même valeur en pourcentage entier |
| `risk_level` | `high` (≥ seuil), `medium` (≥ seuil/2), `low` |
| `promised_at` | Date de livraison promise au client |
| `estimated_delivery_at` | Date estimée réelle basée sur l'historique du transporteur ; si > `promised_at`, retard probable |
| `factors` | 3 facteurs principaux (contributions SHAP positives) en français |
| `alert_created` | `true` si une alerte a été créée en base (`DATABASE_URL` requis) |

Codes d'erreur : **404** livraison introuvable ; **422** livraison déjà terminée ; **503** modèle non chargé (lancer d'abord `uv run python -m stockio.jobs.delivery_alerts`).

---

### `POST /delivery/reload`

Recharge le modèle M4 depuis le disque. Paramètre optionnel : `model_file` (chemin vers un `.joblib` précis).

```bash
curl -s -X POST localhost:8000/delivery/reload | python3 -m json.tool
```

**Réponse :**
```json
{
  "status": "ok",
  "model_version": "delivery-20261101",
  "model_file": "models/delivery-20261101.joblib"
}
```

---

## 7. M5 — Ciblage des coupons

### `POST /coupon/candidates`

Retourne les `k` clients éligibles les plus susceptibles de bénéficier d'un coupon, triés par uplift prédit. Score tous les clients avec au moins 1 commande antérieure.

| Paramètre | Type | Défaut | Description |
|---|---|---|---|
| `k` | entier | 140 | Nombre de candidats à retourner |
| `discount_percent` | entier | 10 | Valeur du coupon planifié (5 à 50 %) |
| `min_order_amount` | entier | 0 | Montant minimum requis (0 à 200 DT) |

```bash
# 140 meilleurs candidats (défaut)
curl -s -X POST "localhost:8000/coupon/candidates" | python3 -m json.tool

# Coupon de 20 % avec commande minimum 50 TND, top 200
curl -s -X POST "localhost:8000/coupon/candidates?k=200&discount_percent=20&min_order_amount=50" \
  | python3 -m json.tool
```

**Réponse :**
```json
{
  "n_candidates": 140,
  "top_k": 140,
  "model_version": "coupon-20261116",
  "candidates": [
    {
      "client_id": 4521,
      "uplift_score": 0.28,
      "p_treated": 0.45,
      "p_control": 0.17,
      "recency_days": 62,
      "model_version": "coupon-20261116"
    }
  ]
}
```

| Champ | Sens |
|---|---|
| `uplift_score` | Effet causal estimé du coupon, entre −1 et 1 (plus élevé = plus réceptif) |
| `p_treated` | Probabilité de commander si le coupon est envoyé |
| `p_control` | Probabilité de commander naturellement (sans coupon) |
| `recency_days` | Jours depuis la dernière commande |

Codes d'erreur : **503** modèle non chargé (lancer d'abord `uv run python -m stockio.jobs.coupon_targeting`).

---

### `POST /coupon/reload`

Recharge le modèle M5 depuis le disque. Paramètre optionnel : `model_file`.

```bash
curl -s -X POST localhost:8000/coupon/reload | python3 -m json.tool
```

---

## 8. Codes d'erreur

| Code | Cause |
|---|---|
| **422** | Valeur invalide (sexe, gouvernorat, catégorie inconnue…) |
| **404** | Ressource absente (aucun modèle demand_forecast) |
| **409** | Job déjà en cours |

---

## 9. Dépannage

| Symptôme | Cause | Solution |
|---|---|---|
| `Aucun modèle dans models/` | M1 non entraîné | `uv run python -m stockio.jobs.recommendations` |
| `No demand_forecast model found` | M2 non entraîné | `POST /forecast/retrain` ou `uv run python -m stockio.jobs.demand_forecast` |
| `Le modèle a été entraîné avec d'autres variables` | Code changé | Réentraîner |
| Réponse **422** | Valeur invalide | Voir paramètres section 4 |
| `Address already in use` | Port occupé | `--port 8001` ou arrêter l'ancien serveur |
| Les suggestions ne changent pas après un achat | Base non relue | `POST /reload` |
| L'API lit les CSV au lieu de la base | `DATABASE_URL` absente | `echo $DATABASE_URL` ; voir [dataset.md](dataset.md) |
| `503` sur `/delivery/risk` | Modèle M4 non chargé | `uv run python -m stockio.jobs.delivery_alerts` |
| `503` sur `/coupon/candidates` | Modèle M5 non chargé | `uv run python -m stockio.jobs.coupon_targeting` |
