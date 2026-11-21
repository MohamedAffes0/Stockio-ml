# M5 — Commandes

## Entraînement et scoring

```bash
# Entraîne le T-learner, évalue, score les candidats (~2–3 min)
uv run python -m stockio.jobs.coupon_targeting

# Sans écriture sur le disque
uv run python -m stockio.jobs.coupon_targeting --dry-run

# Avec PostgreSQL
DATABASE_URL=postgresql://... uv run python -m stockio.jobs.coupon_targeting
```

**Sorties :**
- `models/coupon-AAAAMMJJ.joblib` — T-learner (model_t, model_c) + liste des features
- `reports/coupon_uplift_metrics.json` — AUUC, ATE, métriques par groupe
- `data/processed/coupon_uplift_candidates.csv` — clients scorés pour la prochaine campagne
- `reports/figures/uplift_qini.png` — courbe Qini vs baseline aléatoire
- `reports/figures/uplift_distribution.png` — distribution des scores d'uplift

## API temps réel

```bash
# Démarrer l'API
uv run uvicorn stockio.api.main:app --port 8000

# --- Ciblage générique (campagne sans produit spécifique) ---

# 140 meilleurs candidats (défaut)
curl -s -X POST "localhost:8000/coupon/candidates" | python3 -m json.tool

# Avec un coupon de 20 % et commande minimum de 50 TND
curl -s -X POST "localhost:8000/coupon/candidates?k=200&discount_percent=20&min_order_amount=50" \
  | python3 -m json.tool

# --- Ciblage par produit (produit peu vendu à promouvoir) ---

# Admin identifie un produit peu vendu (product_id=47) et crée un coupon dessus
curl -s -X POST "localhost:8000/coupon/product_candidates?product_id=47&discount_percent=20&k=140" \
  | python3 -m json.tool

# Recharger le modèle depuis le disque
curl -s -X POST localhost:8000/coupon/reload | python3 -m json.tool
```

**Réponse de `/coupon/candidates` (ciblage générique) :**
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

**Réponse de `/coupon/product_candidates` (ciblage par produit) :**
```json
{
  "product_id": 47,
  "n_candidates": 140,
  "top_k": 140,
  "model_version": "coupon-20261116",
  "candidates": [
    {
      "client_id": 3821,
      "combined_score": 0.3124,
      "p_treated": 0.52,
      "affinity_score": 0.60,
      "bought_product_before": false,
      "category_purchase_count": 8,
      "model_version": "coupon-20261116"
    }
  ]
}
```

| Champ | Route | Description |
|---|---|---|
| `uplift_score` | `/candidates` | Effet causal estimé (P(commande\|coupon) − P(commande\|sans coupon)) |
| `p_treated` | les deux | Probabilité de commander si le coupon est envoyé |
| `p_control` | `/candidates` | Probabilité de commander sans coupon |
| `recency_days` | `/candidates` | Jours depuis la dernière commande |
| `combined_score` | `/product_candidates` | Score combiné = affinité_produit × p_treated |
| `affinity_score` | `/product_candidates` | Probabilité d'intérêt pour le produit (historique catégorie + récence) |
| `bought_product_before` | `/product_candidates` | True si le client a déjà acheté ce produit |
| `category_purchase_count` | `/product_candidates` | Achats dans la catégorie du produit (6 derniers mois) |

**Logique du score combiné :**
```
combined_score = affinity_score × p_treated

affinity_score = category_ratio × recency_factor × novelty_factor
  category_ratio    : proportion d'achats dans la catégorie (6 mois)
  recency_factor    : exp(−jours_depuis_dernier_achat_catégorie / 60)
  novelty_factor    : 1.5 si jamais acheté ce produit (bonus découverte), sinon 1.0
```

Les clients qui achètent régulièrement dans la catégorie mais n'ont **jamais** acheté ce produit
reçoivent un bonus ×1.5 : ce sont les meilleurs candidats pour promouvoir un produit peu vendu.

## Vérification

```bash
# Tests unitaires M5
uv run pytest tests/test_coupon.py -v

# Tous les tests
uv run pytest
```
