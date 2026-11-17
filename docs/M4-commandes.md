# M4 — Commandes

## Entraînement et scoring des livraisons ouvertes

```bash
# Entraîne le modèle, évalue, et score les livraisons ouvertes (~2 min)
uv run python -m stockio.jobs.delivery_alerts

# Avec DATABASE_URL : lit et écrit dans PostgreSQL
DATABASE_URL=postgresql://... uv run python -m stockio.jobs.delivery_alerts

# Sans écriture dans la base (CSV seulement)
uv run python -m stockio.jobs.delivery_alerts --dry-run
```

**Sorties :**
- `models/delivery-AAAAMMJJ.joblib` — modèle + seuil
- `reports/delivery_metrics.json` — métriques de test et baselines
- `data/processed/delivery_alerts.csv` — alertes (sans DATABASE_URL ou avec --dry-run)
- Table `alerts` (avec DATABASE_URL) — alertes `delivery_delay_risk`

## API temps réel

```bash
# Démarrer l'API
uv run uvicorn stockio.api.main:app --port 8000

# Scorer une livraison au moment de l'expédition
curl -s -X POST "localhost:8000/delivery/risk?delivery_id=12345" | python3 -m json.tool

# Recharger le modèle depuis le disque
curl -s -X POST localhost:8000/delivery/reload | python3 -m json.tool
```

**Réponse de `/delivery/risk` :**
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

| Champ | Description |
|---|---|
| `risk_percent` | `risk_score` en pourcentage entier |
| `promised_at` | Date promise au client |
| `estimated_delivery_at` | Date estimée réelle (durée historique du transporteur ; si > `promised_at`, retard probable) |
| `risk_level` | `high` ≥ seuil ; `medium` ≥ seuil/2 ; `low` sinon |

## Vérification

```bash
# Tests unitaires M4
uv run pytest tests/test_delivery.py -v

# Tous les tests
uv run pytest
```
