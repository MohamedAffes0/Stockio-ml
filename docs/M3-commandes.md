# M3 : commandes pour lancer les alertes de stock

Depuis la racine du projet (`~/Desktop/Stockio`). Syntaxe fish ; sous bash : `export NOM=valeur`.

Modèle : [M3-alertes.md](M3-alertes.md) · Données : [dataset.md](dataset.md)

**Prérequis** : M2 doit avoir été lancé au préalable (`data/processed/demand_forecasts.csv` ou table `demand_forecasts`).

## Résumé

```fish
uv run python -m stockio.jobs.alerts              # détecte les alertes et écrit dans la base
uv run python -m stockio.jobs.alerts --dry-run    # sans écrire dans la base (CSV seulement)
```

---

## 1. Options

| Option | Effet |
|---|---|
| `--dry-run` | Calcule les alertes et génère le CSV mais n'écrit rien dans la base |

## 2. Source des prévisions M2

| Situation | Source utilisée |
|---|---|
| `DATABASE_URL` défini | Table `demand_forecasts` (prévisions les plus récentes) |
| Sans `DATABASE_URL` | `data/processed/demand_forecasts.csv` |

Si ni la base ni le CSV n'existent, le job s'arrête avec une erreur explicite.

## 3. Fichiers produits

| Fichier | Contenu |
|---|---|
| `data/processed/alerts.csv` | Alertes calculées (alert_type, entity_type, entity_id, severity, message) |
| `reports/alerts_metrics.json` | Compteurs, évaluation vs ground_truth (précision, rappel, F1) |

## 4. Écriture dans la base

Avec `DATABASE_URL` et sans `--dry-run`, le job écrit dans la table `alerts`. L'écriture est **idempotente** :
- Les alertes déjà ouvertes pour le même produit et le même type ne sont **pas dupliquées**.
- Si un produit n'est plus en alerte, l'alerte existante est **résolue** (`resolved_at = now()`).

```fish
# vérifier ce qui serait écrit sans toucher la base
uv run python -m stockio.jobs.alerts --dry-run

# écrire dans la base
env DATABASE_URL=postgresql://medaffes:MOT_DE_PASSE@localhost:5432/stockio \
  uv run python -m stockio.jobs.alerts
```

## 5. Vérifier le résultat

```fish
python3 -c "
import json
m = json.load(open('reports/alerts_metrics.json'))
print('stockout_risk :', m['counts']['stockout_risk'], '(dont critical', str(m['counts']['critical']) + ')')
print('overstock     :', m['counts']['overstock'])
ev = m['evaluation_vs_ground_truth']
print(f'précision {ev[\"precision\"]:.1%}, rappel {ev[\"recall\"]:.1%}, F1 {ev[\"f1\"]:.1%}')
"
```

Résultat attendu : rappel ≥ 85 %, précision ≥ 70 %.

## 6. Quand relancer

| Situation | Action |
|---|---|
| Après chaque run M2 | Relancer M3 (les prévisions ont changé) |
| Après une réception de marchandise (stock mis à jour) | Relancer M3 |
| Chaque semaine (routine) | Relancer M2 puis M3 |
| Une promotion vient d'être créée | Relancer M2 d'abord, puis M3 |

Exemple cron (tous les lundis à 5 h, après M2 à 4 h) :
```cron
0 5 * * 1  cd /chemin/vers/Stockio && DATABASE_URL=... uv run python -m stockio.jobs.alerts >> logs/alerts.log 2>&1
```

## 7. Tests

```fish
uv run pytest tests/test_alerts.py          # tests M3 seulement (< 1 seconde)
uv run pytest tests/test_alerts.py -v       # en détail
uv run pytest                               # tous les tests du projet
```

Les tests ne nécessitent ni modèle ni données : ils appellent directement `compute_alerts` avec des DataFrames synthétiques.
