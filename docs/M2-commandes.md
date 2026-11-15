# M2 : commandes pour entraîner et lancer la prévision de demande

Depuis la racine du projet (`~/Desktop/Stockio`). Syntaxe fish ; sous bash : `export NOM=valeur`.

Modèle : [M2-prevision.md](M2-prevision.md) · Données : [dataset.md](dataset.md)

## Résumé

```fish
uv run python -m stockio.jobs.demand_forecast                                          # 28 jours, réentraîne (~1–2 min)
uv run python -m stockio.jobs.demand_forecast --days 7                                 # 7 jours, réentraîne
uv run python -m stockio.jobs.demand_forecast --month                                  # tout le mois suivant, réentraîne
uv run python -m stockio.jobs.demand_forecast --dry-run                                # sans écrire dans la base
uv run python -m stockio.jobs.demand_forecast --model-file models/demand-*.joblib      # sans réentraîner (~1 s)
```

---

## 1. Options

| Option | Effet |
|---|---|
| `--days N` | N jours à partir d'aujourd'hui (1–90, défaut 28) |
| `--month` | Tout le mois calendaire suivant |
| `--dry-run` | Entraîne et génère le CSV mais n'écrit rien dans la base |
| `--model-version NOM` | Nom de la version et du fichier `.joblib` (défaut : `demand-AAAAMMJJ-Nj`) |
| `--model-file FICHIER` | Charge un `.joblib` existant et saute l'entraînement (quelques secondes) |

`--days` et `--month` sont mutuellement exclusifs.

## 2. Comportement si les données sont en retard

Le job démarre la prévision à **la date du système** (pas la fin des données). Si les données s'arrêtent avant aujourd'hui (par exemple les commandes vont jusqu'au 30 septembre et on est le 26 octobre), le modèle prévoit depuis la fin des données et les jours déjà passés sont filtrés. L'horizon total depuis la fin des données ne peut pas dépasser 90 jours.

## 3. Fichiers produits

| Fichier | Contenu |
|---|---|
| `models/demand-AAAAMMJJ-Nj.joblib` | Modèle final, liste des variables, version, `trained_until` |
| `data/processed/demand_forecasts.csv` | Prévision complète (product_id, target_date, predicted_qty, model_version) |
| `reports/demand_forecast_metrics.json` | Métriques complètes : test, remise, importance des variables |
| `reports/figures/demand_forecast.png` | Réel vs prévu sur le dernier horizon de test |

## 4. Écriture dans la base

Avec `DATABASE_URL` et sans `--dry-run`, le job écrit dans la table `demand_forecasts`. L'écriture est **idempotente** : relancer le job ne crée pas de doublons (les lignes existantes pour les mêmes dates sont remplacées, les autres sont conservées).

```fish
# vérifier ce qui serait écrit sans toucher la base
uv run python -m stockio.jobs.demand_forecast --dry-run

# écrire dans la base
env DATABASE_URL=postgresql://medaffes:MOT_DE_PASSE@localhost:5432/stockio \
  uv run python -m stockio.jobs.demand_forecast --days 28
```

## 5. Vérifier le résultat

```fish
# résumé des métriques
python3 -c "
import json
m = json.load(open('reports/demand_forecast_metrics.json'))
lv = m['test']['total_by_level']
print(m['model_version'])
for k, v in lv.items():
    print(f'  {k}: {v[\"model\"][\"wape\"]:.1%} (baseline {min(v[b][\"wape\"] for b in v if b != \"model\"):.1%})')
print('remise ×', round(m['discount_test']['ratio_total'], 2), '(attendu 1.5–1.9)')
"
```

Résultat attendu : WAPE magasin < 5 %, catégorie < 10 %, produit < 30 % ; ratio remise entre 1,5 et 1,9.

## 6. Quand relancer

| Situation | Action | Durée |
|---|---|---|
| Les prévisions en base sont passées | `--model-file` + `--days 28` | ~1 s |
| Nouveau produit ajouté | `--model-file` + `--days 28` (prévision approximative jusqu'au prochain réentraînement) | ~1 s |
| Une promotion vient d'être créée ou modifiée | `--model-file` + `--days 28` | ~1 s |
| Chaque semaine (cycle normal) | Sans `--model-file` — réentraîne sur toutes les données | ~1–2 min |
| Performances dégradées ou réglages modifiés | Sans `--model-file` | ~1–2 min |

**Règle simple** : `--model-file` pour les mises à jour rapides (nouvelles données, nouvelles prévisions) ; réentraîner une fois par semaine ou par mois pour que le modèle apprenne les nouvelles tendances.

Exemple cron (réentraînement tous les lundis à 4 h, puis actualisation quotidienne à 5 h) :
```cron
0 4 * * 1  cd /chemin/vers/Stockio && DATABASE_URL=... uv run python -m stockio.jobs.demand_forecast --days 28 >> logs/demand.log 2>&1
0 5 * * 2-7  cd /chemin/vers/Stockio && DATABASE_URL=... uv run python -m stockio.jobs.demand_forecast --model-file models/$(ls -t models/demand-*.joblib | head -1 | xargs basename) --days 28 >> logs/demand.log 2>&1
```

## 7. Tests

```fish
uv run pytest tests/test_demand.py          # tests M2 seulement (quelques secondes)
uv run pytest tests/test_demand.py -v       # en détail
uv run pytest                               # tous les tests du projet
```

Les tests nécessitent `data/raw/` mais **pas** de modèle pré-entraîné (ils entraînent un micro-modèle en 20 arbres).
