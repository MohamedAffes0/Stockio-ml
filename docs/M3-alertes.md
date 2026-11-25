# M3 : alertes de rupture et de surstock (admin)

> Les chiffres sont mesurés sur le dataset du projet (CSV `data/raw/` ou base PostgreSQL), du 1er janvier 2024 au 30 septembre 2026.

Commandes : [M3-commandes.md](M3-commandes.md) · Données : [dataset.md](dataset.md)

## Sommaire
1. [Objectif](#1-objectif)
2. [Principe : couverture en jours](#2-principe--couverture-en-jours)
3. [Données utilisées](#3-données-utilisées)
4. [Règles d'alerte](#4-règles-dalerte)
5. [Quantité à commander](#5-quantité-à-commander)
6. [Évaluation](#6-évaluation)
7. [Résultats](#7-résultats)
8. [Limites](#8-limites)
9. [Paramètres](#9-paramètres)
10. [Tests](#10-tests)
11. [Où est le code](#11-où-est-le-code)

---

## 1. Objectif

Détecter, pour chaque produit actif, deux situations critiques pour la page admin :

- **Rupture imminente** (`stockout_risk`) : le stock ne couvrira pas le délai de réapprovisionnement.
- **Surstock** (`overstock`) : le stock couvre plus de 180 jours de demande.

Les alertes sont écrites dans la table `alerts` et lues par la page admin. M3 est **basé sur des règles**, pas sur un modèle ML.

## 2. Principe : couverture en jours

```
cover_days = stock_quantity / demande_journalière_moyenne_prévue
```

La demande journalière moyenne est calculée depuis les prévisions M2 (`demand_forecasts`) : moyenne de `predicted_qty` sur tous les jours de la fenêtre de prévision.

**M2 doit avoir été lancé avant M3.**

## 3. Données utilisées

| Source | Ce qu'on en tire |
|---|---|
| `products` | `stock_quantity`, `supplier_lead_days`, `reorder_point`, `is_active` |
| `demand_forecasts` (table ou CSV M2) | `predicted_qty` par produit et par jour — moyenne → demande journalière |

## 4. Règles d'alerte

| Condition | Type | Sévérité |
|---|---|---|
| `stock_quantity == 0` | `stockout_risk` | `critical` |
| `cover_days < supplier_lead_days / 2` | `stockout_risk` | `critical` |
| `cover_days < supplier_lead_days` | `stockout_risk` | `warning` |
| `cover_days > 180` | `overstock` | `warning` |

Cas particuliers :
- `mean_daily == 0` et `stock > 0` : demande inconnue → **pas d'alerte** (un produit sans prévision n'est pas nécessairement en surstock).
- `stock == 0` et `mean_daily == 0` : **alerte critical** quand même (produit épuisé).

**Écriture idempotente** : relancer le job ne crée pas de doublons. Une alerte déjà ouverte pour le même produit et le même type n'est pas recréée : sa gravité et son message sont mis à jour. Si la condition disparaît (stock reconstitué), l'alerte existante est résolue (`resolved_at = now()`).

## 5. Quantité à commander

La quantité suggérée est écrite dans le champ `message` de l'alerte :

```
suggested_qty = ⌈(supplier_lead_days + 14) × mean_daily − stock_quantity⌉
```

Les 14 jours de tampon (`BUFFER_DAYS`) couvrent le délai fournisseur plus une semaine de sécurité. Si `mean_daily == 0` (stock épuisé, demande inconnue), le job suggère `max(reorder_point, 10)` unités.

## 6. Évaluation

Comparaison des alertes `stockout_risk` avec `data/raw/ground_truth/products_hidden.csv` (colonne `stockout_risk`), **uniquement pour évaluer** — jamais pour entraîner.

| Métrique | Formule |
|---|---|
| **Précision** | TP / (TP + FP) — parmi les alertes déclenchées, combien sont réelles |
| **Rappel** | TP / (TP + FN) — parmi les ruptures réelles, combien sont détectées |
| **F1** | moyenne harmonique de précision et rappel |

Le rappel est la métrique prioritaire : manquer une vraie rupture coûte plus cher qu'une alerte de trop.

## 7. Résultats

Sur 755 produits actifs (prévisions M2 du 14 novembre au 11 décembre 2026) :

| | Valeur |
|---|---|
| Alertes `stockout_risk` | 124 (dont 60 `critical`) |
| Alertes `overstock` | 43 |
| **Précision** | **75,0 %** |
| **Rappel** | **90,3 %** |
| **F1** | **81,9 %** |

Le rappel de 90 % signifie que 9 ruptures sur 10 sont détectées. Les 25 % de faux positifs sont des produits dont la couverture est juste sous le délai fournisseur mais qui ne sont pas encore en rupture réelle dans les données de référence.

> Les données sont synthétiques. Un bon score prouve que le pipeline retrouve les règles du générateur, pas qu'il fonctionnerait sur une vraie boutique.

## 8. Limites

- **Pas d'historique de stock** : `products.stock_quantity` est un instantané final. Le job ne peut pas calculer l'évolution du stock dans le temps.
- **Dépendance à M2** : si les prévisions sont périmées (M2 lancé il y a plusieurs semaines), les alertes reflètent une demande passée.
- **Seuil overstock fixe** : 180 jours est un choix global. Un produit saisonnier avec 180 jours de stock juste avant la haute saison n'est pas vraiment en surstock.
- **Données synthétiques** : un bon score prouve que le pipeline retrouve les règles du générateur, pas qu'il comprend un vrai entrepôt.

## 9. Paramètres

| Paramètre | Valeur | Fichier |
|---|---|---|
| `OVERSTOCK_DAYS` | 180 j | `jobs/alerts.py` |
| `BUFFER_DAYS` | 14 j | `jobs/alerts.py` |

## 10. Tests

`uv run pytest tests/test_alerts.py` (< 1 seconde, pas de modèle requis).

| Test | Ce qu'il vérifie |
|---|---|
| `test_zero_demand_no_overstock` | `mean_daily = 0` et `stock > 0` → pas d'alerte |
| `test_zero_stock_always_critical` | `stock = 0` → `critical`, quelle que soit la demande |
| `test_stockout_warning_vs_critical` | Sévérité selon `cover_days` vs `lead/2` |
| `test_no_alert_when_stock_sufficient` | `lead < cover_days ≤ 180` → pas d'alerte |
| `test_overstock_threshold` | `cover_days > 180` → alerte `overstock warning` |
| `test_suggested_quantity_in_message` | La quantité calculée apparaît dans le message |
| `test_output_columns` | Les 5 colonnes attendues sont présentes |
| `test_multiple_products` | Chaque produit est évalué indépendamment |

## 11. Où est le code

```
stockio/
├── jobs/alerts.py      compute_alerts, evaluate, main (job bout en bout → rapport → DB)
└── db.py               load_demand_forecasts, write_alerts (idempotent)
```

Ordre de lecture : `jobs/alerts.py` (`main`, `compute_alerts`) → `db.py` (`load_demand_forecasts`, `write_alerts`).
