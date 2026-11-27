# M4 — Risque de retard de livraison

## 1. Objectif

Prédire la probabilité qu'une livraison soit en retard **au moment de l'expédition** (statut `assigned`), en utilisant uniquement les informations disponibles à ce moment. Si la probabilité dépasse un seuil, une alerte `delivery_delay_risk` est créée dans la table `alerts` avec les 3 facteurs principaux.

## 2. Définition de la cible

Une livraison est **en retard** si `delivered_at > promised_at`. Les livraisons avec `delay_reason = 'client_absent'` comptent aussi comme des retards (c'est un retard opérationnel).

**Variables interdites** (connues seulement après livraison) : `delivered_at`, `delay_reason`, `client_rating`, statut final.

## 3. Variables

| Variable | Source | Description |
|---|---|---|
| `distance_km` | `deliveries` | Distance en km |
| `promised_days` | `deliveries` | Délai promis = `promised_at - shipped_at` en jours |
| `shipped_dow` | `deliveries.shipped_at` | Jour de la semaine (0=lundi, 6=dimanche) |
| `is_weekend` | calculé | Expédition samedi ou dimanche |
| `is_ramadan` | `calendar_days` | Période de Ramadan |
| `is_before_eid` | `calendar_days` | Veille ou jour de l'Aïd (`days_to_next_eid ≤ 1`) |
| `days_to_next_eid` | `calendar_days` | Jours avant le prochain Aïd (60 si loin) |
| `is_holiday` | `calendar_days` | Jour férié |
| `is_black_friday` | calculé | Semaine autour du dernier vendredi de novembre |
| `governorate_region` | `orders.governorate` | Région : nord=0, centre=1, sud=2 |
| `vehicle_enc` | `carriers.vehicle_type` | Type de véhicule encodé (moto=0, voiture=1, camionnette=2, camion=3) |
| `carrier_delay_rate` | `deliveries` historiques | Taux de retard passé du transporteur (calculé sur les livraisons **avant** la date de coupure) |
| `n_items` | `order_items` | Nombre total d'articles dans la commande |
| `total` | `orders` | Montant total de la commande |

## 4. Modèle

LightGBM binary classifier (perte `binary`), avec arrêt anticipé sur l'ensemble de validation.

**Baselines** comparées sur le test :
1. Taux moyen de retard global (prédiction constante)
2. Régression logistique sur `distance_km` seule

## 5. Découpe temporelle

Les dates sont calculées **dynamiquement** depuis la fin des données (dernier `shipped_at` connu) :

```
test        = dernier mois d'au moins 100 livraisons (le précédent aussi)
validation  = mois précédent
train       = tout ce qui précède la validation
production  = livraisons 'assigned' / 'in_transit' sans delivered_at
```

Exemple avec des données jusqu'au 2026-09-30 :
```
train       : shipped_at < 2026-08-01
validation  : 2026-08-01 → 2026-08-31  (arrêt anticipé + seuil optimal)
test        : 2026-09-01 → 2026-09-30  (évaluation finale, utilisée une seule fois)
```

Quand les données avancent (octobre disponible), la fenêtre glisse automatiquement : test = octobre, validation = septembre, etc.

## 6. Métriques

AUC ROC, AUC PR, Brier score, F1 au seuil optimal, rappel à précision ≥ 50 %.

**Seuil** : valeur qui maximise le F1 sur la validation, stockée dans le `.joblib`.

## 7. Facteurs SHAP

Le top 3 des facteurs est calculé via `lgb.predict(pred_contrib=True)` (contributions de Shapley par feature, sans dépendance externe). Les 3 facteurs avec la contribution positive la plus élevée sont inclus dans le message de l'alerte.

## 8. Effets injectés (vérification de bon sens)

- Retards ×1,8 la veille de l'Aïd (`is_before_eid = 1`)
- Transporteurs lents ont un taux historique plus élevé
- Distances longues corrèlent avec les retards

Le job imprime le ratio de risque moyen veille Aïd / jours normaux (attendu ~1,8).

## 9. Réponse de l'API `/delivery/risk`

| Champ | Valeur exemple | Description |
|---|---|---|
| `risk_score` | `0.43` | Probabilité de retard (0–1) |
| `risk_percent` | `43` | Même valeur en pourcentage entier |
| `risk_level` | `"high"` | `high` ≥ seuil ; `medium` ≥ seuil/2 ; `low` sinon |
| `promised_at` | `"2026-09-30"` | Date de livraison promise au client |
| `estimated_delivery_at` | `"2026-10-02"` | Date estimée réelle (durée historique du transporteur) |
| `factors` | `["historique du transporteur", …]` | Top 3 facteurs SHAP positifs en français |
| `alert_created` | `true` | Alerte écrite en base si `risk_level = "high"` et `DATABASE_URL` défini |

Pour un risque élevé, `estimated_delivery_at` = `shipped_at` + durée moyenne des livraisons **en retard** de ce transporteur. Si `estimated > promised`, le retard attendu est matérialisé.