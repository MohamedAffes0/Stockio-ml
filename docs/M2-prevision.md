# M2 : prévision de la demande (admin)

> Les chiffres sont mesurés sur le dataset du projet (CSV `data/raw/` ou base PostgreSQL), du 1er janvier 2024 au 30 septembre 2026.

Commandes : [M2-commandes.md](M2-commandes.md) · Données : [dataset.md](dataset.md)

## Sommaire
1. [Objectif](#1-objectif)
2. [Principe : origines glissantes](#2-principe--origines-glissantes)
3. [Données utilisées](#3-données-utilisées)
4. [Variables](#4-variables)
5. [Le modèle : LightGBM Poisson](#5-le-modèle--lightgbm-poisson)
6. [Entraînement](#6-entraînement)
7. [Évaluation](#7-évaluation)
8. [Résultats](#8-résultats)
9. [Limites](#9-limites)
10. [Paramètres](#10-paramètres)
11. [Tests](#11-tests)
12. [Où est le code](#12-où-est-le-code)

---

## 1. Objectif

Pour chaque produit actif, prévoir les **unités vendues par jour** sur les N prochains jours (N configurable, défaut 28, maximum 90 depuis la fin des données). Le résultat est écrit dans la table `demand_forecasts` et lu par la page admin pour anticiper les ruptures de stock (M3).

`predicted_qty` = **unités vendues prévues**, pas le stock restant.

## 2. Principe : origines glissantes

```
      historique (jours < D)         fenêtre prévue
 ─────────────────────────────────┬──────────────────────────►
                                  D            D + horizon
   variables calculées ici            y = unités vendues ici
```

Une **origine** `D` est une date passée pour laquelle on connaît la réponse. On décale `D` d'une semaine en arrière à chaque pas : cela crée de nombreux exemples d'entraînement tout en respectant l'ordre du temps.

La date de prédiction en production est le lendemain des dernières données : **2026-10-01**. Si la date du système est plus tardive (par exemple 3 semaines après la fin des données), le modèle prévoit depuis la fin des données et les jours déjà passés sont filtrés avant l'écriture.

## 3. Données utilisées

| Table | Ce qu'on en tire |
|---|---|
| `orders`, `order_items` | Ventes : lignes non annulées ; `returned` comptent (achetées puis retournées) |
| `products` | Prix, catégorie, périssable, actif, date de création |
| `categories` | Noms des catégories |
| `promotions` | Remise jour × produit (connue à l'avance — pas de fuite) |
| `calendar_days` | Jours fériés, Ramadan, Aïd, rentrée, été, soldes |

## 4. Variables

**35 variables** pour chaque couple (produit, jour cible).

### Historique — variables produit calculées à l'origine D (15)

| Variable | Sens |
|---|---|
| `h_mean7/14/28/56/91/182/364` | Moyenne de ventes sur les 7, 14, 28, 56, 91, 182, 364 derniers jours |
| `h_zero28` | Part des jours sans vente sur les 28 derniers jours |
| `h_since_sale` | Jours depuis la dernière vente (plafonné à 365) |
| `h_dow8` | Moyenne du même jour de la semaine sur les 8 dernières occurrences avant D |
| `h_last_year` | Ventes à la même date l'an dernier (fenêtre ± 3 jours) |
| `h_ly_window` | Moyenne sur la fenêtre de prévision l'an dernier |
| `h_ly_ratio` | `h_ly_window / (moyenne 28j avant)` : hausse saisonnière |
| `h_promo28` | Remise moyenne sur les 28 derniers jours |
| `h_age` | Âge du produit (jours depuis la création, plafonné à 3 ans) |

### Jour cible — variables connues à l'avance (13)

| Variable | Sens |
|---|---|
| `t_h` | Rang du jour dans la fenêtre (0 = premier jour) |
| `t_dow` | Jour de la semaine (0–6) |
| `t_month` | Mois (1–12) |
| `t_ram`, `t_eid`, `t_eid_days` | Ramadan, Aïd, jours avant le prochain Aïd (plafonné à 60) |
| `t_school`, `t_summer`, `t_sales`, `t_bf` | Rentrée, été, soldes, Black Friday |
| `t_holiday` | Jour férié |
| `t_promo` | Remise planifiée ce jour |
| `t_promo_next7` | Remise moyenne dans les 7 jours suivants (clients qui attendent) |

### Produit (3)
`p_price` (prix), `p_cat` (catégorie, variable catégorielle), `p_perishable` (périssable).

## 5. Le modèle : LightGBM Poisson

Un seul modèle global pour tous les produits : il apprend le comportement moyen et se spécialise grâce aux variables d'historique propres à chaque produit.

**Perte de Poisson** : adaptée aux comptages avec beaucoup de zéros (79 % des couples produit-jour n'ont aucune vente). Elle force les prédictions à être positives et pénalise les erreurs relatives plutôt qu'absolues.

## 6. Entraînement

1. Chargement des données.
2. **Découpe temporelle** (`split_origins`) :
   - **Test** : 10 dernières origines hebdomadaires.
   - **Validation** : 9 origines dont les jours prévus se terminent avant le test (arrêt anticipé).
   - **Entraînement** : toutes les origines restantes (au moins 20 requises).
3. Entraînement avec arrêt anticipé (50 tours sans progrès sur la validation).
4. **Modèle final** : réentraîné sur toutes les origines observées, avec `n_arbres × 1,1 + 1`.
5. Prévision depuis « maintenant » ; les jours déjà passés sont filtrés.
6. Sauvegarde du modèle et du rapport.

## 7. Évaluation

**WAPE** (Weighted Absolute Percentage Error) = `Σ|réel − prévu| / Σréel`. Calculée à trois niveaux pour montrer l'effet de l'agrégation :

| Niveau | Ce qu'on mesure | Interprétation |
|---|---|---|
| **Produit** | total prévu vs réel pour chaque produit sur tout l'horizon | Décisions de réapprovisionnement |
| **Catégorie** | même total agrégé par catégorie | Pilotage par famille |
| **Magasin** | total de la boutique | Capacité globale |

Autres métriques : MAE, biais (`prévu/réel − 1`), WAPE par semaine de l'horizon, WAPE par catégorie, WAPE par période (Ramadan, rentrée, soldes, normale).

**Test de remise** : prévision avec 0 % puis 20 % de remise sur tous les produits — le rapport doit être compris entre 1,5 et 1,9.

**Jours de rupture** : identifiés avec `data/raw/ground_truth/stockout_episodes.csv`, **uniquement pour mesurer le biais** (jamais pour entraîner). Un jour de rupture apparaît comme un jour sans vente ; le modèle le sur-prévoit.

## 8. Résultats

Test sur 10 origines, 32 jours depuis la fin des données :

### Même total sur l'horizon (ce qui compte pour le réapprovisionnement)

| Niveau | Modèle | Meilleure baseline |
|---|---|---|
| **Magasin** | **3,9 %** | 11,2 % |
| **Catégorie** | **6,9 %** | 17,2 % |
| **Produit** | **25,8 %** | 37,0 % |

### Par jour (très bruité)

| | WAPE |
|---|---|
| Modèle | 1,07 |
| Meilleure baseline | 1,09 |

### Autres

- Remise de 20 % : ventes prévues ×**1,74** (attendu 1,5–1,9) ✓
- Jours de rupture (1,5 % des couples produit-jour) : sur-prévision mesurée, non corrigée.
- Biais global : +1,6 % (légère sur-prévision, favorable pour les décisions de stock).

### Plancher de bruit par produit

L'erreur par produit ne peut pas descendre sous **~16 %** avec ce volume de données (simulation de Poisson avec le taux prévu) : l'aléa des petits comptes est incompressible. Pour l'atteindre, il faudrait environ 10 fois plus de ventes par produit. Les niveaux catégorie et magasin, eux, ne sont pas limités par ce plancher.

## 9. Limites

- **Pas d'historique de stock** : un jour sans vente peut être une rupture ou une vraie absence de demande — le modèle ne peut pas les distinguer.
- **Pas de promotions futures** par défaut : si aucune n'est planifiée dans `promotions`, la prévision suppose l'absence de remise. Relancer le job après toute création ou modification de promotion.
- **Produits récents** : peu d'historique → `h_ly_window` / `h_ly_ratio` vides ; le modèle se rabat sur la popularité de la catégorie.
- **Données synthétiques** : un bon score prouve que le pipeline retrouve les règles du générateur, pas qu'il prévoirait correctement une vraie boutique.

## 10. Paramètres

| Paramètre | Valeur | Fichier |
|---|---|---|
| `HORIZON` | 28 j (défaut) | `features/demand.py` |
| `MAX_HORIZON` | 90 j | `features/demand.py` |
| `MIN_HISTORY` | 91 j | `features/demand.py` |
| `WINDOWS` | 7/14/28/56/91/182/364 | `features/demand.py` |
| `n_test` / `n_valid` | 10 / 9 origines | `models/demand.py` |
| `PARAMS` LightGBM | voir le fichier | `models/demand.py` |
| `config.SEED` | 42 | `config.py` |

Paramètres LightGBM principaux :

| Réglage | Valeur |
|---|---|
| `objective` | `poisson` |
| `n_estimators` | 6 000 (max ; arrêt anticipé sur la validation) |
| `learning_rate` | 0,015 |
| `num_leaves` | 63 |
| `min_child_samples` | 200 |
| `reg_lambda` | 5,0 |

## 11. Tests

`uv run pytest tests/test_demand.py` (quelques secondes).

| Test | Ce qu'il vérifie |
|---|---|
| `test_features_ignore_the_future` | Modifier les ventes à partir de D ne change aucune variable (pas de fuite temporelle) |
| `test_origins_have_their_forecast_days_observed` | Les jours prévus sont tous dans les données ; pas < MIN_HISTORY |
| `test_split_is_temporal` | Train / valid / test strictement dans le temps |
| `test_forecast_shape` | 28 lignes × n produits, pas de doublons, quantités ≥ 0, ratio remise > 1 |
| `test_horizon_is_configurable` | --days 7 et --days 30 produisent le bon nombre de lignes |

## 12. Où est le code

```
stockio/
├── features/demand.py          DemandData, load_data, origins, build_rows (35 variables)
├── models/demand.py            PARAMS, fit, evaluate, discount_test, forecast
├── jobs/demand_forecast.py     job bout en bout (entraînement → rapport → DB)
├── plots/demand.py             demand_forecast.png
└── db.py                       write_demand_forecasts (idempotent)
```

Ordre de lecture : `jobs/demand_forecast.py` → `features/demand.py` (`load_data`, `build_rows`) → `models/demand.py` (`fit`, `evaluate`).
