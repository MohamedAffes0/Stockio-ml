# M1 : suggestions de produits pour la page client

> Les chiffres sont mesurés sur le dataset du projet (CSV `data/raw/` ou base PostgreSQL), du 1er janvier 2024 au 30 septembre 2026.

Commandes : [M1-commandes.md](M1-commandes.md) · API : [M1-api.md](M1-api.md) · Données : [dataset.md](dataset.md)

## Sommaire
1. [Objectif](#1-objectif)
2. [Principe : la date de coupure](#2-principe--la-date-de-coupure)
3. [Données utilisées](#3-données-utilisées)
4. [Étage 1 : les candidats](#4-étage-1--les-candidats)
5. [Étage 2 : les variables et le modèle](#5-étage-2--les-variables-et-le-modèle)
6. [Entraînement](#6-entraînement)
7. [La liste finale](#7-la-liste-finale)
8. [Consentement, profil partiel, nouveau client](#8-consentement-profil-partiel-nouveau-client)
9. [Suggestions liées au panier](#9-suggestions-liées-au-panier)
10. [Évaluation](#10-évaluation)
11. [Paramètres](#11-paramètres)
12. [Tests](#12-tests)
13. [Où est le code](#13-où-est-le-code)

---

## 1. Objectif

Afficher **les produits que le client a le plus de chances d'acheter dans les 30 prochains jours**.

```
755 produits ──[étage 1 : candidats]──> ~190 produits ──[étage 2 : LightGBM]──> top 20
  (toute la boutique)       (7 sources)                        (57 variables)
```

Calculé à la demande par l'API — pas stocké en base. Voir [M1-api.md](M1-api.md).

## 2. Principe : la date de coupure

```
      historique (jours < D)                 fenêtre de prédiction
 ─────────────────────────────────┬───────────────────────────────────►
                                  D                     D + 30 jours
   variables calculées ici            y = 1 si achat dans cette fenêtre
```

- **Variables** : uniquement les achats avant `D` (coupé par `np.searchsorted`).
- **Pas de fuite** : les coupures d'entraînement ne chevauchent pas la validation ; `data/raw/ground_truth/` n'est jamais lu par le modèle.
- **Date de prédiction en production** : lendemain des dernières données = **2026-10-01** (`data.now_day`).

## 3. Données utilisées

| Table | Ce qu'on en tire |
|---|---|
| `orders`, `order_items` | Achats (non annulés ; `returned` comptent) |
| `products` | Catégorie, prix, périssable, actif, stock |
| `clients` | Profil, `consent_profiling` |
| `client_interests`, `categories` | Catégories d'intérêt déclarées |
| `users` | Date d'inscription |
| `promotions` | Remise jour × produit |
| `calendar_days` | Jours fériés, Ramadan, Aïd, rentrée, soldes |
| `carts`, `cart_items` | Panier en cours (lu à la requête seulement) |

## 4. Étage 1 : les candidats

| Source | k | Score |
|---|---|---|
| `repurchase` | 40 | `log(1+n) × exp(−jours/90)` |
| `copurchase` | 70 | similarité cosinus × historique client |
| `category` | 90 | affinité catégorie × popularité 6 mois |
| `svd` | 60 | factorisation SVD (24 composantes) |
| `trending` | 40 | popularité 30j × tendance |
| `seasonal` | 40 | ventes an dernier × hausse saisonnière |
| `promo` | 20 | remise planifiée × popularité 30j |

Ces 7 sources donnent **~190 candidats** qui contiennent **65 % des achats réels** (plafond du rappel). En production : seuls les produits actifs et en stock sont candidats.

## 5. Étage 2 : les variables et le modèle

**57 variables** pour chaque couple (client, produit candidat). Préfixes : `cp_` couple, `p_` produit, `c_` client, `k_` calendrier.

### Couple client × produit (17)

| Variable | Sens |
|---|---|
| `cp_cnt`, `cp_rec` | Nombre d'achats ; jours depuis le dernier |
| `cp_gap`, `cp_due` | Écart moyen entre achats ; `rec/gap` (> 1 = en retard) |
| `cp_co`, `cp_svd` | Score co-achat ; score SVD |
| `cp_cat_cnt`, `cp_cat90`, `cp_cat_rec`, `cp_cat_share` | Achats dans la catégorie (tout, 90j, récence, part) |
| `cp_interest` | 1 si catégorie d'intérêt déclarée ¹ |
| `cp_catpop` | Affinité catégorie × popularité 6 mois |
| `cp_price_gap` | Écart prix produit / habitude du client (log) |
| `cp_sex_match`, `cp_age_gap`, `cp_inc_gap`, `cp_hh_gap` | Adéquation du profil avec les acheteurs du produit ¹ |

¹ Vide si `consent_profiling = FALSE`.

### Produit (20)
`p_cat`, `p_logprice`, `p_price_rel`, `p_perish`, `p_pop7/30/90/180`, `p_pop_all`, `p_trend`, `p_ly_cnt`, `p_ly_lift`, `p_promo_now/plan/days`, `p_female`, `p_age`, `p_inc`, `p_hh`, `p_nbuyers`.

### Client (12)
`c_sex`¹, `c_age`¹, `c_inc`¹, `c_hh`¹, `c_occ`¹, `c_edu`¹, `c_region`¹, `c_norders`, `c_rec`, `c_basket`, `c_tenure`, `c_logp`.

### Calendrier (8)
`k_month`, `k_ram`, `k_eid_days`, `k_eid`, `k_school`, `k_summer`, `k_sales`, `k_bf`.

### Le modèle : LightGBM

| Variante | NDCG@10 (validation, août 2026) | Retenue |
|---|---|---|
| `binary` (classifieur) | 0,1705 — 102 arbres | — |
| `lambdarank` | **0,1726** — 99 arbres | ✓ |

Les deux sont très proches (écart 0,002) ; le choix peut basculer si les données changent. Les scores ne sont pas des probabilités calibrées.

Variables les plus influentes : `cp_rec` 22 %, `cp_cnt` 14 %, `p_pop_all` 11 %, `p_cat` 7 %, `c_norders` 7 %, `cp_due` 5 %.

## 6. Entraînement

Le job `uv run python -m stockio.jobs.recommendations` enchaîne :

1. Chargement des données.
2. **Découpe temporelle** : train (60 coupures, 2024-01-15 → 2026-06-18, tous les 15 j) · valid 2026-08-01 · test 2026-09-01 (utilisé une seule fois).
3. Fabrication des exemples : ~2,8 M d'exemples, ~231 000 positifs.
4. Négatifs échantillonnés à 15 % ; arrêt anticipé sur la précision moyenne (pas la perte logarithmique, faussée par l'échantillonnage).
5. Effacement aléatoire du profil à l'entraînement (`PROFILE_DROPOUT = (0.5, 0.5)`).
6. Choix du type de modèle sur NDCG@10 de la validation.
7. Mesure sur le test (une seule fois).
8. **Modèle final** : réentraîné sur toutes les coupures terminées (~110 arbres).
9. Sauvegarde : `models/recommendations-AAAAMMJJ.joblib`, rapport et figures.

Le test temporel est préféré au tirage aléatoire : mélanger passé et avenir gonflerait le score d'environ +0,006 de rappel@20.

## 7. La liste finale

- **6 places réservées** (`DISCOVERY_SLOTS`) aux meilleurs produits jamais achetés par le client. Valeur choisie sur la validation : pas de perte de rappel global, amélioration de la découverte. Au-delà de 6, le rappel global baisse.
- Les 14 autres places : meilleurs scores restants.
- Exclus : produits inactifs, en rupture, dans le panier, dans `exclude_product_ids`.
- `already_bought` permet d'afficher « vos habituels » / « à découvrir ».

## 8. Consentement, profil partiel, nouveau client

Variables de profil (¹ ci-dessus) : uniquement si `consent_profiling = TRUE`. **L'API ne vérifie pas le consentement** — c'est le back-end qui ne transmet le profil que s'il l'a. Un test (`test_profile_is_ignored_without_consent`) garde ce comportement ; il a détecté un vrai bug (`cp_sex_match` traitait les clients sans consentement comme des hommes).

| Cas | Rappel@20 | NDCG@10 |
|---|---|---|
| Client avec historique, profil complet | 0,275 | 0,162 |
| Idem, moitié du profil effacée | 0,274 | 0,160 |
| Idem, aucun profil | 0,272 | 0,160 |
| **Nouveau client** (1 468 acheteurs consentants, historique effacé), avec profil | **0,172** | 0,078 |
| Nouveau client, sans profil | 0,161 | 0,068 |
| Popularité seule | 0,156 | 0,070 |

Pour un client avec historique, le profil change presque rien. Pour un nouveau client, le profil apporte +10 % de rappel.

## 9. Suggestions liées au panier

Route `POST /recommendations/cart`. Score :

```
score(p) = score M1(client, p)  +  POIDS × co-achat(panier, p)  +  0,002 × popularité
```

Le panier seul est insuffisant ; mélangé au score personnel, il l'améliore nettement.

| Méthode | hit@5 | hit@10 | NDCG@10 |
|---|---|---|---|
| Popularité | 0,050 | 0,090 | 0,043 |
| Panier seul (co-achat) | 0,070 | 0,108 | 0,058 |
| Score M1 seul | 0,133 | 0,189 | 0,104 |
| **Mélange (poids 32)** | **0,142** | **0,206** | **0,113** |

*7 126 cas, test septembre 2026 : un produit d'une vraie commande est caché, les autres servent de panier.*

Le poids 32 est choisi sur la validation à chaque entraînement. `related_to_product_id` : produit du panier le plus lié à la suggestion (nul si similarité < 0,015).

**Limites** : évalué sur le produit caché d'une commande, pas sur des clics ; liens faibles en valeur absolue (0,01–0,03) ; produits populaires apparaissent avec presque tous les paniers.

## 10. Évaluation

Calculées par client, moyennées sur les **clients qui ont acheté** dans la fenêtre de test.

| Métrique | Définition |
|---|---|
| **Rappel@20** | Part des achats trouvés dans les 20 suggestions |
| **NDCG@10** | Rappel pondéré par le rang (`1/log₂(rang+1)`) |
| **MAP@12** | Précision moyenne |
| **Hit rate@20** | Part des clients avec au moins 1 bonne suggestion |
| **Couverture** | Part du catalogue apparaissant dans les suggestions |

### Résultats (test septembre 2026, 2 001 clients acheteurs)

| | Rappel@20 | NDCG@10 | MAP@12 |
|---|---|---|---|
| Popularité (6 mois) | 0,155 | 0,068 | 0,035 |
| Rachat de l'historique | 0,234 | 0,121 | 0,071 |
| **Modèle** | **0,275 (+18 %)** | **0,162 (+34 %)** | **0,098 (+39 %)** |

Hit rate@20 : 61 %. Couverture : 40 %.

### Par segment (rappel@20)

| Segment | Modèle | Meilleure baseline |
|---|---|---|
| Tous (2 001) | **0,275** | 0,234 (rachat) |
| 1–2 commandes (176) | 0,188 | 0,185 (rachat) |
| 3+ commandes (1 805) | 0,284 | 0,240 (rachat) |
| Produits déjà achetés | 0,793 | 0,785 (rachat) |
| **Produits nouveaux pour le client** | **0,090** | **0,120 (popularité)** ← point faible |

Contrôle de bon sens : beauté 16 % (femmes) / 0,1 % (hommes) ; boissons 30 % (< 25 ans) / 22 % (45+ ans).

## 11. Paramètres

| Paramètre | Valeur | Fichier |
|---|---|---|
| `HORIZON` | 30 j | `features/recommendations.py` |
| `K_SOURCES` | 40/70/90/60/40/40/20 | `features/recommendations.py` |
| `SVD_COMPONENTS` | 24 | `features/recommendations.py` |
| `TOP_K` | 20 | `models/recommendations/ranking.py` |
| `DISCOVERY_SLOTS` | 6 | `models/recommendations/ranking.py` |
| `WEIGHT_GRID` | 2/4/8/16/32/64/128/256 | `models/recommendations/cart.py` |
| `RELATED_MIN_SIM` | 0,015 | `models/recommendations/cart.py` |
| `FIRST_CUTOFF` | 2024-01-15 | `models/recommendations/split.py` |
| `NEG_FRACTION` | 0,15 | `models/recommendations/dataset.py` |
| `PROFILE_DROPOUT` | (0,5 ; 0,5) | `models/recommendations/dataset.py` |
| `PARAMS` LightGBM | voir le fichier | `models/recommendations/train.py` |
| `config.SEED` | 42 | `config.py` |

Après tout changement : **réentraîner** et **redémarrer l'API**.

## 12. Tests

`uv run pytest` (≈ 3 s). Fichiers : `tests/test_recommendations.py`, `tests/test_cart.py`, `tests/test_api.py`.

| Test | Ce qu'il vérifie |
|---|---|
| `test_features_do_not_use_the_future` | Variables calculées avant D seulement |
| `test_labels_come_only_from_the_window` | Étiquettes dans [D, D+30) seulement |
| `test_splits_do_not_overlap` | Train / valid / test disjoints |
| `test_recommendations_shape_and_rules` | Taille, exclusions, 6 slots découverte |
| `test_profile_is_ignored_without_consent` | Profil vide sans consentement |
| `test_ranking_metrics_by_hand` | Formules des métriques |
| `test_api_matches_batch_computation` | API = calcul par lots |
| `test_output_shape_and_rules` | Forme, exclusions, stock |
| `test_modes` | Modes `history` / `profile` / `anonymous` |
| `test_requests_do_not_leak_into_each_other` | Verrou : pas de contamination |
| `test_cart_products_are_never_suggested` | Panier exclu des suggestions |
| `test_similarity_does_not_use_the_future` | Co-achat sans fuite temporelle |
| `test_cart_score_ranks_bought_together_first` | Score panier correct |
| `test_cart_suggestions` | Exclusions, lien, panier vide |
| `test_cart_suggestions_use_the_stored_cart` | Fusion panier requête + base |

## 13. Où est le code

```
stockio/
├── config.py                          chemins, graine
├── db.py                              lecture PostgreSQL ou CSV, panier
├── metrics.py                         rappel, NDCG, MAP, couverture
├── features/
│   ├── calendar.py                    calendrier, Black Friday, promotions
│   ├── profile.py                     codes du profil
│   └── recommendations.py             données, état à D, candidats, 57 variables
├── models/recommendations/
│   ├── split.py                       coupures temporelles
│   ├── dataset.py                     exemples, effacement du profil
│   ├── train.py                       LightGBM, PARAMS
│   ├── ranking.py                     liste finale, DISCOVERY_SLOTS
│   ├── cart.py                        score panier, poids
│   ├── baselines.py                   5 baselines
│   └── evaluation.py                  évaluation par segment
├── jobs/recommendations.py            entraînement bout en bout, rapport
├── plots/recommendations.py           3 figures
├── serving/recommender.py             calcul à la demande, verrou, rechargement
└── api/main.py                        API FastAPI
```

Ordre de lecture : `jobs/recommendations.py` → `models/recommendations/dataset.py` + `train.py` → `features/recommendations.py` → `serving/recommender.py`.
