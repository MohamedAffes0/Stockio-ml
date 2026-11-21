# M5 — Ciblage des coupons par modèle d'uplift

## 1. Objectif

Répondre à la question : **parmi les clients éligibles, lesquels profiteront le plus d'un coupon ?**

L'objectif n'est pas de prédire qui va commander (un client fidèle commandera sans coupon), mais d'estimer l'**effet causal** du coupon sur la décision d'achat. Ce modèle évite d'envoyer des coupons à des clients qui auraient commandé de toute façon.

## 2. Expérience naturelle

Les coupons personnels (`coupons.client_id` non nul) sont distribués chaque mois à **~140 clients** tirés **au hasard** parmi les éligibles. Cette assignation aléatoire permet d'estimer un effet causal sans biais de sélection — c'est une expérience randomisée exploitable.

**32 campagnes** disponibles (2024-02-05 → 2026-09-05, le 5 de chaque mois).

## 3. Définition

- **Traitement (T=1)** : client a reçu un coupon personnel dans la campagne
- **Contrôle (T=0)** : client éligible (≥1 commande antérieure) non sélectionné, sous-échantillonné à 5× le groupe traité
- **Résultat (Y=1)** : commande non annulée dans les **14 jours** suivant `starts_at`
- **Uplift** : P(Y=1 | T=1, X) − P(Y=1 | T=0, X)

ATE brut mesuré : **+21,6 pp** (38 % vs 16 %) — partiellement biaisé par la sélection des clients historiquement actifs.

## 4. Approche : T-learner

```
model_T  : LightGBM entraîné sur les lignes traitées  → P(Y=1 | T=1, X)
model_C  : LightGBM entraîné sur les lignes contrôle → P(Y=1 | T=0, X)
uplift   : model_T.predict(X) − model_C.predict(X)
```

Deux modèles indépendants permettent à chacun d'apprendre la dynamique propre à son groupe.

## 5. Variables

| Variable | Source | Description |
|---|---|---|
| `recency_days` | `orders` | Jours depuis la dernière commande |
| `frequency_90d` | `orders` | Commandes dans les 90 jours précédents |
| `frequency_total` | `orders` | Commandes totales |
| `avg_order_value` | `orders` | Panier moyen |
| `total_spend` | `orders` | Dépenses totales |
| `return_rate` | `orders` | Taux de retour |
| `n_prior_coupons` | `coupons` | Coupons personnels reçus avant ce batch |
| `prior_redemption_rate` | `coupons` + `orders` | Taux d'utilisation des coupons précédents |
| `discount_percent` | `coupons` | Valeur du coupon (10/15/20/25 %) |
| `min_order_amount` | `coupons` | Montant minimum requis (0/50/80) |
| `c_age` | `clients` | Âge au moment du batch (si consentement) |
| `c_sex` | `clients` | Sexe (0=M, 1=F) (si consentement) |
| `c_region` | `clients` | Région géographique 0/1/2 (si consentement) |
| `c_income` | `clients` | Revenu ordinal (si consentement) |
| `cal_eid_days` | `calendar_days` | Jours avant l'Aïd dans la fenêtre de 14 j |
| `cal_ramadan_days` | `calendar_days` | Fraction Ramadan dans la fenêtre |
| `cal_holiday_days` | `calendar_days` | Fraction Aïd / période festive dans la fenêtre |
| `cal_weekend_days` | `calendar_days` | Fraction Black Friday dans la fenêtre |

## 6. Découpe temporelle (dynamique)

```
test   = 2 derniers batches complets   (2026-08-05, 2026-09-05)
valid  = batch précédent               (2026-07-05)
train  = tous les batches antérieurs   (2024-02-05 → 2026-06-05)
```

Calculé dynamiquement depuis `max(starts_at)`, comme pour M4.

## 7. Métriques

- **AUUC** (Area Under the Uplift Curve) : aire entre la courbe Qini du modèle et la baseline aléatoire. AUUC > 0 signifie que le modèle bat le ciblage aléatoire.
- **ATE brut** : différence de taux de conversion traités vs contrôles (biaisé, pour information).
- **Lift top 10 %** : taux de conversion des 10 % de clients avec l'uplift prédit le plus élevé.
- **Baseline** : courbe Qini avec ciblage aléatoire (uplift constant = 0).

## 8. Réponse de l'API `/coupon/candidates`

| Champ | Description |
|---|---|
| `client_id` | Identifiant du client |
| `uplift_score` | Uplift prédit P(T=1,X) − P(T=0,X), entre −1 et 1 |
| `p_treated` | Probabilité de conversion si coupon envoyé |
| `p_control` | Probabilité de conversion naturelle |
| `recency_days` | Jours d'inactivité du client |

Les clients sont triés par `uplift_score` décroissant. Les `k` premiers sont retournés (défaut k=140).

## 9. Limites

- Données synthétiques : les effets appris reflètent les règles du générateur, pas de vrais comportements clients.
- T-learner avec sous-échantillonnage du contrôle : le ratio 5:1 est un compromis entre équilibre et représentativité.
- Variables de coupon (`discount_percent`, `min_order_amount`) sont celles du coupon planifié : changer la valeur du coupon change les scores sans réentraîner.
- Si le calendrier ne couvre pas la période de scoring (après 2026-09-30), les features calendrier tombent à leurs valeurs par défaut (pas d'impact majeur).
