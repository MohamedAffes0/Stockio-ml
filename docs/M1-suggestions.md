# M1 : suggestions de produits pour la page client

Documentation complète du modèle : à quoi il sert, comment il décide, quels paramètres le règlent, comment on le mesure et où il échoue. Les commandes pour préparer les données, entraîner et lancer l'API sont dans [`M1-commandes.md`](M1-commandes.md).

> Les chiffres de ce document sont mesurés sur le jeu de données du projet (dataset CSV de `data/raw/` ou base PostgreSQL), du 1er janvier 2024 au 30 septembre 2026. Ils doivent être revérifiés sur les données de production avant de s'y fier.

## Sommaire
1. [Objectif](#1-objectif)
2. [Principe : la date de coupure](#2-principe--la-date-de-coupure)
3. [Données utilisées](#3-données-utilisées)
4. [Étage 1 : les candidats](#4-étage-1--les-candidats)
5. [Étage 2 : les variables et le modèle](#5-étage-2--les-variables-et-le-modèle)
6. [Comment le modèle est entraîné](#6-comment-le-modèle-est-entraîné)
7. [La liste finale](#7-la-liste-finale)
8. [Consentement, profil partiel, nouveau client](#8-consentement-profil-partiel-nouveau-client)
9. [Suggestions liées au panier](#9-suggestions-liées-au-panier)
10. [L'API](#10-lapi)
11. [Évaluation](#11-évaluation)
12. [Tous les paramètres](#12-tous-les-paramètres)
13. [Tests](#13-tests)
14. [Où est le code](#14-où-est-le-code)

---

## 1. Objectif

Sur la page client, afficher **les produits que le client a le plus de chances d'acheter dans les 30 prochains jours**.

- Pour un **client connu**, on s'appuie sur son historique d'achat (et son profil s'il a consenti).
- Pour un **nouveau client** ou un **visiteur anonyme**, on s'appuie sur le profil fourni, sinon sur les produits populaires et de saison.
- Les suggestions sont **calculées à la demande par une API** (`POST /recommendations`). Elles ne sont pas stockées dans la base.

Le problème est un **classement** : parmi 755 produits, trouver les 20 meilleurs pour un client.

```
755 produits ──[étage 1 : candidats]──> ~190 produits plausibles ──[étage 2 : LightGBM]──> top 20
  (toute la boutique)     (7 sources)                                  (57 variables)
```

On ne note pas les 755 produits pour chaque client : l'étage 1 réduit d'abord la liste, l'étage 2 la classe finement.

## 2. Principe : la date de coupure

Pour apprendre, le modèle doit voir des exemples où l'on connaît la réponse. On les fabrique avec une **date de coupure `D`** placée dans le passé :

```
      historique (jours < D)                 fenêtre de prédiction
 ─────────────────────────────────┬───────────────────────────────────►
                                  D                     D + 30 jours (HORIZON)
   variables calculées ici            étiquette y : le client a-t-il acheté ce produit ici ?
```

- **Variables** : calculées avec les achats strictement antérieurs à `D`.
- **Étiquette** `y` : 1 si le client a acheté le produit entre `D` et `D + 30 jours`, sinon 0.
- **Exemple** : une ligne = un couple (client, produit candidat) à une date `D`.

Seuls le **calendrier** (Ramadan, Aïd, soldes…) et les **promotions planifiées** regardent en avant de `D` : l'admin les connaît à l'avance, ce n'est pas de la triche.

### Pas de fuite temporelle
Une *fuite* est l'usage d'une information postérieure à `D` pour construire une variable ; le score serait alors faussement bon. Trois protections :
1. L'état à la date `D` est calculé avec `events.iloc[: np.searchsorted(day, D)]` : les achats à partir de `D` sont coupés.
2. Une coupure d'entraînement n'est utilisée que si sa fenêtre de 30 jours **se termine avant** le début de la validation.
3. Les tests vérifient chacun de ces points (section 13).

Le dossier `data/raw/ground_truth/`, s'il existe, n'est **jamais lu** par le modèle : il ne sert qu'à contrôler.

### Le « maintenant » des données
La date de prédiction en production est le jour qui suit le dernier achat de la base : **2026-10-01** avec les données actuelles (`data.now_day`).

## 3. Données utilisées

| Table | Ce qu'on en tire |
|---|---|
| `orders`, `order_items` | Les achats : une ligne de commande non annulée = un achat. Les commandes `returned` comptent (elles ont été achetées). |
| `products` | Catégorie, prix actuel, périssable, actif, stock, nom, description, image. |
| `clients` | Sexe, date de naissance, gouvernorat, profession, études, foyer, revenu, `consent_profiling`. |
| `client_interests`, `categories` | Les catégories d'intérêt déclarées. |
| `users` | Date d'inscription (ancienneté). |
| `promotions` | Remise par produit et par période (matrice jour × produit). |
| `calendar_days` | Jour férié, Ramadan, Aïd, rentrée, été, soldes. Le Black Friday est calculé (semaine autour du dernier vendredi de novembre). |
| `carts`, `cart_items` | Le panier en cours, **à la requête seulement** (pour ne pas suggérer ce qui y est déjà). |

Lecture : **la base PostgreSQL** si la variable `DATABASE_URL` est définie, sinon **le dataset** (les CSV de `data/raw/`, un fichier par table) (`stockio/db.py`). Les deux modes donnent les mêmes colonnes ; les dates sont en heure de Tunis, sans fuseau.

## 4. Étage 1 : les candidats

Pour chaque client, on réunit les produits proposés par **7 sources**. Chaque source prend ses `k` meilleurs produits ; l'union fait **~190 candidats** par client (`K_SOURCES`).

| Source | k | Idée | Score utilisé |
|---|---|---|---|
| `repurchase` | 40 | Ce qu'il a déjà acheté, surtout récemment | `log(1 + nb achats) × exp(−jours depuis le dernier / 90)` |
| `copurchase` | 70 | Produits souvent achetés avec les siens | somme, sur son historique, de la similarité de co-achat |
| `category` | 90 | Produits populaires dans ses catégories préférées | affinité de catégorie × popularité 6 mois |
| `svd` | 60 | Goûts cachés (clients proches) | score de la factorisation SVD |
| `trending` | 40 | Ce qui monte, valable pour tous | popularité 30 jours × tendance |
| `seasonal` | 40 | Ce qui se vend à cette période, d'après l'an dernier | ventes de l'an dernier × hausse saisonnière |
| `promo` | 20 | Les promotions de la fenêtre | remise planifiée × popularité 30 jours |

Explications :
- **Co-achats** : on compte les paires de produits dans une même commande, on les normalise (similarité cosinus, `co / √(n_i × n_j)`), puis on les pondère par l'historique du client (`log(1 + nb) × exp(−récence / 120)`).
- **Affinité de catégorie** = part de la catégorie dans ses achats + 0,5 × (1 si la catégorie est un intérêt déclaré). Sans aucun signal, l'affinité est uniforme (1/12).
- **SVD** : factorisation tronquée à **24 composantes** (`SVD_COMPONENTS`) de la matrice client × produit `log(1 + nb achats)`. Deux clients aux achats proches ont des scores proches sur les autres produits.

**Plafond du rappel** : ces candidats contiennent **65 %** des achats réels du mois de test. Même un classement parfait ne dépasserait pas ce chiffre. Les achats d'un mois sont très dispersés dans le catalogue (avec 80 candidats, on n'en retrouvait que 40 %).

En production, seuls les produits **actifs et en stock** peuvent être candidats.

## 5. Étage 2 : les variables et le modèle

Chaque couple (client, produit candidat) reçoit **57 variables**, réparties en 4 familles. Les préfixes : `cp_` couple, `p_` produit, `c_` client, `k_` calendrier.

### Couple client × produit (17)

| Variable | Sens |
|---|---|
| `cp_cnt` | Nombre de fois que le client a acheté ce produit |
| `cp_rec` | Jours depuis le dernier achat de ce produit |
| `cp_gap` | Écart moyen entre ses achats de ce produit (vide si moins de 2) |
| `cp_due` | `cp_rec / cp_gap` : supérieur à 1, le rachat est « en retard » |
| `cp_co` | Score de co-achat avec son historique |
| `cp_svd` | Score de la factorisation SVD |
| `cp_cat_cnt` | Achats du client dans la catégorie du produit |
| `cp_cat90` | Idem, sur les 90 derniers jours |
| `cp_cat_rec` | Jours depuis son dernier achat dans la catégorie |
| `cp_cat_share` | Part de cette catégorie dans ses achats |
| `cp_interest` | 1 si la catégorie est un intérêt déclaré (vide sans profil) |
| `cp_catpop` | Affinité de catégorie × popularité 6 mois du produit |
| `cp_price_gap` | Écart entre le prix du produit et son prix habituel (logarithme) |
| `cp_sex_match` | Adéquation du sexe du client avec le public du produit (vide sans profil) |
| `cp_age_gap` | Écart entre son âge et l'âge moyen des acheteurs du produit |
| `cp_inc_gap` | Écart de revenu avec les acheteurs |
| `cp_hh_gap` | Écart de taille de foyer avec les acheteurs |

### Produit (20)

| Variable | Sens |
|---|---|
| `p_cat` | Catégorie (variable catégorielle, 12 valeurs) |
| `p_logprice`, `p_price_rel` | Prix (log) ; prix par rapport à la médiane de sa catégorie |
| `p_perish` | Périssable ou non |
| `p_pop7`, `p_pop30`, `p_pop90`, `p_pop180` | Nombre d'achats sur les 7, 30, 90, 180 derniers jours |
| `p_pop_all` | Rythme mensuel moyen depuis le début |
| `p_trend` | `(achats 30 j + 1) / (achats 90 j / 3 + 1)` : monte ou baisse |
| `p_ly_cnt`, `p_ly_lift` | Ventes à la même période l'an dernier ; hausse par rapport aux 6 mois d'avant |
| `p_promo_now`, `p_promo_plan`, `p_promo_days` | Remise du jour `D` ; remise maximale sur la fenêtre ; nombre de jours de promotion |
| `p_female`, `p_age`, `p_inc`, `p_hh` | Profil moyen des acheteurs consentants (lissé vers la moyenne générale) |
| `p_nbuyers` | Nombre d'acheteurs consentants |

### Client (12)

| Variable | Sens |
|---|---|
| `c_sex`, `c_age`, `c_inc`, `c_hh`, `c_occ`, `c_edu`, `c_region` | Profil : sexe (1 = femme), âge à la date `D`, revenu (0 à 2), foyer, profession (8 valeurs), études (0 à 5), région (0 nord, 1 centre, 2 sud). **Vides sans consentement.** |
| `c_norders` | Nombre de commandes avant `D` |
| `c_rec` | Jours depuis sa dernière commande |
| `c_basket` | Nombre moyen de lignes par commande |
| `c_tenure` | Jours depuis l'inscription |
| `c_logp` | Prix moyen habituel (log) |

### Calendrier (8)
`k_month`, `k_ram` (part de jours de Ramadan dans la fenêtre), `k_eid_days` (jours avant le prochain Aïd, plafonné à 60), `k_eid`, `k_school` (rentrée), `k_summer`, `k_sales` (soldes), `k_bf` (Black Friday).

### Le modèle : LightGBM
Un ensemble d'arbres de décision qui apprend, à partir de ces 57 variables, la probabilité qu'un client achète un produit. Deux variantes sont essayées et **la validation choisit** :

| Variante | Apprend | Résultat sur la validation (août 2026) |
|---|---|---|
| `binary` (classifieur) | « achète / n'achète pas » | NDCG@10 0,1705, 102 arbres |
| `lambdarank` | l'ordre des produits d'un client | NDCG@10 **0,1726**, 99 arbres — **retenue** |

Les deux variantes sont très proches (écart de 0,002) : le choix peut basculer d'un entraînement à l'autre quand les données changent un peu. Les scores de `lambdarank` ne sont pas des probabilités : ils ne servent qu'à classer les produits d'un même client.

Les valeurs vides (profil absent, produit jamais acheté…) sont gérées nativement par LightGBM : pas besoin de les remplir.

Variables les plus influentes (part du gain) : `cp_rec` 22 %, `cp_cnt` 14 %, `p_pop_all` 11 %, `p_cat` 7 %, `c_norders` 7 %, `cp_due` 5 %. Autrement dit : surtout l'historique du client (quand a-t-il acheté ce produit, combien de fois) et la popularité du produit.

## 6. Comment le modèle est entraîné

Le job `uv run python -m stockio.jobs.recommendations` enchaîne :

1. **Chargement** des données et conversion en tableaux numpy (`load_data`).
2. **Découpe temporelle** (`split_cutoffs`) :

   | Jeu | Coupures | Rôle |
   |---|---|---|
   | Entraînement | 60 coupures, une tous les 15 jours, du 2024-01-15 au 2026-06-18 | Apprendre |
   | Validation | 2026-08-01 | Régler le modèle (choix du type, arrêt anticipé) |
   | Test | 2026-09-01 | Mesure finale, **utilisée une seule fois** |

   Le départ (`FIRST_CUTOFF`) est le 2024-01-15 : première date avec un peu d'historique (14 jours). Un départ plus tardif (jusqu'au 2024-10-01) donne les mêmes scores sur la validation (NDCG@10 entre 0,170 et 0,172) : on garde donc toutes les données.
3. **Fabrication des exemples** (`build_dataset`). Pour chaque coupure : état à `D`, achats réels de la fenêtre, candidats des clients **qui achètent** dans la fenêtre (un client sans achat n'a rien à retrouver), variables, étiquette. Résultat : ~2,8 millions d'exemples d'entraînement dont ~231 000 positifs ; 358 000 en validation.
4. **Négatifs échantillonnés** : il y a environ cent fois plus de non-achats que d'achats. On garde **tous les positifs et 15 % des négatifs** (`NEG_FRACTION`). Conséquence : la perte logarithmique est faussée, d'où le critère suivant.
5. **Entraînement avec arrêt anticipé** : 600 arbres au plus, arrêt si la validation ne progresse plus pendant 40 tours. Critère : la **précision moyenne** (`average_precision`), pas la perte logarithmique.
6. **Effacement aléatoire du profil** (`PROFILE_DROPOUT = (0.5, 0.5)`) : la moitié des clients perd, en moyenne, la moitié de son profil et de ses intérêts. Le modèle apprend ainsi à bien classer quand l'API reçoit peu de paramètres.
7. **Choix du type de modèle** sur le NDCG@10 de la validation.
8. **Mesure sur le test** : modèle contre 5 baselines (section 11).
9. **Modèle final** : réentraîné sur **toutes** les coupures dont la fenêtre est terminée (65, validation et test inclus), avec `nombre d'arbres retenu × 1,1 + 1` = 110 arbres. Ce n'est donc pas exactement le modèle mesuré, c'est l'usage habituel.
10. **Robustesse** : mesure avec profil effacé, et mesure « nouveau client » (section 8), avec le modèle d'**avant** la validation (le modèle final a déjà vu le mois de test).
11. **Sauvegarde** : `models/recommendations-AAAAMMJJ.joblib`, `reports/recommendations_metrics.json`, 3 figures dans `reports/figures/`.

Le fichier du modèle contient : le modèle LightGBM, le type retenu, la liste des 57 variables, la version et la date de fin des données (`trained_until`). L'API refuse un modèle dont la liste de variables diffère du code (il faut alors réentraîner).

Tout est reproductible : graine `config.SEED = 42`.

### Pourquoi la validation et le test sont les derniers mois (et pas un pourcentage tiré au hasard)

Le modèle sert à **prédire l'avenir** : il est entraîné sur le passé et utilisé pour les 30 jours qui suivent. Le test doit reproduire cette situation, donc porter sur la période la plus récente, que le modèle n'a jamais vue.

- Les dates ne sont pas écrites en dur : `split_cutoffs` prend les **deux derniers mois complets** des données (validation, puis test). Elles avancent avec les données. Cela représente environ **6 %** de la période, soit déjà « un petit pourcentage ».
- Un tirage aléatoire (par ligne, par client ou par date) mélangerait le passé et l'avenir : les exemples de test auraient des voisins dans l'entraînement (mêmes clients, mêmes produits, fenêtres de 30 jours qui se chevauchent, même saison). La mesure serait trop optimiste et ne reflèterait pas l'usage réel.
- **Mesure sur ces données** : entraîner avec toutes les autres coupures, y compris celles qui entourent le mois de test, donne un rappel@20 de 0,280 contre 0,274 pour la découpe temporelle (+0,006). L'écart est petit ici parce que les habitudes d'achat du jeu de données sont stables dans le temps ; sur des données réelles (nouveaux produits, tendances, promotions), il serait plus grand.
- Une validation sur un seul mois est bruitée (les deux types de modèle se départagent à 0,002 près). Une piste d'amélioration : moyenner la validation sur plusieurs mois (validation « glissante »).

## 7. La liste finale

Les candidats sont notés, puis `top_list` construit la liste de **20 produits** (`TOP_K`) :

- **6 places réservées** (`DISCOVERY_SLOTS`) aux meilleurs produits que le client n'a **jamais achetés**. Sans cette règle, les rachats occupent toute la liste. La valeur 6 a été choisie sur la validation : le rappel et le NDCG globaux ne baissent pas, la découverte progresse ; au-delà, le rappel global baisse.
- Les 14 autres places vont aux meilleurs scores restants.
- La liste est ensuite triée par score.

En production, sont exclus : produits inactifs, produits en rupture de stock, produits du panier, produits listés dans `exclude_product_ids`.

Le champ `already_bought` de la réponse permet à l'interface d'afficher deux sections : « vos habituels » et « à découvrir ».

## 8. Consentement, profil partiel, nouveau client

**Consentement.** Les variables de profil (sexe, âge, revenu, foyer, profession, études, région, intérêts) ne sont utilisées que si `clients.consent_profiling = TRUE`. Sinon elles sont vides et le modèle se base sur l'historique d'achat. Un test (`test_profile_is_ignored_without_consent`) garde ce comportement ; il a trouvé un vrai défaut en cours de route (`cp_sex_match` traitait les clients sans consentement comme des hommes).

**L'API ne peut pas vérifier le consentement.** Le back-end n'envoie le profil que s'il a le consentement. L'API n'enregistre aucun paramètre reçu.

**Nouveau client / visiteur anonyme.** L'API crée un « client virtuel » sans historique, avec le profil fourni (ou rien). Les mêmes candidats et le même modèle servent : un client sans achat n'est pas un cas particulier. Le résultat repose surtout sur la popularité et la saison.

**Mesures** (test de septembre 2026) :

| Cas | Rappel@20 | NDCG@10 |
|---|---|---|
| Client avec historique, profil complet | 0,275 | 0,162 |
| Idem, la moitié des variables de profil effacées | 0,274 | 0,160 |
| Idem, aucun profil | 0,272 | 0,160 |
| **Nouveau client** (1 468 acheteurs consentants dont on efface l'historique), avec profil | **0,172** | 0,078 |
| Nouveau client, sans profil | 0,161 | 0,068 |
| Popularité seule (même clients) | 0,156 | 0,070 |

À retenir : pour un client qui a un historique, le profil change presque rien ; pour un nouveau client, le profil apporte +10 % de rappel par rapport à la popularité (+3 % sans profil).

## 9. Suggestions liées au panier

Sur la page panier : « **complétez votre panier** ». À partir des produits déjà dans le panier, on propose ceux qui vont avec. Route : `POST /recommendations/cart` (section 10).

### Principe
Pour chaque produit `p`, le score est :

```
score(p) = score personnel M1(client, p)  +  POIDS × similarité de co-achat(panier, p)  +  petit bonus de catégorie
```

- **Score personnel** : la probabilité d'achat du modèle M1 pour ce client (section 5). Il est utile parce que le produit qui manque à un panier est souvent un produit que le client achète régulièrement. Pour un nouveau client ou un anonyme, il repose sur le profil et la popularité.
- **Similarité de co-achat** : calculée à partir des commandes passées (couscous → harissa). C'est la similarité cosinus `co(i, j) / √(n_i × n_j)` entre deux produits, avec `co` le nombre de commandes qui contiennent les deux. Pour un panier de plusieurs produits, on **additionne** les similarités de chacun (les variantes « maximum » et « moyenne » donnent des résultats équivalents ou moins bons).
- **Bonus de catégorie** (0,002 × popularité) : un très léger avantage aux produits des catégories du panier, qui sert aussi à départager les égalités.
- Ne sont jamais proposés : les produits du panier, les produits inactifs ou en rupture, ceux de `exclude_product_ids`.

**Aucun apprentissage supplémentaire.** La similarité est un calcul sur les commandes d'avant la date `D` (aucune fuite : un test le vérifie). Seul le **poids** est choisi par le job d'entraînement sur le mois de validation.

### Pourquoi mélanger les deux scores
Un test sur des commandes réelles a montré que le panier seul est insuffisant (voir le tableau ci-dessous) : il retrouve moins souvent le produit manquant que le seul score personnel. Mélangé au score personnel, il l'améliore nettement.

### Comment c'est mesuré
On prend les vraies commandes du mois d'évaluation qui contiennent au moins 2 produits. Pour chaque produit de la commande, on le **cache**, on utilise les autres comme « panier », et on regarde à quel rang la méthode le retrouve parmi tous les produits (hors panier). Cela donne 7 126 cas en septembre 2026 (test) et 7 375 en août 2026 (validation).

| Méthode | hit@5 | hit@10 | NDCG@10 |
|---|---|---|---|
| Popularité | 0,050 | 0,090 | 0,043 |
| Panier seul (co-achat) | 0,070 | 0,108 | 0,058 |
| Score personnel M1 seul (sans panier) | 0,133 | 0,189 | 0,104 |
| **Mélange (poids 32)** | **0,142** | **0,206** | **0,113** |

*hit@10* : part des cas où le produit caché est dans les 10 premières suggestions. Le mélange gagne +9 % de hit@10 sur le score personnel seul.

**Choix du poids** (validation, août 2026, NDCG@10) : poids 2 → 0,115 ; 4 → 0,115 ; 8 → 0,118 ; 16 → 0,121 ; **32 → 0,124** ; 64 → 0,115 ; 128 → 0,095 ; 256 → 0,079. Un poids trop fort fait perdre le côté personnel. La bonne valeur dépend de l'échelle des scores du modèle retenu (avec `binary`, des probabilités, le meilleur poids était 8) : le job la recherche à chaque entraînement. La mesure du test n'est faite qu'une fois, avec le poids choisi.

### Le champ `related_to_product_id`
Pour chaque suggestion, le produit du panier avec lequel elle est le plus souvent achetée. Il vaut `null` quand le lien est faible (similarité inférieure à **0,015**, environ le 95e centile des similarités non nulles) : l'interface n'affiche « souvent acheté avec … » que lorsqu'il est renseigné. Ce seuil sert à l'affichage ; il ne change pas le classement.

### Limites
- Le score est évalué sur le produit manquant d'une commande déjà passée ; on ne sait pas si le client aurait aimé la suggestion au moment du panier (pas de données de clics).
- Les similarités de co-achat sont faibles en valeur absolue (0,01 à 0,03), parce que les commandes contiennent peu de produits et que les achats sont dispersés : le gain vient surtout du mélange avec le score personnel.
- Les produits très populaires (eau, huile) sont proposés avec presque tous les paniers : le champ `related_to_product_id` les distingue des vrais liens.
- Le panier saisi n'est pas enregistré par l'API (seul le panier stocké en base est lu).

## 10. L'API

Fichiers : `stockio/api/main.py` (requêtes et validation), `stockio/serving/recommender.py` (calcul). Documentation interactive : `http://localhost:8000/docs`.

### Routes

| Route | Rôle |
|---|---|
| `POST /recommendations` | Les suggestions pour la page client |
| `POST /recommendations/cart` | Les produits qui complètent le panier courant (section 9) |
| `GET /health` | Version du modèle, fin des données d'entraînement, date de prédiction |
| `POST /reload` | Relit la base (achats, stock, promotions, calendrier) sans réentraîner |

### Le panier dans les deux routes

| | `POST /recommendations` | `POST /recommendations/cart` |
|---|---|---|
| Rôle | Suggestions générales de la page client | « Complétez votre panier » |
| Produits du panier | **Exclus** : jamais suggérés | **Exclus** : jamais suggérés |
| Effet du panier sur le classement | Aucun | Il oriente la liste : on propose ce qui est souvent acheté avec ces produits (section 9) |
| Panier vide | Suggestions normales | Liste vide, `mode: "empty_cart"` : à l'interface de masquer le bandeau |
| Places de découverte | 6 produits jamais achetés par le client | Non : liste triée par score |
| Champ propre à la route | `already_bought` | `already_bought`, `related_to_product_id`, `cart_product_ids` |

Dans les deux routes, le panier pris en compte est **celui envoyé dans `cart_product_ids`** plus, pour un client connu, **celui enregistré en base** (lu à chaque appel : un produit ajouté au panier disparaît tout de suite des suggestions, sans `/reload`). Les produits en rupture, inactifs ou listés dans `exclude_product_ids` ne sont jamais proposés non plus.

Utilisation conseillée côté interface : appeler `/recommendations` pour les blocs « Pour vous » (accueil, fiche produit…) et `/recommendations/cart` seulement sur la page panier ou après un ajout au panier.

### Paramètres de `POST /recommendations`
Tous sont facultatifs.

| Champ | Type et valeurs | Rôle |
|---|---|---|
| `client_id` | entier | Client connu : son historique est lu. Inconnu : traité comme un nouveau client. |
| `sex` | `F` ou `M` | Profil |
| `age` | 10 à 110 | Profil |
| `occupation` | `etudiant`, `employe`, `fonctionnaire`, `independant`, `ouvrier`, `sans_emploi`, `retraite`, `autre` | Profil |
| `education` | `primaire`, `secondaire`, `baccalaureat`, `licence`, `master`, `doctorat` | Profil |
| `income` | `faible`, `moyen`, `eleve` | Profil |
| `household_size` | 1 à 15 | Profil |
| `governorate` | un des 24 gouvernorats (avec accents) | Profil (région) |
| `interests` | liste d'identifiants de catégories (1 à 12) | Profil |
| `cart_product_ids` | liste d'identifiants de produits | Panier en cours : jamais suggéré |
| `exclude_product_ids` | liste d'identifiants de produits | Autres produits à ne pas suggérer |
| `k` | 1 à 50 (20 par défaut) | Nombre de suggestions |

Une valeur invalide renvoie le code **422** (sexe inconnu, gouvernorat inexistant, catégorie inconnue…).

Pour un **client connu**, son panier enregistré en base (`carts`, `cart_items`) est lu **en direct à chaque appel** et exclu aussi : un produit ajouté au panier disparaît tout de suite des suggestions, sans `/reload`.

### Réponse

```json
{
  "mode": "history",
  "client_id": 45,
  "model_version": "recommendations-20261001",
  "predicted_for": "2026-10-01",
  "items": [
    {"rank": 1, "product_id": 102, "name": "...", "category": "boissons",
     "description": "...", "image_url": "https://...", "unit_price": 1.3,
     "score": 0.21, "already_bought": true}
  ]
}
```

| Champ | Sens |
|---|---|
| `mode` | `history` (client connu avec achats), `profile` (profil fourni ou client consentant sans achat), `anonymous` (rien) |
| `score` | Score de classement. Il sert à comparer des produits entre eux, **ce n'est pas une probabilité calibrée** (les négatifs sont échantillonnés à l'entraînement). |
| `already_bought` | Le client a déjà acheté ce produit |

### `POST /recommendations/cart`
Mêmes paramètres que `POST /recommendations` (le panier se passe dans `cart_product_ids` ; pour un client connu, son panier enregistré en base est ajouté). Un `k` de 6 à 10 convient pour un bandeau « complétez votre panier ».

```json
{
  "mode": "history",
  "client_id": 45,
  "model_version": "recommendations-20261001",
  "predicted_for": "2026-10-01",
  "cart_product_ids": [1, 19],
  "items": [
    {"rank": 1, "product_id": 13, "name": "Harissa Carthage Select 1 kg", "category": "alimentaire",
     "description": "...", "image_url": "https://...", "unit_price": 3.2, "score": 0.31,
     "already_bought": false, "related_to_product_id": 1}
  ]
}
```
- `mode` : comme pour `/recommendations`, ou `empty_cart` quand le panier est vide (ou ne contient que des produits inconnus) : `items` est alors vide, c'est à l'interface de décider quoi afficher.
- `cart_product_ids` : le panier réellement utilisé (celui de la requête plus celui de la base).
- `related_to_product_id` : voir la section 9. Pas de places réservées à la découverte ici : la liste est triée par score.

### Fonctionnement interne
- **Au démarrage** : l'API charge le modèle le plus récent de `models/` (ou le fichier `STOCKIO_MODEL`), lit les tables et calcule l'état à la date de prédiction pour tous les clients (quelques secondes).
- **À chaque requête** (~10 ms) : une ligne de travail, le « client virtuel », est remplie avec l'historique du client connu (ou vide) et le profil reçu ; on génère ~190 candidats, on les note, on construit la liste. Pour un client connu, le résultat est **exactement** celui du calcul par lots (vérifié par un test).
- **Verrou** : la ligne de travail est partagée ; une requête à la fois dans le calcul. Un test vérifie qu'une requête n'influence pas la suivante.
- **`/reload`** reconstruit l'état dans le fond puis le remplace d'un coup : les requêtes ne sont pas bloquées. Il **ne réentraîne pas** : le modèle reste celui chargé au démarrage.

### Variables d'environnement

| Variable | Rôle |
|---|---|
| `DATABASE_URL` | Chaîne de connexion PostgreSQL. Absente : l'API lit les CSV de `data/raw/`. Ne jamais l'écrire dans le dépôt. |
| `STOCKIO_MODEL` | Chemin d'un fichier `.joblib` précis (sinon, le plus récent de `models/`) |
| `STOCKIO_REFRESH_SECONDS` | Relecture automatique de la base toutes les N secondes (0 ou absent : seulement via `/reload`) |

## 11. Évaluation

### Les métriques (`stockio/metrics.py`)
Calculées par client puis moyennées, **uniquement sur les clients qui ont acheté** dans la fenêtre.

| Métrique | Définition |
|---|---|
| **Rappel@20** | Part des produits achetés qui sont dans les 20 suggestions. Le dénominateur n'est pas plafonné : un client qui achète 40 produits ne peut pas dépasser 0,5. |
| **Hit rate@20** | Part des clients pour lesquels on retrouve au moins un achat |
| **NDCG@10** | Comme le rappel, mais un bon produit placé plus haut compte plus (gain `1 / log₂(rang + 1)`, divisé par le meilleur total possible) |
| **MAP@12** | Précision moyenne : récompense aussi l'ordre |
| **Couverture** | Part du catalogue qui apparaît au moins une fois dans les suggestions |

### Les baselines
Méthodes simples sans apprentissage, évaluées sur la **même** date, les **mêmes** clients et les **mêmes** achats réels :
- **Popularité** (6 mois) ;
- **Rachat de l'historique** ;
- **Co-achats** ;
- **Factorisation SVD** ;
- **Catégories préférées**.

### Résultats sur le test (septembre 2026, 2 001 clients acheteurs)

| | Rappel@20 | NDCG@10 | MAP@12 |
|---|---|---|---|
| Popularité | 0,155 | 0,068 | 0,035 |
| Rachat de l'historique (meilleure baseline) | 0,234 | 0,121 | 0,071 |
| **Modèle** | **0,275 (+18 %)** | **0,162 (+34 %)** | **0,098 (+39 %)** |

Hit rate@20 : 61 %. Couverture : 40 % du catalogue.

### Par segment (rappel@20)

| Segment | Clients | Modèle | Meilleure baseline |
|---|---|---|---|
| Tous | 2 001 | **0,275** | 0,234 (rachat) |
| Nouveaux clients (0 commande avant) | 20 | 0,187 | 0,139 |
| 1 à 2 commandes | 176 | 0,188 | 0,185 (rachat) |
| 3 commandes ou plus | 1 805 | 0,284 | 0,240 (rachat) |
| Produits déjà achetés | 1 120 | 0,793 | 0,785 (rachat) |
| **Produits nouveaux pour le client** | 1 835 | **0,090** | **0,120 (popularité)** |

Le segment « nouveaux clients » ne compte que 20 clients : il n'est pas fiable (la mesure « nouveau client » de la section 8 est plus robuste).

### Contrôle de bon sens
Les suggestions reflètent le profil des clients consentants :
- beauté : 16 % des suggestions des femmes, 0,1 % de celles des hommes ;
- santé : 2,2 % des suggestions des 45 ans et plus, 0,04 % des moins de 25 ans ;
- boissons : 30 % pour les moins de 25 ans, 22 % pour les 45 ans et plus.

### Les rapports
- `reports/recommendations_metrics.json` : toutes les valeurs (validation, test, segments, importance, robustesse).
- `reports/figures/` : `recommendations_comparison.png` (modèle contre baselines), `recommendations_segments.png` (par segment), `recommendations_importance.png` (variables les plus influentes).

## 12. Tous les paramètres

| Paramètre | Valeur | Où | Effet si on le change |
|---|---|---|---|
| `HORIZON` | 30 jours | `features/recommendations.py` | Durée de la fenêtre de prédiction. Réentraîner ; les métriques ne sont plus comparables. |
| `K_SOURCES` | 40 / 70 / 90 / 60 / 40 / 40 / 20 | `features/recommendations.py` | Plus de candidats : plafond du rappel plus haut, calcul plus long. |
| `SVD_COMPONENTS` | 24 | `features/recommendations.py` | Finesse des goûts cachés |
| `TOP_K` | 20 | `models/recommendations/ranking.py` | Taille de la liste |
| `DISCOVERY_SLOTS` | 6 | `models/recommendations/ranking.py` | Places garanties aux produits nouveaux pour le client |
| `WEIGHT_GRID` | 2 / 4 / 8 / 16 / 32 / 64 / 128 / 256 | `models/recommendations/cart.py` | Poids essayés pour le panier ; le job garde le meilleur sur la validation (aujourd'hui 32) |
| `CART_WEIGHT` | 8 | `models/recommendations/cart.py` | Poids par défaut si le modèle n'en contient pas |
| `CATEGORY_BONUS` | 0,002 | `models/recommendations/cart.py` | Avantage léger aux catégories du panier |
| `RELATED_MIN_SIM` | 0,015 | `models/recommendations/cart.py` | Seuil d'affichage de `related_to_product_id` |
| `FIRST_CUTOFF` | 2024-01-15 | `models/recommendations/split.py` | Première coupure d'entraînement |
| `NEG_FRACTION` | 0,15 | `models/recommendations/dataset.py` | Part des négatifs gardée |
| `PROFILE_DROPOUT` | (0,5 ; 0,5) | `models/recommendations/dataset.py` | Effacement du profil à l'entraînement |
| `PARAMS` | voir ci-dessous | `models/recommendations/train.py` | Réglages LightGBM |
| Arrêt anticipé | 40 tours | `models/recommendations/train.py` | Patience de l'entraînement |
| `config.SEED` | 42 | `config.py` | Reproductibilité |
| Pas entre coupures | 15 jours | `models/recommendations/split.py` et `jobs/recommendations.py` | Nombre d'exemples d'entraînement |

Réglages LightGBM (`PARAMS`) :

| Réglage | Valeur | Rôle |
|---|---|---|
| `n_estimators` | 600 (max) | Nombre maximum d'arbres |
| `learning_rate` | 0,05 | Pas d'apprentissage |
| `num_leaves` | 63 | Complexité de chaque arbre |
| `min_child_samples` | 100 | Taille minimale d'une feuille (limite le surapprentissage) |
| `subsample` / `subsample_freq` | 0,8 / 1 | Part des exemples tirée à chaque arbre |
| `colsample_bytree` | 0,8 | Part des variables tirée à chaque arbre |
| `reg_lambda` | 5,0 | Régularisation |

Après tout changement de ces valeurs : **réentraîner** (`M1-commandes.md`) et **redémarrer l'API**.

## 13. Tests

`uv run pytest` (≈ 3 secondes). Fichiers : `tests/test_recommendations.py`, `tests/test_cart.py`, `tests/test_api.py`.

| Ce qui est vérifié | Test |
|---|---|
| Les variables ne changent pas si l'on supprime tous les achats à partir de `D` | `test_features_do_not_use_the_future` |
| Les étiquettes viennent uniquement de la fenêtre `[D, D+30)` | `test_labels_come_only_from_the_window` |
| Entraînement, validation et test ne se chevauchent pas | `test_splits_do_not_overlap` |
| Forme et règles de la liste (taille, exclusions, 6 places de découverte) | `test_recommendations_shape_and_rules` |
| Le profil est ignoré sans consentement | `test_profile_is_ignored_without_consent` |
| Formules des métriques sur un petit cas, calculées à la main | `test_ranking_metrics_by_hand` |
| L'API donne exactement le calcul par lots | `test_api_matches_batch_computation` |
| Forme de la réponse, exclusions, produits en stock | `test_output_shape_and_rules` |
| Modes `history`, `profile`, `anonymous` | `test_modes` |
| Les intérêts orientent un nouveau client | `test_interests_steer_new_client_suggestions` |
| Une requête n'influence pas la suivante | `test_requests_do_not_leak_into_each_other` |
| Valeurs invalides refusées (422) | `test_invalid_requests_are_rejected` |
| L'effacement du profil efface bien ce qu'il doit | `test_profile_dropout_masks_only_what_it_says` |
| Les produits du panier ne sont jamais suggérés | `test_cart_products_are_never_suggested` |
| La similarité de co-achat n'utilise pas le futur | `test_similarity_does_not_use_the_future` |
| Les cas d'évaluation cachent un produit d'une vraie commande | `test_cart_cases_hide_one_product_of_a_real_order` |
| Un produit acheté avec le panier passe devant, même moins populaire | `test_cart_score_ranks_bought_together_first` |
| Suggestions de panier : exclusions, lien, panier vide | `test_cart_suggestions` |
| Le panier de la base est fusionné avec celui de la requête | `test_cart_suggestions_use_the_stored_cart` |

## 14. Où est le code

```
stockio/
├── config.py                          chemins, graine, date de début des données
├── db.py                              lecture des tables (PostgreSQL ou CSV), lecture du panier
├── metrics.py                         rappel, NDCG, MAP, couverture
├── features/
│   ├── calendar.py                    calendrier, Black Friday, matrice des promotions
│   ├── profile.py                     codes du profil (profession, revenu, études, région)
│   └── recommendations.py             lecture des données, état à la date D, candidats, 57 variables
├── models/recommendations/
│   ├── split.py                       coupures et découpe temporelle
│   ├── dataset.py                     fabrication des exemples, effacement du profil
│   ├── train.py                       LightGBM (classifieur ou lambdarank), PARAMS
│   ├── ranking.py                     liste finale, places de découverte
│   ├── cart.py                        suggestions liées au panier : score, évaluation, choix du poids
│   ├── baselines.py                   5 baselines
│   └── evaluation.py                  évaluation par segment, profil partiel, nouveau client
├── jobs/recommendations.py            l'entraînement de bout en bout et le rapport
├── plots/recommendations.py           les 3 figures
├── serving/recommender.py             le calcul à la demande (client virtuel, verrou, rechargement)
└── api/main.py                        l'API FastAPI
```

Ordre de lecture conseillé : `jobs/recommendations.py` (la vue d'ensemble), puis `models/recommendations/dataset.py` et `train.py`, puis `features/recommendations.py` (`cutoff_state`, `build_rows`), puis `serving/recommender.py`.
