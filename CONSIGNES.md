# TP 3-A — Prévision de ventes

**Phase :** 3 — Machine Learning classique · **Tâche :** régression sur séries temporelles
**Outil :** Jupyter puis PyCharm · **Durée estimée :** 12 à 16 h
**Livrable :** dépôt complet + **tableau de bord Streamlit local**

---

## 1. Contexte

Une chaîne de distribution veut prévoir les ventes quotidiennes par magasin et par famille
de produits, à quinze jours. La prévision sert à décider des commandes fournisseurs : une
sous-estimation provoque des ruptures, une surestimation des pertes sur produits frais.

Tu disposes de plusieurs années d'historique, avec les promotions, les jours fériés, et
des variables externes.

---

## 2. Objectifs pédagogiques

1. comprendre pourquoi un `train_test_split` aléatoire est **invalide** sur une série temporelle ;
2. mettre en place un **backtesting glissant** (validation croisée temporelle) ;
3. construire des variables de retard (`lags`), de moyenne mobile et de calendrier **sans fuite** ;
4. comprendre qu'une métrique n'est pas neutre : la RMSLE ne désigne pas le même modèle que la RMSE ;
5. traiter une structure hiérarchique (magasin × famille) ;
6. gérer les ruptures, les zéros structurels et les fermetures ;
7. livrer une prévision **avec intervalles d'incertitude**, pas un chiffre sec.

---

## 3. Le défi central : la validation temporelle

C'est l'erreur la plus répandue du machine learning appliqué, et elle est invisible :
elle ne produit pas de message d'erreur, elle produit un **excellent score**.

### 3.1 — La démonstration obligatoire

Entraîne **exactement le même modèle** deux fois :

| Protocole | Attendu |
|---|---|
| `train_test_split(shuffle=True)` | Score magnifique |
| Découpe temporelle stricte : passé → futur | Score nettement moins bon |

Rapporte les deux chiffres côte à côte dans le `README.md` et **explique mécaniquement**
d'où vient l'écart. Une réponse du type « c'est parce qu'on mélange » ne suffit pas : dis
quelle information du futur fuit, et par quel chemin.

### 3.2 — Le backtesting glissant

Implémente une validation croisée temporelle à au moins **5 plis**, de type origine
glissante : chaque pli entraîne sur tout le passé disponible et teste sur la fenêtre
suivante. Compare avec `TimeSeriesSplit` de scikit-learn et explique la différence entre
fenêtre **extensible** et fenêtre **glissante de taille fixe**.

### 3.3 — La fuite par les variables

Tes variables dérivées peuvent fuir même avec une découpe temporelle correcte :

- une moyenne mobile centrée utilise le futur ;
- une normalisation calculée sur l'ensemble du jeu utilise le futur ;
- un encodage de cible calculé avant la découpe utilise le futur ;
- un `fillna` par la moyenne globale utilise le futur.

**Trouve-en au moins trois dans ton propre code**, documente-les, corrige-les, et montre
l'effet sur le score. Cette partie est notée : on évalue ta capacité à auditer ton travail.

### 3.4 — La métrique change le gagnant

Évalue tes modèles avec **RMSE**, **MAE** et **RMSLE**. Le classement n'est pas le même.

- **D1.** Produis le tableau modèles × métriques.
- **D2.** Identifie un couple de modèles dont l'ordre s'inverse selon la métrique.
- **D3.** Explique pourquoi : que pénalise la RMSLE que la RMSE ignore, et dans quel sens ?
- **D4.** Choisis **une** métrique pour le pilotage, et justifie-la par le coût métier
  (rupture contre perte sur produit frais).

> ⚠️ Un rendu qui ne présente qu'une métrique ou qui utilise une découpe aléatoire est
> plafonné à 12 sur 20.

---

## 4. Consignes

### Partie A — Préparation (4 points)

- **A1.** Audit : période couverte, granularité, complétude par magasin et par famille.
- **A2.** Les zéros : distingue **rupture de stock**, **produit non référencé** et
  **magasin fermé**. Les trois se traitent différemment ; explique ton choix.
- **A3.** Jours fériés et événements : intègre-les comme variables.
- **A4.** Séries trop courtes ou trop creuses : définis un critère d'exclusion et
  documente combien de séries tu écartes.

### Partie B — Analyse (3 points)

- **B1.** Décomposition tendance / saisonnalité / résidu sur trois séries représentatives.
- **B2.** Saisonnalité hebdomadaire et annuelle : quels jours, quels mois ?
- **B3.** Effet des promotions : quantifie l'écart moyen et sa dispersion.
- **B4.** Autocorrélation (ACF, PACF) : quels retards sont informatifs ?

### Partie C — Variables (3 points)

Au moins **huit** variables, dont obligatoirement :

- retards `t-1`, `t-7`, `t-14`, `t-365` ;
- moyennes mobiles **décalées** 7 et 28 jours ;
- écart-type mobile 28 jours ;
- variables de calendrier : jour de semaine, jour du mois, mois, férié, veille de férié ;
- indicateur de promotion et promotion décalée.

Plus **une variable de ton invention**, avec démonstration de son apport à modèle égal.

### Partie D — Le défi central (3 points)

Les points 3.1 à 3.4 ci-dessus.

### Partie E — Modélisation (5 points)

- **E1.** Trois **références obligatoires** avant tout modèle appris : persistance naïve
  (`y[t] = y[t-1]`), persistance saisonnière (`y[t] = y[t-7]`), moyenne mobile.
  **Un modèle qui ne bat pas ces références ne vaut rien** — et il arrive que ce soit le cas.
- **E2.** Au moins deux modèles appris, dont un à gradient boosté (LightGBM ou XGBoost).
- **E3.** Recherche d'hyperparamètres **à l'intérieur** du backtesting, jamais sur le test final.
- **E4.** Intervalles de prévision : quantiles (régression quantile) ou résidus empiriques.
- **E5.** Suivi des expériences avec **MLflow** : paramètres, métriques, artefacts.
- **E6.** Analyse d'erreurs : quelles séries sont mal prédites, et pourquoi ?

### Partie F — Application locale (2 points)

Tableau de bord **Streamlit** permettant de :

- choisir un magasin et une famille ;
- afficher l'historique et la prévision à 15 jours **avec bande d'incertitude** ;
- afficher les métriques du backtesting pour cette série ;
- comparer la prévision du modèle à la persistance saisonnière.

```bash
streamlit run app/dashboard.py
```

---

## 5. Barème

| Partie | Points |
|---|---|
| A — Préparation | 4 |
| B — Analyse | 3 |
| C — Variables | 3 |
| **D — Défi central** | **3** |
| E — Modélisation | 5 |
| F — Application locale | 2 |
| **Total** | **20** |

---

## 6. Pièges secondaires

1. Certains magasins **ouvrent en cours de période**. Leur historique antérieur n'est pas
   « zéro vente », il n'existe pas.
2. Un événement exceptionnel (séisme de 2016 dans le jeu Favorita) perturbe plusieurs
   semaines. Le garder ou l'écarter change la tendance apprise — décide et justifie.
3. Les prix du pétrole fournis sont à **fréquence différente** et comportent des trous :
   un `ffill` naïf introduit une fuite si tu ne décales pas.
4. La hiérarchie magasin × famille crée des séries **très creuses** : agréger avant de
   prédire donne parfois un meilleur résultat que prédire puis agréger. Teste les deux.

---

## 7. Pour aller plus loin

- Réconciliation hiérarchique (bottom-up, top-down, MinT).
- Compare à un modèle classique : SARIMAX ou Prophet. Souvent compétitif, parfois meilleur.
- Mesure le **coût métier** de tes erreurs, pas seulement l'erreur statistique : combien de
  ruptures, combien de pertes, en unités.
