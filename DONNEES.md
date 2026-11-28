# Données — TP 3-A

> ⚠️ Les URL Kaggle changent. Si un lien est mort, cherche le **nom exact** du jeu de
> données sur kaggle.com. Les alternatives couvrent le même défi pédagogique.

---

## Choix principal — Store Sales, Time Series Forecasting

**Kaggle :** `https://www.kaggle.com/competitions/store-sales-time-series-forecasting`

Chaîne Corporación Favorita, Équateur. 54 magasins × 33 familles de produits,
du 01/01/2013 au 15/08/2017 — environ **3 millions de lignes**.

### Téléchargement

```bash
pip install kaggle
# Déposer kaggle.json dans ~/.kaggle/ (Windows : C:\Users\<toi>\.kaggle\)
kaggle competitions download -c store-sales-time-series-forecasting -p data/data
unzip data/data/store-sales-time-series-forecasting.zip -d data/data
```

Il faut **accepter les règles de la compétition** sur le site avant de pouvoir télécharger.

### Fichiers

| Fichier | Contenu |
|---|---|
| `train.csv` | `date`, `store_nbr`, `family`, `sales`, `onpromotion` |
| `test.csv` | 15 derniers jours, sans `sales` |
| `stores.csv` | ville, état, type, cluster du magasin |
| `oil.csv` | cours quotidien du pétrole — **trous, fréquence irrégulière** |
| `holidays_events.csv` | fériés nationaux, régionaux, locaux, transférés |
| `transactions.csv` | nombre de transactions par magasin et par jour |

### Colonnes clés

| Colonne | Type | Notes |
|---|---|---|
| `date` | date | Quotidien. **Le 25 décembre est absent chaque année** |
| `store_nbr` | entier | 1 à 54 |
| `family` | texte | 33 familles |
| `sales` | flottant | **Peut être fractionnaire** (produits au poids) |
| `onpromotion` | entier | Nombre d'articles en promotion |

### Points d'attention propres à ce jeu

1. Plusieurs magasins **ouvrent après 2013** — leur historique ne commence pas au début.
2. `holidays_events.csv` contient `transferred` : un férié transféré **n'est pas chômé** le
   jour d'origine. Mal traité, c'est une source d'erreur systématique.
3. Un **séisme le 16 avril 2016** perturbe les ventes plusieurs semaines.
4. Les salaires du secteur public sont versés le **15 et le dernier jour du mois** — effet
   net sur les ventes, à encoder.
5. `oil.csv` n'a pas de valeur les week-ends : tout remplissage doit être **décalé** pour
   ne pas utiliser une information non disponible au moment de la prévision.

---

## Alternative 1 — Rossmann Store Sales

**Kaggle :** `https://www.kaggle.com/competitions/rossmann-store-sales`

1 115 magasins, 2013-2015. Plus petit, plus simple, même défi de validation temporelle.
Avantage : les fermetures (`Open = 0`) sont explicites, ce qui simplifie la partie A2.

```bash
kaggle competitions download -c rossmann-store-sales -p data/data
```

---

## Alternative 2 — Walmart Recruiting, Store Sales Forecasting

**Kaggle :** `https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting`

Données **hebdomadaires**, 45 magasins. Plus léger si ta machine peine. La métrique
officielle pondère les semaines de fêtes — bon support pour la partie D4.

---

## Alternative 3 — hors Kaggle

**M5 Forecasting** (`https://www.kaggle.com/competitions/m5-forecasting-accuracy`) si tu
veux le niveau supérieur : 42 840 séries hiérarchiques. Plus lourd, à ne prendre que si la
machine suit.

Ou un jeu que tu construis toi-même à partir d'une source ouverte de ventes ou de
consommation. Dans ce cas, documente la provenance.

---

## Volumétrie et matériel

| Jeu | Taille | RAM conseillée |
|---|---|---|
| Store Sales (Favorita) | ~120 Mo décompressé | 8 Go |
| Rossmann | ~40 Mo | 4 Go |
| Walmart | ~10 Mo | 2 Go |
| M5 | ~450 Mo | 16 Go |

Si tu travailles sur Favorita avec peu de RAM : restreins-toi à **10 magasins et 8
familles** pour développer, puis élargis. Documente cette restriction dans le `README.md`.

---

## Ce qu'il ne faut pas faire

- Ne soumets pas sur Kaggle pour évaluer : **ton protocole de backtesting est l'évaluation**.
  Le classement public utilise un découpage que tu ne contrôles pas.
- Ne verse pas `data/raw/` dans Git. Ajoute-le au `.gitignore` et documente la commande de
  téléchargement dans le `README.md`.
