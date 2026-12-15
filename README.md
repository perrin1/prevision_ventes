# Prévision de ventes Favorita, 2013-2017

Prévision des ventes quotidiennes à **quinze jours**, par magasin et par famille de
produits. 54 magasins × 33 familles × 1 684 jours, soit **3 000 888 relevés** du
1ᵉʳ janvier 2013 au 15 août 2017.

La prévision sert à décider des commandes fournisseurs : une sous-estimation provoque
une rupture, une surestimation une perte sur produit frais. Les deux erreurs ne coûtent
pas la même chose, et ce déséquilibre commande le choix de la métrique.

> **La question centrale de ce travail n'est pas « quel modèle prédit le mieux »
> mais « comment sait-on qu'un modèle prédit bien ».** Sur une série temporelle, un
> protocole d'évaluation mal découpé ne produit pas d'erreur : il produit un excellent
> score, et il est faux.

---

## Prérequis

Python **3.12 ou plus**, 8 Go de RAM.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS : source .venv/bin/activate
```

**Pour reproduire les chiffres de ce README**, versions exactes, celles avec lesquelles
ils ont été produits :

```powershell
python -m pip install -r requirements.txt        # 107 paquets épinglés
python -m pip install -r requirements-dev.txt    # + jupyter, pytest, ruff (181 au total)
python -m pip install -e . --no-deps
```

**Pour développer**, versions compatibles, résolues au jour de l'installation :

```powershell
python -m pip install -e ".[dev]"
```

Les deux ne disent pas la même chose. `pyproject.toml` déclare avec quoi le projet est
**compatible** (`>=`) ; `requirements.txt` déclare avec quoi il a **effectivement
tourné** (`==`). Installer le second et obtenir des chiffres différents de ce README
serait un bug du projet, pas de l'environnement.

Vérifiez avant toute chose :

```powershell
python scripts/verifier.py
```

Il contrôle la version de Python, chaque paquet épinglé, l'empreinte SHA-256 des sept
fichiers de données et la présence des artefacts. Code de sortie 0 si tout concorde.
**Entre « le code tourne » et « le code reproduit les chiffres », il y a l'environnement
et les données : ce script dit lequel des deux a bougé**, avant qu'un écart de résultat
ne soit mis sur le compte du modèle.

## Récupérer les données

Les données ne sont pas versionnées : 120 Mo, et la licence de la compétition
l'interdit. Il faut un compte Kaggle et accepter les règles de la compétition.

```powershell
pip install kaggle
# Jeton d'API : kaggle.com → Settings → API → Create New Token
# puis le déposer dans C:\Users\<vous>\.kaggle\

kaggle competitions download -c store-sales-time-series-forecasting -p data\raw --unzip
```

Sept fichiers doivent apparaître dans `data/raw/` : `train.csv`, `test.csv`,
`stores.csv`, `oil.csv`, `holidays_events.csv`, `transactions.csv`,
`sample_submission.csv`.

## Exécuter l'analyse

```powershell
jupyter notebook notebooks/
```

| Notebook | Objet                                                                      |
|---|----------------------------------------------------------------------------|
| `01_audit.ipynb` | Partie A : audit, sens des zéros, calendrier, critère d'exclusion          |
| `02_analyse.ipynb` | Partie B : décomposition, saisonnalité, promotions, autocorrélation        |
| `03_variables.ipynb` | Partie C : construction et vérification des variables                      |
| `04_validation.ipynb` | **Partie D** : fuite, backtesting glissant, fuite par variables, métriques |
| `05_modelisation.ipynb` | Partie E : références, modèles, réglage, intervalles, MLflow, erreurs      |

Puis, en ligne de commande :

```powershell
python scripts/apport_variable.py        # partie C : l'apport de la variable inventée
python scripts/produire_artefacts.py     # partie F : modèle final, bande, prévisions d'août
streamlit run app/dashboard.py           # partie F : le tableau de bord

pytest -q                                # 25 tests, dont les invariants de D1 et D3
python scripts/verifier.py               # environnement et données conformes au gel
python scripts/geler.py                  # regénère le gel, après un changement voulu
```

---

## Organisation

```
prevision_ventes/
├── data/
│   ├── raw/           les sept CSV de Kaggle : lecture seule, jamais modifiés
│   ├── interim/       sorties intermédiaires (.parquet)
│   └── processed/     tables prêtes à modéliser
├── src/ventes/
│   ├── config.py      chemins, horizon, date de coupure; écrite une seule fois
│   ├── variables.py   construction des variables, recalage sur l'origine
│   ├── matrice.py     du panel à la matrice de modélisation
│   ├── validation.py  plis à origine glissante, métriques, backtest
│   ├── suivi.py       MLflow : le protocole voyage avec les métriques
│   └── prevision.py   modèle final, bande d'incertitude, prévision à 15 jours
├── scripts/           ce qui se lance hors notebook
├── notebooks/         l'analyse et son interprétation
├── app/dashboard.py   tableau de bord Streamlit ; aucun `fit` dedans
├── models/            modèle sérialisé, avec son protocole
├── mlruns/            entrepôt MLflow (SQLite) ; non versionné
├── rapports/figures/  figures exportées
├── tests/             les invariants qui ne doivent pas casser
├── requirements.txt       versions exactes d'exécution (gel)
├── requirements-dev.txt   idem, outils de développement compris
└── data/EMPREINTES.json   SHA-256 des sept fichiers de Kaggle
```

**Règle tenue dans tout le projet :** `data/raw/` n'est jamais modifié. Une correction
produit un nouveau fichier dans `interim/`.

**Deuxième règle, propre à ce projet :** la date de coupure entre passé et futur est
écrite **une seule fois**, dans `src/ventes/config.py`. Elle vaut `FIN - HORIZON`, soit
le 31 juillet 2017. Une constante recopiée dans plusieurs fichiers finit par diverger,
et une divergence de quelques jours sur une date de coupure ne produit pas d'erreur :
elle produit un bon score.

---

## Résultats de la partie A (préparation)

### A1 : Ce que contient le jeu

| |                                                         |
|---|---------------------------------------------------------|
| Période | 2013-01-01 -> 2017-08-15                                |
| Granularité | magasin × famille × jour                                |
| Grille | 54 × 33 × 1 684 = 3 000 888, **complète, sans un trou** |
| Jours absents | quatre, et seulement quatre : les **25 décembre**       |

La grille est pleine. Conséquence lourde : **aucune absence ne se voit avec `isna()`**.
Tout ce qui manque est déguisé en zéro.

Huit magasins seulement ouvrent après 2013. Le critère naïf, « première vente
postérieure au 1ᵉʳ janvier 2013 » en annonce **53 sur 54**, parce que le 1ᵉʳ janvier
est férié en Équateur et qu'un seul magasin a ouvert ce jour-là. Un code juste peut
produire un chiffre absurde ; la plausibilité se vérifie à la main.

### A2 : Le sens des zéros

**939 130 lignes valent zéro, soit 31,3 % du jeu.** Quatre situations incompatibles
produisent le même `0.0`. La règle retenue, par priorité croissante :

| Statut | Lignes | Décision                                     |
|---|---|----------------------------------------------|
| `ferme` | 241 890 | retiré : prédit par règle, pas par modèle     |
| `non_reference` | 251 147 | retiré : avant la première vente de la série  |
| `jamais_vendu` | 81 066 | retiré : série vide de bout en bout           |
| `retire` | 13 928 | retiré : produit déréférencé en cours de période |
| `zero_actif` | 351 099 | **conservé**                                 |
| `vente` | 2 061 758 | conservé                                     |

**62,6 % des zéros reçoivent ainsi une explication.**

L'inférence « toutes les familles à zéro ⇒ magasin fermé » n'est pas une opinion : elle
est confirmée par `transactions.csv`, un fichier qui ne la connaissait pas. Sur
90 936 couples magasin-jour, **il n'existe pas un seul cas de ventes nulles avec des
passages en caisse enregistrés**. Et la part de familles à zéro par magasin-jour est
nettement bimodale, rien entre 0,90 et 0,99 : le seuil tombe dans un vide.

Le témoin a toutefois ses propres trous : 118 magasin-jours portent des ventes positives
sans ligne dans `transactions.csv`, tous regroupés sur les 2, 3 et 4 janvier 2016. C'est
la **conjonction** des deux signaux qui prouve, pas l'absence dans un seul fichier.

Les 351 099 `zero_actif` sont conservés, pour trois raisons : supprimer des lignes au
milieu d'une série casserait les retards `t-1` et `t-7` ; beaucoup de ces zéros sont
prévisibles et le modèle doit savoir les produire ; et les retirer ferait monter la
moyenne apprise, donc sur-commander, donc jeter du produit frais.

*Limite assumée.* Faute de données de stock, une rupture est indiscernable d'une demande
nulle. `sales` mesure ce qui a été **vendu**, pas ce qui était **demandé** : le modèle
apprend les ruptures passées et les reproduira.

### A3 : Le calendrier

`holidays_events.csv` compte 350 lignes et six types, dont deux ne sont pas des jours
chômés : `Work Day` est un **samedi travaillé** en compensation d'un pont, et `Event`
couvre la Coupe du monde, le Black Friday, et les trente et un jours du **séisme de
Manabí**, d'avril à mai 2016. Les verser parmi les fériés apprendrait au modèle qu'un
tremblement de terre est un jour de fête.

Les douze lignes `transferred = True` sont **écartées** : un férié transféré n'a pas été
chômé le jour d'origine. Les douze lignes `Transfer` correspondantes donnent la date
réellement chômée et sont conservées. Mal traité, ce seul point produit 24 erreurs de
calendrier, toutes dans le mauvais sens.

La portée est respectée : `National` vise les 54 magasins, `Regional` les magasins de
l'état concerné, `Local` ceux de la ville. **Résultat : de 78 à 92 jours fériés selon le
magasin.** Un décompte identique partout aurait signalé une jointure incomplète.

Trente-huit dates portent plusieurs fériés, jusqu'à quatre le même jour. La table
calendaire est donc réduite à une ligne par couple *(magasin, date)* **avant** la
jointure, et celle-ci est protégée par `validate="many_to_one"` :
**3 000 888 lignes avant, 3 000 888 après.**

### A4 : Le critère d'exclusion

Calculé **sur la période d'entraînement uniquement**. Un critère calculé sur tout
l'historique écarterait les séries qui s'éteignent en fin de période; c'est-à-dire
précisément celles qui allaient mal se comporter dans le test. La fuite ne viendrait
alors pas du modèle, mais du critère.

| Seuil | Valeur | Justification |
|---|---|---|
| Ancienneté | ≥ 380 jours | 365 pour le retard `t-365`, plus les 15 jours d'horizon |
| Densité récente | ≥ 5 % de jours vendeurs sur 180 jours | en dessous, une règle fait mieux qu'un modèle |

| | |
|---|---|
| Séries gardées | **1 635** sur 1 782 |
| Séries écartées | 147 : dont 53 jamais vendues, 70 trop récentes, 24 trop creuses |
| **Part des ventes écartées** | **0,223 %** |

Les deux derniers chiffres se lisent ensemble. Écarter 8,2 % du catalogue serait
inquiétant ; écarter 0,2 % du chiffre d'affaires ne l'est pas. **Un critère d'exclusion
se juge en volume vendu, pas en nombre de séries** : c'est le volume qui dit si l'on a
retiré du bruit ou de l'activité.

---

## Résultats de la partie B (analyse)

### B1 : Décomposition

**Le modèle est multiplicatif.** La corrélation entre le niveau mensuel d'une série et
son écart-type mensuel vaut **+0,979** : l'amplitude des oscillations grandit avec le
niveau. Deux conséquences qui courent dans tout le projet : on travaille en espace
logarithmique, et une erreur se juge en proportion, pas en unités.

Décomposition STL, part de la variance :

| Série | Tendance | Saisonnier (7 j) | Résidu |
|---|---|---|---|
| grosse : magasin 39, `PRODUCE` | 94,9 % | 1,9 % | 3,1 % |
| médiane : magasin 3, `LADIESWEAR` | 88,6 % | 4,0 % | 7,4 % |
| creuse : magasin 23, `LAWN AND GARDEN` |  |  |  |

La série creuse compte **68 % de zéros** : la décomposition n'y a pas de sens, et c'est
déjà un résultat. Sur les deux autres, la tendance pèse dix à cinquante fois la
saisonnalité hebdomadaire. **Un modèle qui ne capterait que le jour de la semaine
passerait à côté de l'essentiel.**

### B2 : Saisonnalité

Chaque série est ramenée à son propre niveau avant agrégation. Sans cette normalisation,
`PRODUCE` pèserait mille fois `LAWN AND GARDEN` et l'indice ne mesurerait qu'une série.

| Jour | Indice | Mois | Indice |
|---|---|---|---|
| lundi | 93,8 | janvier | 101,4 |
| mardi | 88,5 | juin | 95,7 |
| mercredi | 87,2 | août | **94,4** |
| **jeudi** | **82,4** | novembre | 98,2 |
| vendredi | 89,4 | **décembre** | **111,1** |
| samedi | 122,5 | | |
| **dimanche** | **127,2** | | |

**L'amplitude hebdomadaire (82 → 127, soit 1,54 fois) écrase l'amplitude annuelle
(94 → 111, soit 1,18 fois).** Le jour de la semaine est la variable de calendrier qui
compte ; l'analyse d'erreurs de E6 le confirmera en attribuant **33,5 % de l'erreur²**
au seul dimanche.

L'indice mensuel est calculé sur les **1 005 séries présentes dès le 1ᵉʳ janvier 2014**,
pas sur toutes : un panel qui change de composition d'un mois à l'autre mesure la
composition, pas la saison.

Croisé avec les jours de paie (le 15 et le dernier jour du mois), l'effet est de
**+8,9 % le mardi** et de **−4,7 % le vendredi** : la paie déplace les achats vers le
début de semaine, elle n'en ajoute pas.

### B3 : Promotions

**La colonne `onpromotion` vaut zéro partout avant le 1ᵉʳ avril 2014.** Ce n'est pas une
absence de promotions, c'est une absence de collecte. Toute l'analyse des promotions part
donc de cette date; 1 884 085 lignes, dont 31,7 % en promotion.

| Mesure | Valeur |
|---|---|
| Écart brut avec / sans promotion | **+691,6 %** |
| Effet intra-série, à jour de semaine et mois égaux, médiane | **+23,4 %** |
| Quartiles de l'effet intra-série | q25 +6 %, q75 +66 %, q90 +123 % |
| Séries où l'effet est négatif | 9 % |

**L'écart brut est faux d'un facteur trente.** Les promotions ne tombent pas au hasard :
elles visent les familles à gros volume, et 1 140,8 contre 144,1 compare surtout
`GROCERY I` à `HARDWARE`. L'effet propre, mesuré à l'intérieur de chaque série et à jour
de semaine et mois égaux, vaut **+23,4 %**. L'effet croît avec l'intensité (+14,8 % pour
1–2 articles en promotion, +30,3 % au-delà de 100), mais faiblement : **c'est la présence
d'une promotion qui compte, pas son ampleur.**

### B4 : Autocorrélation

**L'ACF sur niveaux bruts ne dit rien d'utile** : +0,967 au retard 1, +0,519 au retard
28, décroissance régulière, et tout dépasse la bande de confiance (±0,054 pour
n = 1 321). Elle ne mesure que la tendance, déjà identifiée en B1 comme 94,9 % de la
variance.

Sur la série différenciée, la structure apparaît :

| Retard | ACF brute | ACF différenciée | PACF différenciée |
|---|---|---|---|
| 1 | +0,967 | **−0,240** | **−0,241** |
| 2 | +0,949 | −0,008 | −0,070 |
| **7** | +0,872 | **+0,172** | **+0,140** |
| **14** | +0,755 | **+0,162** | +0,114 |
| 15 | +0,732 | −0,064 | +0,004 |
| **21** | +0,637 | **+0,161** | +0,096 |
| 28 | +0,519 | +0,086 | +0,002 |

Les retards **7, 14 et 21** ressortent nettement, le 28 s'efface. Le retard 1 est
**négatif** après différenciation : une forte journée est suivie d'une journée plus
faible, effet de report d'achat. C'est ce tableau qui fixe la liste des retards de la
partie C, et c'est aussi lui qui justifie `ref_saisonniere` à **21 jours** plutôt qu'à
7 : à l'horizon 15, le multiple de 7 le plus proche et disponible est 21.

---

## Résultats de la partie C (variables)

Vingt-cinq variables, construites dans `src/ventes/variables.py`. Les obligatoires :
retards 1, 7, 14, 21 et 365 ; moyennes mobiles **décalées** 7 et 28 jours ; écart-type
mobile 28 jours ; jour de semaine, jour du mois, mois, férié, veille de férié ; promotion,
intensité, promotion de la veille, promotion dans les sept jours.

**Le décalage n'est pas un détail d'implémentation.** `shift(1)` avant `rolling` : la
fenêtre se termine la veille. Sans lui, `moyenne_28` contient la cible du jour même avec
un poids de 1/28, et la partie D3 a mesuré ce que vaut exactement cette négligence.

Et avant tout décalage, le panel doit être **complet**. `shift` compte des **lignes**, pas
des jours. Sans une ligne par série et par jour du calendrier, le 26 décembre irait
chercher le 24 au lieu du 25, qui n'existe pas dans le fichier. C'est la fonction
`panel_complet` qui garantit cette propriété, et tout le reste en dépend.

### La variable inventée : `jours_depuis_vente`

Elle compte les jours consécutifs sans vente qui précèdent le jour J. Elle est décalée
d'un jour dès la construction : elle ne peut donc pas connaître le jour qu'elle décrit 
puis recalée de quatorze jours de plus pour l'horizon 15.

Elle répond à une question qu'aucune autre variable ne pose : **la série était-elle
vivante ?** Un zéro de rupture et un zéro de série éteinte ont la même valeur ; seule la
longueur du creux qui précède les distingue.

> Sa corrélation avec la cible vaut **−0,108**. C'est précisément parce qu'elle est
> faible que le `fillna(0)` qu'elle porte n'est pas une fuite : une variable qui
> connaîtrait le futur serait corrélée bien plus fortement. La partie D3 montre toutefois
> que la corrélation est un mauvais détecteur de fuite : elle n'en a repéré qu'une sur
> trois. Ici, c'est la reconstruction à la main qui a conclu.

**Démonstration à modèle égal** (`scripts/apport_variable.py`) : mêmes cinq plis fixes de
365 jours, mêmes hyperparamètres, mêmes graines, mêmes lignes de test. Un seul changement,
la colonne est retirée.

| | RMSE | MAE | RMSLE |
|---|---|---|---|
| avec `jours_depuis_vente_h` (25 variables) | **269,03** | **68,45** | **0,4168** |
| sans (24 variables) | 270,96 | 68,63 | 0,4187 |
| **apport** | **+0,71 %** | +0,26 % | **+0,46 %** |

| Plis gagnés par le bras « avec » | |
|---|---|
| RMSE | 2/5 |
| MAE | 2/5 |
| **RMSLE** | **4/5** |

Par longueur du creux qui précède le jour utilisé comme origine (la variable vaut 1 quand
la série a vendu la veille de l'origine, et il n'existe aucune ligne à 0) :

| Creux avant l'origine | Lignes | RMSLE avec | RMSLE sans | Apport |
|---|---|---|---|---|
| 1 – 2 jours | 116 568 | 0,4179 | 0,4199 | +0,46 % |
| 3 – 6 jours | 3 458 | 0,4507 | 0,4528 | +0,48 % |
| **7 – 13 jours** | 1 159 | 0,3589 | 0,3618 | **+0,82 %** |
| 14 jours et plus | 1 440 | 0,2526 | 0,2520 | **−0,25 %** |

**L'apport est réel sur la métrique de pilotage et il est petit.** Le signe est constant
sur la RMSLE (4 plis sur 5), et un gain sur les trois premières tranches de creux, avec un
maximum là où la variable porte le plus d'information, les creux de 7 à 13 jours. Mais
0,46 % est du même ordre que le bruit : l'étendue entre plis vaut 36,5 % (D2), et la
recherche d'hyperparamètres de E3 a mesuré que 2,37 % d'écart entre candidats ne survivait
pas à la confirmation.

> **La variable est conservée**, parce que son signe est constant sur la métrique retenue
> et qu'elle ne coûte rien. Mais **l'honnêteté impose de dire que son apport n'est pas
> d'un ordre qui change une décision**, et la partie E6 explique pourquoi aucune variable
> seule ne le pourrait : l'erreur d'entraînement égale l'erreur de test, le modèle est en
> sous-apprentissage, et il faudrait un autre type d'information, pas une colonne de plus.

---

## Résultats de la partie D (le défi central)

### D1 : aléatoire contre temporel, les deux chiffres côte à côte

L'énoncé attend un score magnifique en aléatoire et un score nettement moins bon en
temporel. **Ce n'est pas ce qui s'est produit**, et il a fallu trois expériences pour
comprendre pourquoi.

#### Première mesure : le protocole naïf

Même modèle, mêmes hyperparamètres, mêmes variables.

| Protocole | RMSE | MAE | RMSLE |
|---|---|---|---|
| `train_test_split(shuffle=True)` | **216,47** | 49,86 | 0,7317 |
| Découpe temporelle stricte | **194,10** | 57,55 | 0,4801 |

Le protocole aléatoire est **pire** en RMSE. L'explication n'est pas dans le modèle, elle
est dans les deux populations de test, qui ne sont pas les mêmes :

| Test | Moyenne | Médiane | Maximum |
|---|---|---|---|
| aléatoire | 394,4 | 16 | 21 190 |
| temporel | 497,5 | 38 | 18 340 |

**Ces deux nombres ne sont pas comparables.** Le test aléatoire tire dans tout
l'historique, y compris 2013 où les séries sont plus petites ; le test temporel porte sur
les quinze derniers jours, les plus gros. Comparer deux protocoles en laissant varier la
population de test ne mesure pas le protocole.

#### Deuxième mesure : l'expérience contrôlée

Mêmes **lignes de test exactement**. Seule change la provenance de l'entraînement :
strictement antérieur, ou entrelacé avec le test.

| Entraînement | RMSE | MAE | RMSLE |
|---|---|---|---|
| strictement antérieur | 194,67 | 57,14 | 0,4800 |
| entrelacé avec le test | 194,31 | 56,89 | 0,4814 |
| **écart** | **0,2 %** | **0,4 %** | **−0,3 %** |

**Rien.** Mécaniquement : un arbre ne fait pas de recherche par clé. Avoir la vente du
17 septembre dans une **autre ligne** du jeu d'entraînement ne lui sert à rien, parce
qu'il ne peut pas la retrouver : il ne voit que les colonnes de la ligne qu'il prédit.

#### Troisième mesure : la vraie fuite

C'est ici qu'elle était. **L'écart vient des variables, pas de la découpe.**

| Variables | RMSE | MAE | RMSLE |
|---|---|---|---|
| retards à 1 jour (ce que l'on écrit spontanément) | **194,10** | 57,55 | 0,4801 |
| retards recalés sur l'origine (honnêtes à 15 jours) | **219,72** | 65,29 | 0,5930 |
| **fuite** | **11,7 %** | **11,8 %** | **19,0 %** |

**Le chemin exact de la fuite.** `retard_1` est la vente de la veille. À l'horizon 15,
la veille du jour prédit **n'a pas encore eu lieu** : on prévoit le 15 août depuis le
31 juillet, et la vente du 14 août n'existe pas encore. La découpe temporelle est
pourtant parfaite : le test est bien après l'entraînement. La fuite ne traverse pas la
frontière des dates : **elle est à l'intérieur de chaque ligne de test.**

Importances du modèle qui fuit : `jour_du_mois` 2 462, `mois` 1 856, **`retard_1` 1 635**,
`jour_semaine` 1 541, `store_nbr` 1 353, **`retard_7` 1 308**.

La correction est `recaler_sur_origine`, qui décale toutes les variables d'historique de
`horizon − 1` jours de plus : la plus récente devient celle du jour J moins quinze.

> **La leçon.** Le trou de quinze jours entre entraînement et test protège la **découpe**.
> Il ne protège pas les **variables**. Ce sont deux fuites différentes, et la seconde est
> la seule qui comptait ici.

### D2 : Le backtesting glissant

Cinq plis à origine glissante, trou de 15 jours, fenêtres de test de 15 jours
(24 525 lignes chacune, soit la même population exactement d'un pli à l'autre).

| Pli | Entraînement jusqu'au | Test | RMSE | MAE | RMSLE | jours train |
|---|---|---|---|---|---|---|
| 1 | 2017-05-03 | 05-18 → 06-01 | 241,92 | 70,10 | 0,6297 | 1 580 |
| 2 | 2017-05-18 | 06-02 → 06-16 | **293,41** | 75,20 | 0,6055 | 1 595 |
| 3 | 2017-06-02 | 06-17 → 07-01 | 236,80 | 65,24 | 0,5866 | 1 610 |
| 4 | 2017-06-17 | 07-02 → 07-16 | 240,07 | 65,34 | 0,5768 | 1 625 |
| 5 | 2017-07-02 | 07-17 → 07-31 | **219,72** | 65,19 | 0,5930 | 1 640 |

| | Fenêtre extensible | Fenêtre fixe 365 j |
|---|---|---|
| RMSE moyenne des plis | 246,38 | 255,98 |
| RMSE mise en commun | 247,63 | 257,32 |
| **RMSLE** | 0,5983 | **0,5420 (−9,4 %)** |
| Étendue entre plis | **33,5 %** | 36,5 % |
| Lignes d'entraînement | 2,58 – 2,68 M | 595 140 |
| Durée par pli | 31 – 41 s | **8 – 10 s** |

**Deux chiffres à ne jamais confondre :** la moyenne des RMSE par pli et la RMSE mise en
commun sur toutes les prédictions. Elles diffèrent parce que la seconde pondère les plis
par leur nombre de lignes et parce que la racine n'est pas linéaire.

![Les cinq plis à origine glissante](rapports/figures/d2_plis.png)

**Extensible contre fixe.** La fenêtre fixe oublie 2013–2015 ; or B1 a montré que la
tendance pèse 94,9 % de la variance, et une tendance ancienne est une tendance fausse.
**Elle est retenue pour toute la suite** : avec 8 secondes par pli au lieu de 37, les 55
ajustements de E3 deviennent possibles. Le pli 2 est le pire des deux côtés : ce n'est
pas le protocole, c'est la quinzaine.

**Comparaison avec `TimeSeriesSplit`.** Sur ce jeu, il est **inutilisable**, et pas
seulement imparfait.

| | Origine glissante | `TimeSeriesSplit(n_splits=5)` |
|---|---|---|
| Découpe sur | la **date** | l'**indice de ligne** |
| Période d'entraînement | 2013 → une date de coupure | 2013-01-01 → 2017-07-31 |
| Période de test | la quinzaine suivante | **2013-01-01 → 2017-07-31** |
| Ce qui sépare les plis | le temps | **les magasins** |

Le panel est trié par magasin, puis par famille, puis par date. Couper par indice coupe
donc par magasin : les cinq plis entraînent sur 9, 18, 27, 36 puis 45 magasins et testent
sur 10, 10, 10, 10 puis 9 autres, **sur toute la période, de 2013 à 2017, des deux
côtés**. Il ne reste aucun trou temporel. `gap=` ne sauve rien : il compte lui aussi des
lignes, pas des jours.

### D3 : La fuite par les variables

Quatre variables ajoutées à un modèle de référence propre, plis fixes de 365 jours,
comparaisons appariées.

**La corrélation ne détecte pas les fuites.**

| Variable | Corrélation avec la cible | Fuite réelle |
|---|---|---|
| `moyenne_7_centree` | +0,9524 | oui : contient 3 jours futurs |
| `moyenne_28_non_decalee` | +0,9344 | oui : contient le jour même |
| `moyenne_28_fraiche` (témoin, propre) | +0,9311 | **non** |
| `ventes_normalisees` | **+1,0000** | oui : c'est la cible |

Les trois premières se tiennent en deux centièmes. **La corrélation n'a repéré qu'une
fuite sur trois.** Ce qui l'a repérée, c'est la reconstruction à la main d'une seule
ligne : magasin 39, `PRODUCE`, 15 mars 2017, ventes 1 560,0 :

| Variable | Valeur | Recalcul | Verdict |
|---|---|---|---|
| `moyenne_28_non_decalee` | 1 857,712 | moyenne J−27…J = 1 857,712 | contient J |
| version légitime J−28…J−1 | 1 854,739 | | écart : **0,16 %** |
| `moyenne_7_centree` | 1 974,875 | moyenne J−3…**J+3** | 3 jours futurs |
| `ventes_normalisees` | 1,0240 | (ventes − moyenne) / écart-type | la cible |

**L'écart entre la variable qui fuit et sa version propre vaut 0,16 % sur cette ligne.**
Une fuite ne se voit pas : elle se calcule.

**Table d'attribution** : chaque ligne ajoute une variable à la précédente :

| Modèle | RMSE | RMSLE | Étendue | Gain cumulé |
|---|---|---|---|---|
| référence propre | 257,32 | 0,5420 | 36,5 % |  |
| **+ `moyenne_28_fraiche` (témoin)** | 248,50 | 0,5284 | 31,4 % | **+3,43 %** |
| + `moyenne_28_non_decalee` | 240,71 | 0,5219 | 30,8 % | +6,45 % |
| + `moyenne_7_centree` | 203,23 | 0,4608 | 32,4 % | +21,02 % |
| + `ventes_normalisees` | **125,43** | **0,1502** | **105,8 %** | +51,26 % |

**Le témoin est indispensable.** Sans lui, on attribuerait 6,45 % à la fuite de
`moyenne_28_non_decalee`. Avec lui, on voit que 3,43 % venaient simplement d'une fenêtre
plus fraîche : information légitime. **La fuite pure vaut 248,50 → 240,71, soit 3,2 %.**

Et 3,2 % est **dix fois moins que l'étendue de 33,5 % entre plis** mesurée en D2. Une
fuite subtile ne se détecte pas en regardant un score : elle se noie dans le bruit du
protocole. Seule la comparaison appariée la fait apparaître.

Dernier signal, le plus fiable : `ventes_normalisees` **est** la cible, et pourtant sa
RMSE vaut 125,43, pas 0 : 255 intervalles de discrétisation et 300 arbres ne reproduisent
pas une valeur continue. Mais son MAE tombe de 69,16 à **14,61** et son étendue entre plis
explose à **105,8 %**. **Une fuite grossière se trahit par l'instabilité, pas par la
perfection.**

### D4 : Le choix de la métrique

Six modèles, cinq plis fixes de 365 jours, prédictions mises en commun.

| Modèle | RMSE | MAE | RMSLE | Rangs | Biais |
|---|---|---|---|---|---|
| `ref_persistance` (J−15) | 544,14 | 151,88 | 0,6199 | 6/6/6 | +0,5 % |
| `ref_saisonniere` (J−21) | 386,12 | 99,56 | 0,5736 | 4/4/5 | +1,7 % |
| `ref_moyenne28` | 426,91 | 122,75 | **0,5236** | 5/5/**3** | +0,8 % |
| LightGBM RMSE (L2) | 257,32 | 69,16 | 0,5422 | **2**/3/4 | −0,8 % |
| LightGBM MAE (L1) | **255,65** | **67,01** | 0,4251 | **1**/**1**/2 | −2,8 % |
| LightGBM log1p | 269,03 | 68,45 | **0,4168** | 3/2/**1** | −2,6 % |

**L'inversion est là, et elle est double.** Sur RMSLE, `ref_moyenne28` (0,5236) **bat**
LightGBM L2 (0,5422) : une moyenne mobile à une ligne devance un modèle à 300 arbres.
Et entre les trois LightGBM, le classement change avec la métrique : L2 gagne sur RMSE,
L1 sur MAE, log1p sur RMSLE.

**Pourquoi.** Décomposition de l'erreur par décile de volume :

![Part de l'erreur par décile de volume](rapports/figures/d4_deciles.png)

**Les deux métriques ne regardent pas les mêmes séries.** La RMSE est une mesure du
décile le plus gros, la RMSLE une mesure des déciles creux. Ce ne sont pas deux manières
de mesurer la même erreur, **ce sont deux définitions de ce qui compte**.

Le biais négatif des trois LightGBM a deux causes cumulées. `expm1` d'une moyenne de logs
sous-estime (inégalité de Jensen : `exp(E[log X]) ≤ E[X]`), et une cible L1 vise la
**médiane** d'une distribution asymétrique à droite, donc en dessous de la moyenne.

> **Métrique retenue : la RMSLE**, sous deux conditions explicites. D'abord une
> contrainte de biais nul : la RMSLE récompense la prudence, et la prudence provoque des
> ruptures, qui est l'erreur que l'énoncé dit coûteuse. Ensuite un suivi séparé de la
> RMSE sur le décile 9, parce que piloter à la RMSLE revient à accepter de se tromper là
> où sont 92,6 % des unités vendues. **Le sacrifice est nommé, pas ignoré.**

---

## Résultats de la partie E (modélisation)

### E1 : Les trois références obligatoires

Un piège d'énoncé d'abord. Écrites littéralement, `y[t−1]`, `y[t−7]`, moyenne mobile
arrêtée la veille : les trois références **utilisent des jours qui n'existent pas encore**
à l'horizon 15. Les deux versions ont été mesurées :

| Référence | Version de l'énoncé | Version honnête à 15 jours | Écart |
|---|---|---|---|
| persistance | 501,84 (RMSE) | 544,14 | +7,8 % |
| saisonnière | 343,88 (RMSE) | 386,12 | +10,9 % |
| moyenne 28 | 0,4907 (RMSLE) | 0,5236 | +6,3 % |

Avec la version littérale, `consigne_moyenne28` affiche une RMSLE de **0,4907**, soit
10 % de mieux que LightGBM L2. **Implémenter l'énoncé à la lettre aurait fait « échouer »
la partie E1 pour une raison fausse** : des références qui trichent, pas un modèle
mauvais.

Les références honnêtes font aussi tomber un décompte rassurant. Par pli, LightGBM L2 ne
bat `ref_moyenne28` sur la RMSLE que **1 fois sur 5** ; LightGBM log1p gagne **5/5 sur
les neuf comparaisons**. Par série (1 635 séries), face à la naïve saisonnière :

| Modèle | Séries gagnées (RMSE) | très creuses | creuses | moyennes | grosses | très grosses |
|---|---|---|---|---|---|---|
| LightGBM L2 | 84,0 % | **41,9 %** | 94,8 % | 89,9 % | 96,0 % | 97,6 % |
| LightGBM log1p | **96,5 %** | 99,4 % | 100,0 % | 97,9 % | 96,0 % | **89,3 %** |

Deux échecs en miroir, qui reproduisent exactement les poids par décile de D4.

### E2 : Deux modèles appris

| Modèle | RMSE | MAE | RMSLE |
|---|---|---|---|
| `ref_persistance` | 544,14 | 151,88 | 0,6199 |
| `ref_saisonniere` | 386,12 | 99,56 | 0,5736 |
| `ref_moyenne28` | 426,91 | 122,75 | 0,5236 |
| **Ridge log1p** | **1 110,59** | 212,75 | 0,6283 |
| **LightGBM log1p** | **269,03** | **68,45** | **0,4168** |

**Ridge est battu par les trois références.** +312,8 % de RMSE face à LightGBM. Ce n'est
pas un bug : les deux séries de prédictions sont corrélées à **0,9016**, le modèle
linéaire a donc bien appris la forme. Mais en espace logarithmique, une erreur de 0,3 vaut
±1 unité à un niveau de 3 et ±3 500 à un niveau de 10 000, et la relation entre les
variables et la cible n'est pas linéaire en log : elle est linéaire par morceaux, ce que
les arbres font et qu'une régression ne fait pas.

Deux faits d'ingénierie, à coût comparable (36,1 s contre 65,7 s d'ajustement sur les cinq
plis) : Ridge prédit **1,77 %** de valeurs négatives et monte à **59 212,9** alors que la
cible d'entraînement plafonne à 124 717 ; LightGBM, **0,14 %** de négatifs et un maximum
de **17 820,9**. Un arbre ne sort pas de l'enveloppe de ses feuilles : c'est sa faiblesse
en extrapolation et sa sécurité en production.

### E3 : Recherche d'hyperparamètres dans le backtesting

Onze configurations × cinq plis = 55 ajustements, 39 minutes. **Sélection sur les plis
1 à 3, confirmation sur les plis 4 et 5**, jamais utilisés pour choisir. Un garde-fou
vérifie qu'aucun pli ne dépasse le 31 juillet.

| | Sélection | Confirmation |
|---|---|---|
| gagnant `c05` | **0,4120** | 0,4192 |
| défaut | 0,4150 | 0,4188 |
| **gain annoncé** | **+0,72 %** | |
| **gain réel** | | **−0,10 %** |

| Diagnostic | Valeur |
|---|---|
| Optimisme mesuré sur le gagnant | **+1,74 %** |
| Optimisme du candidat médian | +1,87 % |
| Étendue entre les onze candidats | **2,37 %** |
| Étendue entre les cinq plis du gagnant | **9,61 %** |
| Corrélation sélection / confirmation | **+0,0484** |
| Plis où le gagnant bat le défaut | 3/5 |

**Le bruit vaut quatre fois le signal.** Les candidats se tiennent en 2,37 % quand les
plis d'un même candidat s'écartent de 9,61 %. Et la corrélation entre les deux moitiés du
backtest est **nulle** : le classement de sélection ne prédit pas le classement de
confirmation. Les deux meilleurs en confirmation, `c07` et `c06`, étaient derniers et
septièmes en sélection.

L'optimisme du candidat médian (+1,87 %) dépasse celui du gagnant (+1,74 %) : une partie
de l'écart n'est donc pas de la sur-sélection, c'est que les plis 4 et 5 sont simplement
plus difficiles. **La sur-sélection existe mais elle n'est pas le principal.**

> **Décision : garder la configuration par défaut.** Ajouter des candidats à un objectif
> aussi bruité aggrave l'optimisme sans améliorer le résultat. La partie E6 dira pourquoi
> le réglage ne pouvait rien donner.

### E4 : Intervalles de prévision

Trois méthodes, niveau visé 80 %, plis 2 à 5, calibration sur les plis **antérieurs
uniquement**.

| Méthode | Couverture | Dép. haut | Dép. bas | Largeur | Largeur / niveau | Borne basse = 0 |
|---|---|---|---|---|---|---|
| Régression quantile | 81,46 % | 10,44 % | 8,10 % | 206,19 | **0,40** | 13,92 % |
| Résidus globaux | 80,28 % | 10,31 % | 9,41 % | 484,27 | 0,94 | 7,33 % |
| **Résidus par quintile** | **80,93 %** | 9,77 % | 9,31 % | 223,70 | 0,43 | 10,14 % |

Les trois couvrent 80 %, globalement. **Par quintile de volume, l'une des trois
s'effondre :**

![Couverture réelle par quintile de volume](rapports/figures/e4_couverture.png)

**80,28 % est la moyenne de 64 % et de 97 %.** Des résidus globaux appliquent le même
écart absolu à une série qui vend 2 unités et à une qui en vend 10 000. La couverture
marginale est juste, la conditionnelle est fausse, et c'est la seconde qui intéresse
quelqu'un qui commande pour **une** série.

L'asymétrie des dépassements (10,44 % en haut contre 8,10 % en bas) n'est pas du bruit :
elle vient du biais de **−2,56 %** de la prévision ponctuelle, le même que celui mesuré en
D4. Et la régression quantile produit **13 lignes à quantiles croisés** (0,011 %), borne
basse au-dessus de la borne haute : impossible par construction avec des résidus, puisque
les deux bornes sont le même point décalé.

> **Méthode retenue : les résidus par quintile.** Couverture équivalente, largeur presque
> identique (0,43 contre 0,40), couverture conditionnelle de loin la plus plate, aucun
> croisement possible, et **zéro entraînement supplémentaire** : là où la régression
> quantile demande deux modèles de plus.

### E5 : Suivi des expériences

Vingt-sept exécutions dans un entrepôt MLflow adossé à SQLite (`mlruns/suivi.db`,
artefacts dans `mlartifacts/`) : trois parents et leurs filles pour E1-E2, les onze
candidats de E3, les trois méthodes de E4, puis l'analyse d'erreurs de E6.

Ce que chaque exécution porte en plus de ses hyperparamètres, et c'est le point :

```
horizon · fenêtre (fixe 365 j / extensible) · nombre de plis · test_fin_max
recalage_origine · nombre de variables · cible · filtre de test
```

**Le protocole est un paramètre au même titre que `num_leaves`.** D1 l'a démontré : le
même modèle, variables non recalées, scorait 11,7 % de mieux. Un registre qui
n'enregistrerait que les métriques accumulerait des scores d'apparence comparable et de
nature différente : il industrialiserait le piège de la partie D.

Le `filtre_test` mérite la même attention : E1 teste sur `dropna(REFS)`, E2 sur toutes les
lignes. Deux exécutions du **même** modèle, sur deux populations différentes.

Enfin, chaque exécution porte le commit git, suffixé `-sale` tant que l'arbre de travail
est modifié : un identifiant propre mentirait si le code enregistré n'est pas le code
exécuté.

### E6 : Analyse des erreurs

Modèle LightGBM log1p, 122 625 lignes du backtest, erreur décomposée sur sept axes.
Contrôle : RMSE 269,03, RMSLE 0,4168, biais −2,56 %, identiques à E2 et E4.

**Où est l'erreur.** La part est celle de l'erreur**²**, parce que la RMSE ne s'additionne
pas et que son carré, si.

![Où se concentre l'erreur](rapports/figures/e6_erreur.png)

Quatre familles (`BEVERAGES`, `GROCERY I`, `PRODUCE`, `CLEANING`) portent **94,9 %** de
l'erreur². **Quinze séries sur 1 635, soit 0,92 %, en portent 43,2 %**, et quinze
journées sur soixante-quinze en portent 50,4 %. La seule journée du **dimanche 4 juin
2017** en porte **11,75 %**, avec un biais de −21,6 %.

![Les trois séries les plus coûteuses](rapports/figures/e6_pires_series.png)

**Sous-apprentissage, et non sur-apprentissage.** C'est le résultat décisif :

| Pli | RMSLE train | RMSLE test | Écart |
|---|---|---|---|
| 1 | 0,4137 | 0,4270 | +3,2 % |
| 2 | 0,4122 | 0,4125 | +0,1 % |
| 3 | 0,4113 | 0,4055 | −1,4 % |
| 4 | 0,4111 | 0,3958 | −3,7 % |
| 5 | 0,4105 | 0,4417 | +7,6 % |
| | | **moyenne** | **+1,2 %** |

L'erreur d'entraînement **égale** l'erreur de test. Le modèle est au bout de ce que ces
variables lui permettent d'apprendre. **C'est l'explication de E3** : on n'y réglait pas
un modèle qui sur-apprenait, on remuait un modèle qui plafonnait. Le levier n'est pas
dans les hyperparamètres, il est dans les variables et dans le traitement séparé des
quinze séries coûteuses.

**Le modèle perd contre la règle à une ligne hors promotion.**

| Régime | Lignes | Part de l'erreur² | Niveau | Biais | × naïve |
|---|---|---|---|---|---|
| promotion | 57 900 | **84,55 %** | 1 003,6 | −1,7 % | **0,65** |
| ordinaire | 49 397 | 15,30 % | 90,9 | −13,0 % | **2,10** |
| jour de paie | 3 576 | 0,14 % | 72,3 | −6,9 % | 1,60 |
| férié | 1 011 | 0,01 % | 37,5 | −8,2 % | 1,03 |
| vente nulle | 10 451 | 0,00 % | 0,0 |  | 0,33 |

Sur le régime ordinaire, la RMSE du modèle vaut **2,10 fois** celle de la naïve
saisonnière. Même partage que partout ailleurs : excellent là où il y a du volume, mauvais
là où il n'y en a pas.

**Aucune dégradation avec l'horizon.** La RMSE passe de 270,9 au premier jour du pli à
283,0 au quinzième, corrélation rang/RMSE **−0,289**. C'est la preuve que le recalage de
D1 fonctionne : chaque ligne est à l'horizon 15 **exactement**, et ce qui varie d'un jour
à l'autre est le calendrier, pas la distance à l'origine.

---

## Partie F : Le tableau de bord

```powershell
python scripts/produire_artefacts.py     # une fois : modèle, bande, prévisions
streamlit run app/dashboard.py
```

L'application **ne contient aucun `fit`**. Elle lit six artefacts produits par le script,
et l'un d'eux porte une garantie structurelle : `app_previsions.parquet` **ne contient pas
la colonne `sales`**. La vérité du 1ᵉʳ au 15 août est dans `train.csv`, rien n'empêcherait
techniquement d'en calculer une RMSE et de consommer le test final : le fichier rend cette
erreur impossible plutôt que déconseillée.

**Le cadeau du recalage, encaissé ici.** Pour le 15 août, `retard_1_h` vaut la vente du
31 juillet ; pour le 1ᵉʳ août, celle du 17 juillet. Toutes les variables des quinze jours
à prévoir sont connues à la date de coupure. La prévision est **une seule passe de
`predict`** : pas de récursion qui réinjecte ses propres sorties et accumule ses erreurs
le long de l'horizon. C'est précisément ce que la douleur de D1 achetait.

La bande vient des **quantiles de résidus par quintile**, la méthode retenue en E4 :

| Quintile | Quantile 10 % (log) | Quantile 90 % (log) |
|---|---|---|
| très creuses | −0,6698 | +0,6551 |
| creuses | −0,6802 | +0,6406 |
| moyennes | −0,5015 | +0,4452 |
| grosses | −0,2402 | +0,2687 |
| très grosses | −0,1849 | +0,2083 |

Étant en espace logarithmique, ils sont **multiplicatifs** : ±0,19 sur les très grosses
donne une bande de 0,83× à 1,23×, et ±0,67 sur les très creuses une bande de 0,51× à
1,93×. Une bande relative, pour une erreur relative.

**La vue d'accueil est le magasin 44 / `PRODUCE`**, celui que l'analyse d'erreurs a
désigné : la persistance saisonnière y bat le modèle (1,63 fois sa RMSE), et l'application
l'affiche en toutes lettres. **Un tableau de bord honnête doit pouvoir montrer que le
modèle perd** : sur 57 des 1 635 séries, c'est le cas.

![Magasin 44 / PRODUCE : historique, backtest, prévision](rapports/figures/f_apercu.png)

C'est le tracé que montre l'application, reconstruit par `scripts/figures.py` depuis les
mêmes fichiers. Le trait rouge marque la coupure du 31 juillet : à sa gauche tout est
mesuré, à sa droite rien ne l'est et aucune métrique n'y est affichée. La légende
rappelle qu'une bande à 80 % laisse **un jour sur cinq dehors**.

---

## Gel et reproductibilité

Un résultat de machine learning n'est pas reproductible parce que le code est versionné.
Il l'est quand **quatre** choses sont fixées, et ce projet les fixe toutes les quatre.

### 1. Les graines

`random_state=42`, `bagging_seed=42`, `feature_fraction_seed=42`, et surtout
`deterministic=True` et `force_row_wise=True` : sans ces deux derniers, LightGBM
parallélise ses histogrammes dans un ordre variable et deux exécutions du même code ne
donnent pas le même arbre. Relancer une configuration de E3 doit rendre la métrique **au
dernier chiffre**.

### 2. Les versions

| Fichier | Contenu | Rôle |
|---|---|---|
| `pyproject.toml` | `pandas>=2.2`, … | avec quoi le projet est **compatible** |
| `requirements.txt` | `pandas==3.1.1`, … (107) | avec quoi il a **tourné** |
| `requirements-dev.txt` | les mêmes + outils (181) | idem, notebooks et tests compris |

La fermeture transitive est calculée depuis les paquets installés, **pas** par un
`pip freeze` : l'environnement de travail contient des paquets d'autres projets, et les
embarquer ferait mentir le gel. Les dépendances propres à une plateforme gardent leur
marqueur : `pywin32 ; sys_platform == "win32"`, faute de quoi le verrou échouerait à
l'installation ailleurs que sur la machine du gel.

### 3. Les données

Les données ne sont pas versionnées : 120 Mo, et la licence de la compétition l'interdit.
`data/EMPREINTES.json` porte donc le **SHA-256 et la taille des sept fichiers**. Un
téléchargement Kaggle qui aurait changé entre-temps se verrait immédiatement, au lieu de
produire des chiffres différents sans explication.

### 4. Le protocole

C'est la leçon de la partie D, et c'est celle que l'on oublie. **Le protocole est un
paramètre au même titre que `num_leaves`** : le même modèle, variables non recalées,
scorait 11,7 % de mieux. Chaque exécution MLflow porte donc, en plus de ses
hyperparamètres : horizon, type de fenêtre, nombre de plis, `test_fin_max`,
`recalage_origine`, nombre de variables, cible, filtre de test, et le commit git suffixé
`-sale` si l'arbre de travail est modifié.

### Les tests

```powershell
pytest -q        # 25 tests, quelques secondes, sans les données de Kaggle
```

Ils ne mesurent pas la qualité du modèle ; ils gardent les invariants qui, s'ils cassent,
font retomber le projet dans les pièges de la partie D :

| Test | Ce qu'il empêche |
|---|---|
| `moyenne_28` ne contient pas le jour même | la fuite de D3, 3,2 % de faux gain |
| `retard_1_h` au jour J vaut la vente de J − 15 | la fuite de D1, 11,7 % de faux gain |
| le trou entre train et test vaut exactement l'horizon | une découpe qui se recouvre |
| aucun pli ne dépasse `FIN_TRAIN` | le test final consommé |
| `jours_depuis_vente` ignore le jour décrit | la variable inventée qui tricherait |
| `ref_saisonniere` décale de 21 jours, pas de 7 | une référence qui triche (E1) |
| `app_previsions.parquet` n'a pas de colonne `sales` | la vérité d'août lue par erreur |
| les bornes de la bande ne se croisent jamais | le défaut de la régression quantile (E4) |
| `rmsle` supporte les prédictions négatives | un backtest entier qui rend `nan` |

Les tests qui demandent les artefacts sont **ignorés** et non en échec quand ils sont
absents : quelqu'un qui vient de cloner le dépôt n'a encore rien produit.

### Reprendre le projet de zéro

```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
kaggle competitions download -c store-sales-time-series-forecasting -p data\raw --unzip
python scripts/verifier.py       # doit sortir 0 avant d'aller plus loin
pytest -q
jupyter notebook notebooks/      # 01 à 05, dans l'ordre
python scripts/produire_artefacts.py
streamlit run app/dashboard.py
```

Compter environ **une heure** de calcul au total, dont trente-neuf minutes pour la
recherche d'hyperparamètres de E3, dont la conclusion est de garder la configuration par
défaut. Celui qui veut seulement voir le tableau de bord peut sauter E3 : aucune autre
partie n'en dépend.

---

## Données

Corporación Favorita, Équateur : jeu public de la compétition Kaggle
*Store Sales : Time Series Forecasting*. Les données ne sont pas redistribuées ici.
