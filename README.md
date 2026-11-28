# Prévision de ventes  Favorita, 2013-2017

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
python -m pip install -e ".[dev]"
```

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

| Notebook | Objet |
|---|---|
| `01_audit.ipynb` | Partie A — audit, sens des zéros, calendrier, critère d'exclusion |

---

## Organisation

```
prevision_ventes/
├── data/
│   ├── raw/           les sept CSV de Kaggle — lecture seule, jamais modifiés
│   ├── interim/       sorties intermédiaires (.parquet)
│   └── processed/     tables prêtes à modéliser
├── src/ventes/
│   └── config.py      chemins, horizon, date de coupure
├── notebooks/         l'analyse et son interprétation
├── app/               tableau de bord Streamlit
├── models/            modèles sérialisés
├── rapports/figures/  figures exportées
└── tests/
```

**Règle tenue dans tout le projet :** `data/raw/` n'est jamais modifié. Une correction
produit un nouveau fichier dans `interim/`.

**Deuxième règle, propre à ce projet :** la date de coupure entre passé et futur est
écrite **une seule fois**, dans `src/ventes/config.py`. Elle vaut `FIN - HORIZON`, soit
le 31 juillet 2017. Une constante recopiée dans plusieurs fichiers finit par diverger,
et une divergence de quelques jours sur une date de coupure ne produit pas d'erreur :
elle produit un bon score.

---

## Résultats — Partie A (préparation)

### A1 — Ce que contient le jeu

| | |
|---|---|
| Période | 2013-01-01 → 2017-08-15 |
| Granularité | magasin × famille × jour |
| Grille | 54 × 33 × 1 684 = 3 000 888, **complète, sans un trou** |
| Jours absents | quatre, et seulement quatre : les **25 décembre** |

La grille est pleine. Conséquence lourde : **aucune absence ne se voit avec `isna()`**.
Tout ce qui manque est déguisé en zéro.

Huit magasins seulement ouvrent après 2013. Le critère naïf — « première vente
postérieure au 1ᵉʳ janvier 2013 » — en annonce **53 sur 54**, parce que le 1ᵉʳ janvier
est férié en Équateur et qu'un seul magasin a ouvert ce jour-là. Un code juste peut
produire un chiffre absurde ; la plausibilité se vérifie à la main.

### A2 — Le sens des zéros

**939 130 lignes valent zéro, soit 31,3 % du jeu.** Quatre situations incompatibles
produisent le même `0.0`. La règle retenue, par priorité croissante :

| Statut | Lignes | Décision |
|---|---|---|
| `ferme` | 241 890 | retiré — prédit par règle, pas par modèle |
| `non_reference` | 251 147 | retiré — avant la première vente de la série |
| `jamais_vendu` | 81 066 | retiré — série vide de bout en bout |
| `retire` | 13 928 | retiré — produit déréférencé en cours de période |
| `zero_actif` | 351 099 | **conservé** |
| `vente` | 2 061 758 | conservé |

**62,6 % des zéros reçoivent ainsi une explication.**

L'inférence « toutes les familles à zéro ⇒ magasin fermé » n'est pas une opinion : elle
est confirmée par `transactions.csv`, un fichier qui ne la connaissait pas. Sur
90 936 couples magasin-jour, **il n'existe pas un seul cas de ventes nulles avec des
passages en caisse enregistrés**. Et la part de familles à zéro par magasin-jour est
nettement bimodale — rien entre 0,90 et 0,99 : le seuil tombe dans un vide.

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

### A3 — Le calendrier

`holidays_events.csv` compte 350 lignes et six types, dont deux ne sont pas des jours
chômés : `Work Day` est un **samedi travaillé** en compensation d'un pont, et `Event`
couvre la Coupe du monde, le Black Friday — et les trente et un jours du **séisme de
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

### A4 — Le critère d'exclusion

Calculé **sur la période d'entraînement uniquement**. Un critère calculé sur tout
l'historique écarterait les séries qui s'éteignent en fin de période — c'est-à-dire
précisément celles qui allaient mal se comporter dans le test. La fuite ne viendrait
alors pas du modèle, mais du critère.

| Seuil | Valeur | Justification |
|---|---|---|
| Ancienneté | ≥ 380 jours | 365 pour le retard `t-365`, plus les 15 jours d'horizon |
| Densité récente | ≥ 5 % de jours vendeurs sur 180 jours | en dessous, une règle fait mieux qu'un modèle |

| | |
|---|---|
| Séries gardées | **1 635** sur 1 782 |
| Séries écartées | 147 — dont 53 jamais vendues, 70 trop récentes, 24 trop creuses |
| **Part des ventes écartées** | **0,223 %** |

Les deux derniers chiffres se lisent ensemble. Écarter 8,2 % du catalogue serait
inquiétant ; écarter 0,2 % du chiffre d'affaires ne l'est pas. **Un critère d'exclusion
se juge en volume vendu, pas en nombre de séries** — c'est le volume qui dit si l'on a
retiré du bruit ou de l'activité.

---

## Données

Corporación Favorita, Équateur — jeu public de la compétition Kaggle
*Store Sales — Time Series Forecasting*. Les données ne sont pas redistribuées ici.
