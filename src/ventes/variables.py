"""Construction des variables explicatives.

"""

from __future__ import annotations

import numpy as np
import pandas as pd

CLES = ["store_nbr", "family"]
RETARDS = (1, 7, 14, 21, 365)
FENETRES = (7, 28)


def panel_complet(releves: pd.DataFrame, gardees: pd.DataFrame,
                  calendrier: pd.DatetimeIndex) -> pd.DataFrame:
    """Une ligne par série et par jour du calendrier, sans trou.

    Indispensable avant tout décalage : `shift` compte des LIGNES.
    Sans cette étape, le 1er janvier irait chercher le 26 décembre
    au lieu du 25, qui n'existe pas dans le fichier.
    """
    cadre = gardees.merge(pd.DataFrame({"date": calendrier}), how="cross")
    plein = cadre.merge(releves, on=[*CLES, "date"], how="left")
    return plein.sort_values([*CLES, "date"]).reset_index(drop=True)


def ajouter_retards(df: pd.DataFrame) -> pd.DataFrame:
    sortie = df.copy()
    ventes = sortie.groupby(CLES, observed=True)["sales"]
    for k in RETARDS:
        sortie[f"retard_{k}"] = ventes.shift(k)
    return sortie


def ajouter_fenetres(df: pd.DataFrame) -> pd.DataFrame:
    """Moyennes et écart-type mobiles DÉCALÉS.

    `shift(1)` avant `rolling` : la fenêtre se termine la veille.
    Sans le décalage, elle contient la cible du jour même.
    """
    sortie = df.copy()
    ventes = sortie.groupby(CLES, observed=True)["sales"]

    for f in FENETRES:
        sortie[f"moyenne_{f}"] = ventes.transform(
            lambda s, f=f: s.shift(1).rolling(f, min_periods=max(2, f // 2)).mean()
        )
    sortie["ecart_type_28"] = ventes.transform(
        lambda s: s.shift(1).rolling(28, min_periods=14).std()
    )
    return sortie


def ajouter_calendrier(df: pd.DataFrame) -> pd.DataFrame:
    sortie = df.copy()
    jours = sortie["date"]
    sortie["jour_semaine"] = jours.dt.day_of_week
    sortie["jour_du_mois"] = jours.dt.day
    sortie["mois"] = jours.dt.month
    sortie["jour_de_paie"] = (jours.dt.day == 15) | jours.dt.is_month_end
    return sortie


def ajouter_promotions(df: pd.DataFrame) -> pd.DataFrame:
    """Le calendrier promotionnel est DÉCIDÉ à l'avance.

    `onpromotion` du jour même est donc disponible au moment de prévoir :
    ce n'est pas une fuite, c'est une variable connue. On le documente,
    parce que la règle générale dit l'inverse.
    """
    sortie = df.copy()
    promo = sortie["onpromotion"].fillna(0)
    sortie["en_promo"] = promo > 0
    sortie["intensite_promo"] = np.log1p(promo)

    groupe = sortie.groupby(CLES, observed=True)["onpromotion"]
    sortie["promo_veille"] = groupe.shift(1).fillna(0) > 0
    sortie["promo_7j"] = groupe.transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).max()
    ) > 0
    return sortie


def ajouter_jours_depuis_vente(df: pd.DataFrame) -> pd.DataFrame:
    """VARIABLE INVENTÉE
    """
    sortie = df.copy()
    vendu = sortie["sales"].fillna(0) > 0
    bloc = vendu.groupby([sortie["store_nbr"], sortie["family"]],
                         observed=True).cumsum()
    rang = sortie.groupby([*CLES, bloc], observed=True).cumcount()
    sortie["jours_depuis_vente"] = (
        rang.groupby([sortie["store_nbr"], sortie["family"]], observed=True)
        .shift(1) + 1
    )
    return sortie


def enrichir(releves: pd.DataFrame, gardees: pd.DataFrame,
             calendrier: pd.DatetimeIndex) -> pd.DataFrame:
    plein = panel_complet(releves, gardees, calendrier)
    plein = ajouter_retards(plein)
    plein = ajouter_fenetres(plein)
    plein = ajouter_calendrier(plein)
    plein = ajouter_promotions(plein)
    return ajouter_jours_depuis_vente(plein)


def enrichir_avec_fuite(df: pd.DataFrame) -> pd.DataFrame:
    """Les mêmes variables, écrites comme on les écrit spontanément.

    """
    sortie = df.copy()
    ventes = sortie.groupby(CLES, observed=True)["sales"]

    sortie["moyenne_7_centree"] = ventes.transform(
        lambda s: s.rolling(7, center=True, min_periods=2).mean()
    )
    sortie["moyenne_28_non_decalee"] = ventes.transform(
        lambda s: s.rolling(28, min_periods=14).mean()
    )
    moyenne = sortie["sales"].mean()
    ecart = sortie["sales"].std()
    sortie["ventes_normalisees"] = (sortie["sales"] - moyenne) / ecart
    return sortie

HISTORIQUE = ("retard_1", "retard_7", "retard_14", "retard_21", "retard_365",
              "moyenne_7", "moyenne_28", "ecart_type_28", "jours_depuis_vente")


def recaler_sur_origine(df: pd.DataFrame, horizon: int) -> pd.DataFrame:

    colonnes = [c for c in HISTORIQUE if c in df.columns]
    recule = df.groupby(CLES, observed=True)[colonnes].shift(horizon - 1)
    return df.drop(columns=colonnes).join(recule.add_suffix("_h"))

def ajouter_references(df: pd.DataFrame, horizon: int) -> pd.DataFrame:

    sortie = df.copy()
    ventes = sortie.groupby(CLES, observed=True)["sales"]
    sortie["ref_persistance"] = ventes.shift(horizon)
    sortie["ref_saisonniere"] = ventes.shift(
        7 * int(np.ceil(horizon / 7))          # 21 pour horizon = 15
    )
    sortie["ref_moyenne28"] = ventes.transform(
        lambda s: s.shift(horizon).rolling(28, min_periods=14).mean()
    )
    return sortie

def ajouter_references_consigne(df: pd.DataFrame) -> pd.DataFrame:
    """Les formules LITTÉRALES de l'énoncé : y[t-1] et y[t-7].

    """
    sortie = df.copy()
    ventes = sortie.groupby(CLES, observed=True)["sales"]
    sortie["consigne_persistance"] = ventes.shift(1)
    sortie["consigne_saisonniere"] = ventes.shift(7)
    sortie["consigne_moyenne28"] = ventes.transform(
        lambda s: s.shift(1).rolling(28, min_periods=14).mean()
    )
    return sortie
