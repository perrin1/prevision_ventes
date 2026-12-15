"""Les invariants des variables. Ce sont eux que la partie D a payé cher.

Ces tests tournent sur une série synthétique : ils ne demandent ni les données
de Kaggle ni un seul ajustement de modèle. Quelqu'un qui clone le dépôt peut
les lancer tout de suite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ventes import variables as V
from ventes.variables import CLES

HORIZON = 15


@pytest.fixture
def panel() -> pd.DataFrame:
    """Deux séries, 400 jours, des ventes connues et un creux volontaire."""
    dates = pd.date_range("2016-01-01", periods=400, freq="D")
    morceaux = []
    for magasin, famille in ((1, "A"), (2, "B")):
        ventes = np.arange(len(dates), dtype="float64") + magasin
        ventes[100:110] = 0.0          # un creux de dix jours
        morceaux.append(pd.DataFrame({
            "store_nbr": magasin, "family": famille,
            "date": dates, "sales": ventes,
        }))
    return pd.concat(morceaux, ignore_index=True)


def test_panel_complet_ne_laisse_aucun_trou() -> None:
    """`shift` compte des lignes. Sans panel plein, il saute les jours absents."""
    calendrier = pd.date_range("2016-01-01", periods=10, freq="D")
    gardees = pd.DataFrame({"store_nbr": [1], "family": ["A"]})
    # Deux jours manquent au fichier de relevés : le 3 et le 7.
    releves = pd.DataFrame({
        "store_nbr": 1, "family": "A",
        "date": calendrier.delete([2, 6]),
        "sales": 1.0,
    })

    plein = V.panel_complet(releves, gardees, calendrier)

    assert len(plein) == 10
    assert plein["date"].is_monotonic_increasing
    assert plein["sales"].isna().sum() == 2


def test_moyenne_28_ne_contient_pas_le_jour_meme(panel: pd.DataFrame) -> None:
    """L'invariant de D3 : la fenêtre se termine la veille, pas le jour même."""
    sortie = V.ajouter_fenetres(panel)
    serie = sortie[sortie["store_nbr"] == 1].set_index("date")

    jour = pd.Timestamp("2016-06-01")
    attendu = panel.loc[(panel["store_nbr"] == 1)
                        & (panel["date"] < jour)
                        & (panel["date"] >= jour - pd.Timedelta(days=28)),
                        "sales"].mean()

    assert serie.loc[jour, "moyenne_28"] == pytest.approx(attendu)
    # La version fautive vaudrait la moyenne de J-27 à J : elle est différente.
    fautive = panel.loc[(panel["store_nbr"] == 1)
                        & (panel["date"] <= jour)
                        & (panel["date"] > jour - pd.Timedelta(days=28)),
                        "sales"].mean()
    assert serie.loc[jour, "moyenne_28"] != pytest.approx(fautive)


def test_retards_decales_du_bon_nombre_de_jours(panel: pd.DataFrame) -> None:
    sortie = V.ajouter_retards(panel).set_index([*CLES, "date"])
    # Assez tard dans le panel pour que J - 365 y soit encore.
    jour = pd.Timestamp("2017-01-15")

    for k in (1, 7, 14, 21, 365):
        attendu = panel.loc[(panel["store_nbr"] == 1)
                            & (panel["date"] == jour - pd.Timedelta(days=k)),
                            "sales"].iloc[0]
        assert sortie.loc[(1, "A", jour), f"retard_{k}"] == pytest.approx(attendu)


def test_recalage_ramene_la_variable_la_plus_fraiche_a_j_moins_horizon(
        panel: pd.DataFrame) -> None:
    """L'invariant de D1, celui qui valait 11,7 % de faux gain.

    Après recalage, `retard_1_h` au jour J doit valoir la vente du jour
    J − horizon : à l'horizon 15, la veille n'a pas encore eu lieu.
    """
    enrichi = V.ajouter_fenetres(V.ajouter_retards(panel))
    enrichi = V.ajouter_jours_depuis_vente(enrichi)
    recale = V.recaler_sur_origine(enrichi, HORIZON).set_index([*CLES, "date"])

    jour = pd.Timestamp("2016-09-01")
    attendu = panel.loc[(panel["store_nbr"] == 1)
                        & (panel["date"] == jour - pd.Timedelta(days=HORIZON)),
                        "sales"].iloc[0]

    assert recale.loc[(1, "A", jour), "retard_1_h"] == pytest.approx(attendu)
    # Et les colonnes non recalées ne doivent plus exister sous leur ancien nom.
    assert "retard_1" not in recale.columns
    assert "jours_depuis_vente_h" in recale.columns


def test_references_honnetes_a_l_horizon(panel: pd.DataFrame) -> None:
    """`ref_saisonniere` décale de 21 jours, pas de 7.

    À l'horizon 15, le multiple de 7 le plus proche et disponible est 21 :
    J − 7 et J − 14 tombent après l'origine.
    """
    sortie = V.ajouter_references(panel, HORIZON).set_index([*CLES, "date"])
    jour = pd.Timestamp("2016-09-01")

    def vente(decalage: int) -> float:
        return panel.loc[(panel["store_nbr"] == 1)
                         & (panel["date"] == jour - pd.Timedelta(days=decalage)),
                         "sales"].iloc[0]

    assert sortie.loc[(1, "A", jour), "ref_persistance"] == pytest.approx(vente(15))
    assert sortie.loc[(1, "A", jour), "ref_saisonniere"] == pytest.approx(vente(21))
    assert 21 % 7 == 0 and HORIZON <= 21


def test_jours_depuis_vente_ignore_le_jour_decrit(panel: pd.DataFrame) -> None:
    """Elle est décalée d'un jour dès la construction : elle ne peut pas
    connaître le jour qu'elle décrit."""
    sortie = V.ajouter_jours_depuis_vente(panel)
    serie = sortie[sortie["store_nbr"] == 1].reset_index(drop=True)

    # Le creux va des indices 100 à 109 inclus. Au premier jour du creux, la
    # variable vaut 1 : la veille, la série vendait encore.
    assert serie.loc[100, "jours_depuis_vente"] == pytest.approx(1.0)
    assert serie.loc[105, "jours_depuis_vente"] == pytest.approx(6.0)
    # Au premier jour après le creux, elle vaut 11 et non 1.
    assert serie.loc[110, "jours_depuis_vente"] == pytest.approx(11.0)
    assert serie["jours_depuis_vente"].dropna().min() >= 1.0
