"""Les garanties portées par les artefacts livrés au tableau de bord.

Ces tests demandent que `python scripts/produire_artefacts.py` ait tourné.
Sans artefacts ils sont ignorés, pas en échec : quelqu'un qui vient de cloner
le dépôt n'a encore rien produit.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from ventes import config, prevision

ARTEFACTS = (prevision.APP_PREVISIONS, prevision.APP_BACKTEST,
             prevision.APP_HISTORIQUE, prevision.APP_SERIES, prevision.APP_META)

besoin_artefacts = pytest.mark.skipif(
    not all(f.exists() for f in ARTEFACTS),
    reason="lancer d'abord `python scripts/produire_artefacts.py`")


@pytest.fixture(scope="module")
def previsions() -> pd.DataFrame:
    return pd.read_parquet(prevision.APP_PREVISIONS)


@besoin_artefacts
def test_la_verite_d_aout_n_est_pas_dans_le_fichier(previsions: pd.DataFrame) -> None:
    """La garantie structurelle de la partie F.

    La vérité du 1ᵉʳ au 15 août est dans `train.csv` et rien n'empêcherait
    d'en calculer une RMSE. L'absence de la colonne rend l'erreur impossible
    plutôt que déconseillée.
    """
    assert "sales" not in previsions.columns
    assert set(previsions.columns) == {
        "store_nbr", "family", "date", "quintile", "prevu", "bas", "haut", "naive"}


@besoin_artefacts
def test_la_prevision_couvre_exactement_l_horizon(previsions: pd.DataFrame) -> None:
    debut = pd.Timestamp(config.FIN_TRAIN + dt.timedelta(days=1))
    assert previsions["date"].nunique() == config.HORIZON
    assert previsions["date"].min() == debut
    assert previsions["date"].max() == pd.Timestamp(config.FIN)


@besoin_artefacts
def test_les_bornes_ne_se_croisent_jamais(previsions: pd.DataFrame) -> None:
    """Les deux bornes sont le même point décalé en espace log : le croisement
    est impossible par construction, contrairement à la régression quantile
    qui en produisait 13 en E4."""
    assert (previsions["bas"] <= previsions["prevu"]).all()
    assert (previsions["prevu"] <= previsions["haut"]).all()
    assert (previsions["bas"] >= 0).all()


@besoin_artefacts
def test_le_backtest_s_arrete_a_la_coupure() -> None:
    backtest = pd.read_parquet(prevision.APP_BACKTEST, columns=["date"])
    assert backtest["date"].max() == pd.Timestamp(config.FIN_TRAIN)


@besoin_artefacts
def test_l_historique_affiche_s_arrete_a_la_coupure() -> None:
    historique = pd.read_parquet(prevision.APP_HISTORIQUE, columns=["date"])
    assert historique["date"].max() == pd.Timestamp(config.FIN_TRAIN)


@besoin_artefacts
def test_une_ligne_de_mesures_par_serie_prevue(previsions: pd.DataFrame) -> None:
    series = pd.read_parquet(prevision.APP_SERIES)
    cles_mesurees = set(map(tuple, series[["store_nbr", "family"]].to_numpy()))
    cles_prevues = set(map(tuple, previsions[["store_nbr", "family"]].to_numpy()))

    assert len(series) == series[["store_nbr", "family"]].drop_duplicates().shape[0]
    assert cles_prevues == cles_mesurees


@besoin_artefacts
def test_le_rapport_a_la_naive_est_indefini_et_non_infini() -> None:
    """Sur une série que la naïve prédit parfaitement, le rapport n'est pas
    un échec du modèle : il n'a pas de valeur."""
    series = pd.read_parquet(prevision.APP_SERIES)
    import numpy as np
    assert not np.isinf(series["× naive"].to_numpy(dtype="float64")).any()
    assert (series.loc[series["RMSE naive"] == 0, "× naive"].isna()).all()


@besoin_artefacts
def test_le_protocole_voyage_avec_les_previsions() -> None:
    import json
    meta = json.loads(prevision.APP_META.read_text(encoding="utf-8"))
    assert meta["recalage_origine"] is True
    assert meta["horizon"] == config.HORIZON
    assert meta["fin_train"] == config.FIN_TRAIN.isoformat()
    assert meta["methode_bande"] == "résidus par quintile"


def test_les_quantiles_de_bande_grandissent_quand_le_volume_baisse() -> None:
    """Invariant de E4, vérifiable sans artefacts si le backtest existe.

    Une série creuse est relativement plus imprévisible qu'une grosse : sa
    bande, en espace log, doit être plus large.
    """
    backtest = config.TRAITE / "backtest_intervalles.parquet"
    if not backtest.exists():
        pytest.skip("backtest absent : lancer le notebook 05")

    base, _ = prevision.charger_base()
    quintiles = prevision.quintiler(base, config.FIN_TRAIN)
    table = prevision.quantiles_bande(quintiles)

    largeurs = (table["haut"] - table["bas"]).reindex(prevision.ETIQUETTES)
    assert largeurs.iloc[0] > largeurs.iloc[-1], (
        "les séries très creuses doivent avoir la bande la plus large")
    assert (table["bas"] < 0).all() and (table["haut"] > 0).all()
