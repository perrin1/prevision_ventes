"""Les invariants du protocole d'évaluation et des métriques."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from ventes import config
from ventes import validation as VAL

DEBUT = dt.date(2013, 1, 1)
FIN = dt.date(2017, 7, 31)


def test_la_date_de_coupure_est_ecrite_une_seule_fois() -> None:
    """`FIN_TRAIN` se déduit de `FIN` et de `HORIZON`, elle ne se recopie pas."""
    assert config.FIN - dt.timedelta(days=config.HORIZON) == config.FIN_TRAIN
    assert config.HORIZON == 15


@pytest.mark.parametrize("fenetre_fixe", [None, 365])
def test_le_trou_vaut_exactement_l_horizon(fenetre_fixe: int | None) -> None:
    """Le trou protège la découpe. C'est son seul rôle, mais il est absolu."""
    plis = VAL.plis_origine_glissante(DEBUT, FIN, n_plis=5, horizon=config.HORIZON,
                                     fenetre_fixe=fenetre_fixe)

    assert len(plis) == 5
    for p in plis:
        trou = (p.test_debut - p.train_fin).days
        assert trou == config.HORIZON, f"pli {p.numero} : trou de {trou} jours"
        assert p.train_debut < p.train_fin < p.test_debut <= p.test_fin


def test_aucun_pli_ne_depasse_la_date_de_coupure() -> None:
    """Le garde-fou de E3 : un seul pli qui dépasse et le test final est brûlé."""
    plis = VAL.plis_origine_glissante(config.DEBUT, config.FIN_TRAIN, fenetre_fixe=365)
    assert max(p.test_fin for p in plis).date() == config.FIN_TRAIN


def test_les_fenetres_de_test_ne_se_recouvrent_pas() -> None:
    plis = VAL.plis_origine_glissante(DEBUT, FIN, n_plis=5)
    for precedent, suivant in zip(plis[:-1], plis[1:], strict=True):
        assert precedent.test_fin < suivant.test_debut


def test_fenetre_fixe_contre_extensible() -> None:
    fixes = VAL.plis_origine_glissante(DEBUT, FIN, n_plis=5, fenetre_fixe=365)
    extensibles = VAL.plis_origine_glissante(DEBUT, FIN, n_plis=5)

    tailles = {(p.train_fin - p.train_debut).days + 1 for p in fixes}
    assert tailles == {365}, "la fenêtre fixe doit avoir une taille constante"

    debuts = {p.train_debut for p in extensibles}
    assert len(debuts) == 1, "la fenêtre extensible part toujours du même jour"
    assert len({(p.train_fin - p.train_debut).days for p in extensibles}) == 5


def test_rmsle_supporte_les_predictions_negatives() -> None:
    """Un modèle de régression prédit des valeurs négatives ; `log1p` les refuse.

    Le clip n'est pas cosmétique : sans lui, la métrique renvoie `nan` et le
    backtest entier devient illisible.
    """
    y = np.array([0.0, 10.0, 100.0])
    p = np.array([-5.0, 10.0, 100.0])

    valeur = VAL.rmsle(y, p)
    assert np.isfinite(valeur)
    assert valeur == pytest.approx(VAL.rmsle(y, np.clip(p, 0, None)))


def test_les_metriques_valent_zero_sur_une_prevision_parfaite() -> None:
    y = np.array([0.0, 3.0, 250.0, 1e4])
    for mesure in VAL.METRIQUES.values():
        assert mesure(y, y.copy()) == pytest.approx(0.0, abs=1e-12)


def test_rmse_et_mae_sur_un_cas_calcule_a_la_main() -> None:
    y = np.array([0.0, 10.0])
    p = np.array([3.0, 14.0])
    assert VAL.mae(y, p) == pytest.approx(3.5)
    assert VAL.rmse(y, p) == pytest.approx(np.sqrt((9 + 16) / 2))


def test_mesurer_renvoie_les_trois_metriques() -> None:
    mesures = VAL.mesurer(np.array([1.0, 2.0]), np.array([1.5, 2.5]))
    assert set(mesures) == {"RMSE", "MAE", "RMSLE"}
    assert all(np.isfinite(v) for v in mesures.values())
