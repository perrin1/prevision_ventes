

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class Pli:

    numero: int
    train_debut: pd.Timestamp
    train_fin: pd.Timestamp
    test_debut: pd.Timestamp
    test_fin: pd.Timestamp

    def __str__(self) -> str:
        return (f"pli {self.numero} : train {self.train_debut.date()} → "
                f"{self.train_fin.date()}  |  test {self.test_debut.date()} → "
                f"{self.test_fin.date()}")


def plis_origine_glissante(
    debut: dt.date,
    fin: dt.date,
    n_plis: int = 5,
    horizon: int = 15,
    taille_test: int = 15,
    fenetre_fixe: int | None = None,
) -> list[Pli]:

    debut, fin = pd.Timestamp(debut), pd.Timestamp(fin)
    liste: list[Pli] = []

    for i in range(n_plis):
        test_fin = fin - pd.Timedelta(days=taille_test * i)
        test_debut = test_fin - pd.Timedelta(days=taille_test - 1)
        train_fin = test_debut - pd.Timedelta(days=horizon)
        train_debut = (
            debut if fenetre_fixe is None
            else train_fin - pd.Timedelta(days=fenetre_fixe - 1)
        )
        liste.append(Pli(n_plis - i, train_debut, train_fin, test_debut, test_fin))

    return sorted(liste, key=lambda p: p.numero)



def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - p)))


def rmsle(y: np.ndarray, p: np.ndarray) -> float:

    p = np.clip(p, 0, None)
    return float(np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2)))


METRIQUES = {"RMSE": rmse, "MAE": mae, "RMSLE": rmsle}


def mesurer(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {nom: f(y, p) for nom, f in METRIQUES.items()}


def evaluer(
    base: pd.DataFrame,
    variables: list[str],
    plis: list[Pli],
    fabrique,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    lignes, predictions = [], []

    for p in plis:
        train = base[base["date"].between(p.train_debut, p.train_fin)]
        test = base[base["date"].between(p.test_debut, p.test_fin)]

        modele = fabrique()
        modele.fit(train[variables], train["sales"], categorical_feature=["family"])

        verite = test["sales"].to_numpy()

        prevu = np.clip(modele.predict(test[variables]), 0, None)

        mesures = mesurer(verite, prevu)
        mesures |= {"pli": p.numero, "n_train": len(train), "n_test": len(test),
                    "jours_train": train["date"].nunique()}
        lignes.append(mesures)
        predictions.append(pd.DataFrame({"verite": verite, "prevu": prevu, "pli": p.numero}))

    return pd.DataFrame(lignes).set_index("pli"), pd.concat(predictions, ignore_index=True)


def resumer(table: pd.DataFrame, predictions: pd.DataFrame) -> pd.Series:
    """Les deux chiffres à ne pas confondre, plus la dispersion."""
    return pd.Series({
        "RMSE moyenne des plis": table["RMSE"].mean(),
        "RMSE mise en commun": rmse(predictions["verite"].to_numpy(),
                                    predictions["prevu"].to_numpy()),
        "RMSE min": table["RMSE"].min(),
        "RMSE max": table["RMSE"].max(),
        "étendue %": (table["RMSE"].max() / table["RMSE"].min() - 1) * 100,
        "MAE moyenne": table["MAE"].mean(),
        "RMSLE moyenne": table["RMSLE"].mean(),
    })



def evaluer(
    base: pd.DataFrame,
    variables: list[str],
    plis: list[Pli],
    fabrique,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    lignes, predictions = [], []

    for p in plis:
        train = base[base["date"].between(p.train_debut, p.train_fin)]
        test = base[base["date"].between(p.test_debut, p.test_fin)]

        modele = fabrique()
        modele.fit(train[variables], train["sales"], categorical_feature=["family"])

        verite = test["sales"].to_numpy()
        # Le clip n'est pas cosmétique : un modèle de régression prédit
        # des ventes négatives, que la RMSLE refuse et que le métier
        # refuse aussi.
        prevu = np.clip(modele.predict(test[variables]), 0, None)

        mesures = mesurer(verite, prevu)
        mesures |= {"pli": p.numero, "n_train": len(train), "n_test": len(test),
                    "jours_train": train["date"].nunique()}
        lignes.append(mesures)
        predictions.append(pd.DataFrame({"verite": verite, "prevu": prevu, "pli": p.numero}))

    return pd.DataFrame(lignes).set_index("pli"), pd.concat(predictions, ignore_index=True)


def resumer(table: pd.DataFrame, predictions: pd.DataFrame) -> pd.Series:
    """Les deux chiffres à ne pas confondre, plus la dispersion."""
    return pd.Series({
        "RMSE moyenne des plis": table["RMSE"].mean(),
        "RMSE mise en commun": rmse(predictions["verite"].to_numpy(),
                                    predictions["prevu"].to_numpy()),
        "RMSE min": table["RMSE"].min(),
        "RMSE max": table["RMSE"].max(),
        "étendue %": (table["RMSE"].max() / table["RMSE"].min() - 1) * 100,
        "MAE moyenne": table["MAE"].mean(),
        "RMSLE moyenne": table["RMSLE"].mean(),
    })