

from __future__ import annotations

import datetime as dt
import json
import pickle
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, matrice
from . import validation as validation_
from . import variables as variables_
from .variables import CLES

FIXE: dict[str, Any] = {
    "objective": "regression", "verbose": -1, "random_state": 42, "n_jobs": 4,
    "deterministic": True, "force_row_wise": True,
    "bagging_seed": 42, "feature_fraction_seed": 42,
}
DEFAUT: dict[str, Any] = {
    "n_estimators": 300, "learning_rate": 0.05,
    "num_leaves": 63, "min_child_samples": 50,
}

REFS = ("ref_persistance", "ref_saisonniere", "ref_moyenne28")
CONSIGNES = ("consigne_persistance", "consigne_saisonniere", "consigne_moyenne28")

BAS, HAUT = 0.10, 0.90
NIVEAU = f"{HAUT - BAS:.0%}".replace("%", "\u202f%")  # espace fine insécable
ETIQUETTES = ["très creuses", "creuses", "moyennes", "grosses", "très grosses"]

JOURS_HISTORIQUE = 365

MODELE_FINAL = config.MODELES / "modele_final.pkl"
APP_PREVISIONS = config.TRAITE / "app_previsions.parquet"
APP_BACKTEST = config.TRAITE / "app_backtest.parquet"
APP_HISTORIQUE = config.TRAITE / "app_historique.parquet"
APP_SERIES = config.TRAITE / "app_series.parquet"
APP_META = config.TRAITE / "app_meta.json"


@dataclass(frozen=True, slots=True)
class Artefacts:
    """Ce qui part en production. Le protocole voyage avec le modèle."""

    modele: lgb.LGBMRegressor
    variables: list[str]
    quantiles: pd.DataFrame
    quintiles: pd.Series
    protocole: dict[str, Any] = field(default_factory=dict)




def charger_base() -> tuple[pd.DataFrame, list[str]]:

    panel = pd.read_parquet(config.TRAITE / "panel_enrichi.parquet")
    panel = variables_.ajouter_references(panel, config.HORIZON)
    panel = variables_.ajouter_references_consigne(panel)
    panel = variables_.recaler_sur_origine(panel, config.HORIZON)

    base, toutes = matrice.preparer(panel, pd.Timestamp(config.FIN))
    variables = [c for c in toutes if c not in (*REFS, *CONSIGNES)]
    return base, variables


def quintiler(base: pd.DataFrame, fin: dt.date) -> pd.Series:

    volume = (base[base["date"] <= pd.Timestamp(fin)]
              .groupby(CLES, observed=True)["sales"].sum())
    return pd.qcut(volume, 5, labels=ETIQUETTES)




def entrainer(base: pd.DataFrame, variables: list[str],
              fin: dt.date) -> tuple[lgb.LGBMRegressor, int]:
    train = base[base["date"] <= pd.Timestamp(fin)]
    modele = lgb.LGBMRegressor(**FIXE, **DEFAUT)
    modele.fit(train[variables], np.log1p(train["sales"]),
               categorical_feature=["family"])
    return modele, len(train)


def quantiles_bande(quintiles: pd.Series) -> pd.DataFrame:

    residus = pd.read_parquet(config.TRAITE / "backtest_intervalles.parquet",
                              columns=[*CLES, "residu_log"])
    residus["quintile"] = residus.set_index(CLES).index.map(quintiles).astype("object")

    table = (residus.groupby("quintile", observed=True)["residu_log"]
             .quantile([BAS, HAUT]).unstack())
    return table.rename(columns={BAS: "bas", HAUT: "haut"}).reindex(ETIQUETTES)


def _borner(log_point: np.ndarray, quintile: pd.Series,
            quantiles: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    decalage = {c: quintile.map(quantiles[c]).to_numpy(dtype=float)
                for c in ("bas", "haut")}
    return (np.clip(np.expm1(log_point + decalage["bas"]), 0, None),
            np.clip(np.expm1(log_point + decalage["haut"]), 0, None))


def prevoir(artefacts: Artefacts, base: pd.DataFrame,
            debut: dt.date, fin: dt.date) -> pd.DataFrame:

    fenetre = base[base["date"].between(pd.Timestamp(debut), pd.Timestamp(fin))]
    log_point = artefacts.modele.predict(fenetre[artefacts.variables])

    sortie = fenetre[[*CLES, "date"]].copy()
    sortie["quintile"] = sortie.set_index(CLES).index.map(
        artefacts.quintiles).astype("object")
    sortie["prevu"] = np.clip(np.expm1(log_point), 0, None)
    sortie["bas"], sortie["haut"] = _borner(log_point, sortie["quintile"],
                                            artefacts.quantiles)
    sortie["naive"] = fenetre["ref_saisonniere"].to_numpy()
    return sortie.reset_index(drop=True)



def metriques_series(backtest: pd.DataFrame, quintiles: pd.Series) -> pd.DataFrame:

    def mesurer(x: pd.DataFrame) -> pd.Series:
        y = x["sales"].to_numpy(dtype="float64")
        p = x["prevu"].to_numpy(dtype="float64")
        n = x["naive"].to_numpy(dtype="float64")
        couvert = x.dropna(subset=["resq_bas", "resq_haut"])
        return pd.Series({
            "n": len(x),
            "volume": y.sum(),
            "RMSE": validation_.rmse(y, p),
            "MAE": validation_.mae(y, p),
            "RMSLE": validation_.rmsle(y, p),
            "RMSE naive": validation_.rmse(y, n),
            "RMSLE naive": validation_.rmsle(y, n),
            "biais %": (p.sum() / y.sum() - 1) * 100 if y.sum() else np.nan,
            "couverture %": (
                ((couvert["sales"] >= couvert["resq_bas"])
                 & (couvert["sales"] <= couvert["resq_haut"])).mean() * 100
                if len(couvert) else np.nan),
        })

    table = backtest.groupby(CLES, observed=True).apply(mesurer, include_groups=False)
    table["× naive"] = table["RMSE"] / table["RMSE naive"].replace(0, np.nan)
    table["quintile"] = table.index.map(quintiles).astype("object")
    return table.reset_index()


def produire(verbeux: bool = True) -> dict[str, Any]:
    def dire(*mots: object) -> None:
        if verbeux:
            print(*mots, flush=True)

    base, variables = charger_base()
    dire(f"base {base.shape} | {len(variables)} variables")

    quintiles = quintiler(base, config.FIN_TRAIN)
    quantiles = quantiles_bande(quintiles)
    dire("quantiles de résidus (espace log) :\n", quantiles.round(4))

    modele, n_train = entrainer(base, variables, config.FIN_TRAIN)
    dire(f"modèle entraîné sur {n_train} lignes jusqu'au {config.FIN_TRAIN}")

    protocole = {
        "horizon": config.HORIZON,
        "fin_train": config.FIN_TRAIN.isoformat(),
        "debut_prevision": (config.FIN_TRAIN + dt.timedelta(days=1)).isoformat(),
        "fin_prevision": config.FIN.isoformat(),
        "n_variables": len(variables),
        "n_train": n_train,
        "recalage_origine": True,
        "cible": "log1p(sales)",
        "niveau_bande": NIVEAU,
        "methode_bande": "résidus par quintile",
        "hyperparametres": DEFAUT,
    }
    artefacts = Artefacts(modele, variables, quantiles, quintiles, protocole)

    previsions = prevoir(artefacts, base,
                         config.FIN_TRAIN + dt.timedelta(days=1), config.FIN)
    assert "sales" not in previsions.columns, "la vérité d'août a fuité dans la sortie"
    assert previsions["date"].nunique() == config.HORIZON
    dire(f"prévisions {previsions.shape} du {previsions['date'].min().date()}"
         f" au {previsions['date'].max().date()}")

    backtest = pd.read_parquet(config.TRAITE / "backtest_intervalles.parquet",
                               columns=[*CLES, "date", "sales", "prevu",
                                        "resq_bas", "resq_haut", "pli"])
    backtest = backtest.merge(
        base[[*CLES, "date", "ref_saisonniere"]].rename(columns={"ref_saisonniere": "naive"}),
        on=[*CLES, "date"], how="left", validate="one_to_one")

    series = metriques_series(backtest, quintiles)
    dire(f"métriques par série {series.shape} |"
         f" le modèle perd sur {(series['× naive'] > 1).sum()} séries")

    debut_hist = pd.Timestamp(config.FIN_TRAIN) - pd.Timedelta(days=JOURS_HISTORIQUE - 1)
    historique = base.loc[base["date"].between(debut_hist, pd.Timestamp(config.FIN_TRAIN)),
                          [*CLES, "date", "sales"]]

    config.MODELES.mkdir(parents=True, exist_ok=True)
    with MODELE_FINAL.open("wb") as fichier:
        pickle.dump(artefacts, fichier)
    previsions.to_parquet(APP_PREVISIONS, index=False)
    backtest.to_parquet(APP_BACKTEST, index=False)
    historique.to_parquet(APP_HISTORIQUE, index=False)
    series.to_parquet(APP_SERIES, index=False)
    APP_META.write_text(json.dumps(protocole, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    dire("écrit :", *(f"\n  {p}" for p in (MODELE_FINAL, APP_PREVISIONS,
                                           APP_BACKTEST, APP_HISTORIQUE,
                                           APP_SERIES, APP_META)))
    return protocole
