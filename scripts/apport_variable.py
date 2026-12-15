"""Partie C — l'apport de la variable inventée, à modèle égal.
     python scripts/apport_variable.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lightgbm as lgb
import numpy as np
import pandas as pd

from ventes import config, prevision
from ventes import validation as VAL
from ventes.variables import CLES

INVENTEE = "jours_depuis_vente_h"


def main() -> pd.DataFrame:
    depart = time.time()
    base, variables = prevision.charger_base()
    assert INVENTEE in variables, f"{INVENTEE} absente des {len(variables)} variables"

    sans = [v for v in variables if v != INVENTEE]
    plis = VAL.plis_origine_glissante(config.DEBUT, config.FIN_TRAIN, fenetre_fixe=365)
    print(f"base {base.shape} | avec {len(variables)} variables, sans {len(sans)}")

    lignes, morceaux = [], []
    for p in plis:
        train = base[base["date"].between(p.train_debut, p.train_fin)]
        test = base[base["date"].between(p.test_debut, p.test_fin)]
        verite = test["sales"].to_numpy(dtype="float64")

        bloc = test[[*CLES, "date", INVENTEE]].copy()
        bloc["pli"], bloc["sales"] = p.numero, verite

        for nom, colonnes in (("avec", variables), ("sans", sans)):
            modele = lgb.LGBMRegressor(**prevision.FIXE, **prevision.DEFAUT)
            modele.fit(train[colonnes], np.log1p(train["sales"]),
                       categorical_feature=["family"])
            prevu = np.clip(np.expm1(modele.predict(test[colonnes])), 0, None)
            bloc[nom] = prevu
            lignes.append({"pli": p.numero, "bras": nom, **VAL.mesurer(verite, prevu)})

        morceaux.append(bloc)
        print(f"  pli {p.numero} fait ({time.time() - depart:.0f} s)")

    pr = pd.concat(morceaux, ignore_index=True)
    table = (pd.DataFrame(lignes).pivot(index="pli", columns="bras")
             .swaplevel(axis=1).sort_index(axis=1))

    print("\npar pli :")
    print(table.round(4).to_string())

    y = pr["sales"].to_numpy()
    mise_en_commun = pd.DataFrame({b: VAL.mesurer(y, pr[b].to_numpy())
                                   for b in ("avec", "sans")}).T
    mise_en_commun.loc["apport %"] = (
        (1 - mise_en_commun.loc["avec"] / mise_en_commun.loc["sans"]) * 100)
    print("\nmise en commun des cinq plis :")
    print(mise_en_commun.round(4).to_string())

    votes = {m: sum(f(x["sales"].to_numpy(), x["avec"].to_numpy())
                    < f(x["sales"].to_numpy(), x["sans"].to_numpy())
                    for _, x in pr.groupby("pli"))
             for m, f in (("RMSE", VAL.rmse), ("MAE", VAL.mae), ("RMSLE", VAL.rmsle))}
    print("\nplis gagnés par le bras « avec » :",
          " | ".join(f"{m} {n}/{len(plis)}" for m, n in votes.items()))

    # Là où la variable porte de l'information : les lignes précédées d'un creux.
    pr["muette"] = pd.cut(pr[INVENTEE].fillna(0),
                          [-1, 0, 2, 6, 13, 10_000],
                          labels=["jamais", "1-2 j", "3-6 j", "7-13 j", "14 j et +"])
    par_creux = pr.groupby("muette", observed=True).apply(lambda x: pd.Series({
        "n": len(x),
        "RMSLE avec": VAL.rmsle(x["sales"].to_numpy(), x["avec"].to_numpy()),
        "RMSLE sans": VAL.rmsle(x["sales"].to_numpy(), x["sans"].to_numpy()),
    }), include_groups=False)
    par_creux["apport %"] = (1 - par_creux["RMSLE avec"] / par_creux["RMSLE sans"]) * 100
    print("\npar longueur du creux qui précède :")
    print(par_creux.round(4).to_string())

    sortie = config.TRAITE / "apport_variable_inventee.csv"
    mise_en_commun.to_csv(sortie)
    print(f"\nécrit : {sortie}  ({time.time() - depart:.0f} s)")
    return mise_en_commun


if __name__ == "__main__":
    main()
