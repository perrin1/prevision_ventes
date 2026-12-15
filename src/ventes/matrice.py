

from __future__ import annotations

import pandas as pd

EXCLUES = frozenset({"date", "id", "sales", "statut", "evenement"})
BOOLEENNES = ("ferie", "travail_exceptionnel", "seisme", "veille_ferie", "jour_de_paie")


def preparer(panel: pd.DataFrame, fin: pd.Timestamp) -> tuple[pd.DataFrame, list[str]]:

    sortie = panel[(panel["date"] <= fin) & panel["sales"].notna()].copy()
    sortie["family"] = sortie["family"].astype("category")
    for colonne in BOOLEENNES:
        if colonne in sortie.columns and sortie[colonne].dtype == object:
            sortie[colonne] = sortie[colonne].fillna(False).astype(bool).astype("int8")
    variables = [c for c in sortie.columns if c not in EXCLUES]
    return sortie, variables
