"""Tableau de bord prévision des ventes à quinze jours.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ventes import config, prevision

st.set_page_config(page_title="Prévision des ventes", layout="wide",
                   page_icon=":material/insights:")

COUPURE = pd.Timestamp(config.FIN_TRAIN)
FICHIERS = (prevision.APP_HISTORIQUE, prevision.APP_BACKTEST,
            prevision.APP_PREVISIONS, prevision.APP_SERIES, prevision.APP_META)

st.title("Prévision des ventes à quinze jours")

absents = [f.name for f in FICHIERS if not f.exists()]
if absents:
    st.error("Les artefacts ne sont pas sur le disque : " + ", ".join(absents),
             title="Production à lancer d'abord")
    st.code("python scripts/produire_artefacts.py", language="powershell")
    st.stop()


@st.cache_data(show_spinner="Lecture des artefacts…")
def charger(signature: tuple[float, ...]) -> tuple[
        pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:

    return (
        pd.read_parquet(prevision.APP_HISTORIQUE),
        pd.read_parquet(prevision.APP_BACKTEST),
        pd.read_parquet(prevision.APP_PREVISIONS),
        pd.read_parquet(prevision.APP_SERIES),
        json.loads(prevision.APP_META.read_text(encoding="utf-8")),
    )


historique, backtest, previsions, series, meta = charger(
    tuple(f.stat().st_mtime for f in FICHIERS))


@st.cache_data
def catalogue(signature: tuple[float, ...]) -> tuple[list[int], dict[int, list[str]]]:
    magasins = sorted(series["store_nbr"].unique().tolist())
    par_magasin = {m: sorted(series.loc[series["store_nbr"] == m, "family"]
                             .unique().tolist()) for m in magasins}
    return magasins, par_magasin


magasins, familles_par_magasin = catalogue(
    (prevision.APP_SERIES.stat().st_mtime,))

defaut_magasin = 44 if 44 in magasins else magasins[0]

if "magasin" not in st.session_state:
    st.session_state["magasin"] = defaut_magasin

with st.sidebar:
    st.subheader("Série")
    magasin = st.selectbox("Magasin", magasins, key="magasin")
    familles = familles_par_magasin[magasin]

    if st.session_state.get("famille") not in familles:
        st.session_state["famille"] = "PRODUCE" if "PRODUCE" in familles else familles[0]
    famille = st.selectbox("Famille", familles, key="famille")

    st.subheader("Affichage")
    jours = st.slider("Jours d'historique", 30, prevision.JOURS_HISTORIQUE, 120,
                      step=30, key="jours")
    montrer_naive = st.toggle("Comparer à la naïve saisonnière", value=True,
                              key="naive")
    montrer_backtest = st.toggle("Montrer le backtest", value=True, key="backtest")


def extraire(table: pd.DataFrame) -> pd.DataFrame:
    return table[(table["store_nbr"] == magasin)
                 & (table["family"] == famille)].sort_values("date")


hist = extraire(historique)
hist = hist[hist["date"] >= COUPURE - pd.Timedelta(days=jours - 1)]
bt = extraire(backtest)
prev = extraire(previsions)

ligne = series[(series["store_nbr"] == magasin) & (series["family"] == famille)]
if ligne.empty:
    st.warning(f"La série {magasin} / {famille} a été écartée en A4 "
               "(trop récente ou trop creuse).")
    st.stop()
mesures = ligne.iloc[0]

st.caption(
    f"Magasin {magasin} - {famille} · série **{mesures['quintile']}** en volume · "
    f"entraînement jusqu'au {COUPURE.date()}, prévision du "
    f"{meta['debut_prevision']} au {meta['fin_prevision']}"
)


with st.container(horizontal=True):
    st.metric("RMSE du backtest", f"{mesures['RMSE']:,.1f}".replace(",", " "),
              f"{mesures['RMSE'] - mesures['RMSE naive']:+,.1f}".replace(",", " "),
              delta_description="vs naïve saisonnière", delta_color="inverse",
              border=True)
    st.metric("RMSLE du backtest", f"{mesures['RMSLE']:.4f}",
              f"{mesures['RMSLE'] - mesures['RMSLE naive']:+.4f}",
              delta_description="vs naïve saisonnière", delta_color="inverse",
              border=True)
    st.metric("RMSE ÷ naïve",
              "—" if pd.isna(mesures["× naive"]) else f"{mesures['× naive']:.2f}",
              delta_description="sous 1, le modèle gagne", border=True)
    st.metric(f"Couverture de la bande {prevision.NIVEAU}",
              "—" if pd.isna(mesures["couverture %"]) else f"{mesures['couverture %']:.0f} %",
              delta_description=f"visé {prevision.NIVEAU}", border=True)

if pd.notna(mesures["× naive"]) and mesures["× naive"] > 1:
    st.warning(
        f"Sur cette série, la persistance saisonnière bat le modèle "
        f"({mesures['× naive']:.2f} fois sa RMSE). La prévision ci-dessous reste "
        "celle du modèle : c'est le backtest qui dit de ne pas lui faire confiance ici.",
        icon=":material/warning:")

reel = hist[["date", "sales"]].rename(columns={"sales": "valeur"}).assign(serie="réel")
morceaux = [reel]

modele = [prev[["date", "prevu"]]]
naives = [prev[["date", "naive"]]]
if montrer_backtest:
    modele.insert(0, bt[["date", "prevu"]])
    naives.insert(0, bt[["date", "naive"]])

morceaux.append(pd.concat(modele, ignore_index=True)
                .rename(columns={"prevu": "valeur"}).assign(serie="modèle"))
if montrer_naive:
    morceaux.append(pd.concat(naives, ignore_index=True)
                    .rename(columns={"naive": "valeur"}).assign(serie="naïve saisonnière"))

lignes = pd.concat(morceaux, ignore_index=True).dropna(subset=["valeur"])
lignes = lignes[lignes["date"] >= hist["date"].min()]

ORDRE = ["réel", "modèle", "naïve saisonnière"]
base_x = alt.X("date:T", title=None)

traits = alt.Chart(lignes).mark_line(strokeWidth=1.8, point=False).encode(
    x=base_x,
    y=alt.Y("valeur:Q", title="Ventes"),
    color=alt.Color("serie:N", title=None, sort=ORDRE,
                    legend=alt.Legend(orient="top")),
    tooltip=[alt.Tooltip("date:T", title="Date"),
             alt.Tooltip("serie:N", title="Série"),
             alt.Tooltip("valeur:Q", title="Ventes", format=",.1f")],
)

couches = []
if montrer_backtest:
    bande_bt = bt.dropna(subset=["resq_bas", "resq_haut"])
    if not bande_bt.empty:
        couches.append(
            alt.Chart(bande_bt).mark_area(opacity=0.14, color="#64748b").encode(
                x=base_x, y=alt.Y("resq_bas:Q", title="Ventes"), y2="resq_haut:Q"))

couches.append(
    alt.Chart(prev).mark_area(opacity=0.28, color="#60a5fa").encode(
        x=base_x, y=alt.Y("bas:Q", title="Ventes"), y2="haut:Q",
        tooltip=[alt.Tooltip("date:T", title="Date"),
                 alt.Tooltip("bas:Q", title="Borne basse", format=",.1f"),
                 alt.Tooltip("haut:Q", title="Borne haute", format=",.1f")]))

coupure = alt.Chart(pd.DataFrame({"date": [COUPURE]})).mark_rule(
    strokeDash=[6, 4], color="#dc2626", strokeWidth=1.5).encode(x=base_x)

with st.container(border=True):
    st.subheader("Historique, backtest et prévision")
    st.altair_chart(
        alt.layer(*couches, traits, coupure).properties(height=400)
        .resolve_scale(y="shared"),
        alt=f"Ventes du magasin {magasin}, famille {famille} : historique réel, "
            f"prévision du modèle et bande {prevision.NIVEAU}")
    st.caption(
        f"Le trait rouge est la coupure d'entraînement du {COUPURE.date()}. À sa "
        f"gauche, le backtest : la bande grise et le réel sont tous deux mesurés. "
        f"À sa droite, la prévision et sa bande {prevision.NIVEAU} : **aucune "
        f"métrique n'est affichée pour ces quinze jours, leur vérité n'a pas été "
        f"lue**. Une bande à {prevision.NIVEAU} laisse un jour sur cinq dehors : "
        f"ce n'est pas une garantie.")


gauche, droite = st.columns([3, 2])

with gauche, st.container(border=True):
    st.subheader("Les quinze jours prévus")
    affichage = prev[["date", "bas", "prevu", "haut", "naive"]].copy()
    affichage["largeur"] = affichage["haut"] - affichage["bas"]
    st.dataframe(
        affichage, hide_index=True, height=360,
        column_config={
            "date": st.column_config.DateColumn("Date", format="ddd DD/MM"),
            "bas": st.column_config.NumberColumn("Borne basse", format="%.0f"),
            "prevu": st.column_config.NumberColumn("Prévision", format="%.0f"),
            "haut": st.column_config.NumberColumn("Borne haute", format="%.0f"),
            "naive": st.column_config.NumberColumn("Naïve", format="%.0f"),
            "largeur": st.column_config.NumberColumn("Largeur", format="%.0f"),
        },
        alt=f"Prévisions quotidiennes du {meta['debut_prevision']} au "
            f"{meta['fin_prevision']} pour le magasin {magasin}, famille {famille}")

with droite, st.container(border=True):
    st.subheader("Cette série dans l'ensemble")
    rang = (series["RMSE"] > mesures["RMSE"]).sum() + 1
    st.markdown(
        f"- Volume sur le backtest : **{mesures['volume']:,.0f}**".replace(",", " ")
        + f"\n- Rang par RMSE : **{rang}ᵉ** sur {len(series)} séries"
        + f"\n- Biais du modèle : **{mesures['biais %']:+.1f} %**"
        + f"\n- Jours mesurés : **{int(mesures['n'])}** sur 5 plis"
        + f"\n- Le modèle perd contre la naïve sur **{(series['× naive'] > 1).sum()}** "
          f"séries sur {len(series)}")
    st.caption(
        "Le biais est négatif presque partout : le retour de l'espace log par "
        "`expm1` sous-estime, et la RMSLE récompense cette prudence.")

with st.expander("Le protocole derrière ces chiffres"):
    st.json(meta)
    st.markdown(
        "La bande vient des **quantiles de résidus par quintile de volume**, la "
        "méthode qui a gagné E4 : couverture 80,93 % contre 80,28 % pour des "
        "résidus globaux, et largeur 0,43 fois le niveau contre 0,94. Des résidus "
        "globaux couvrent 64 % des séries très creuses et 97 % des très grosses "
        "pour 80 % annoncés — une moyenne juste faite de deux erreurs."
    )
    st.dataframe(
        series.groupby("quintile", observed=True).agg(**{
            "séries": ("RMSE", "size"),
            "RMSE médiane": ("RMSE", "median"),
            "× naïve médian": ("× naive", "median"),
            "couverture % moyenne": ("couverture %", "mean"),
        }).round(2),
        alt="Mesures du backtest par quintile de volume")
