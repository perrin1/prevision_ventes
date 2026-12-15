"""Les figures du README, reconstruites depuis les artefacts sur disque.

Aucun ajustement de modèle : tout vient de `data/processed/`. Les chiffres
affichés sont donc exactement ceux du README, pas une illustration voisine.

    python scripts/figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ventes import config, prevision
from ventes import validation as VAL
from ventes.variables import CLES

FIGURES = config.FIGURES
ETIQUETTES = prevision.ETIQUETTES

ENCRE = "#111827"
MODELE = "#2563eb"
NAIVE = "#f59e0b"
TEMOIN = "#94a3b8"
ALERTE = "#dc2626"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 110, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
})


def enregistrer(figure: plt.Figure, nom: str) -> None:
    chemin = FIGURES / nom
    figure.savefig(chemin)
    plt.close(figure)
    print(f"  {chemin.relative_to(config.RACINE)}")


# --------------------------------------------------------------- D2 : les plis


def plis() -> None:
    """Le trou de quinze jours, dessiné. C'est le schéma de toute la partie D."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 3.6), sharey=True)

    for axe, fenetre, titre in (
            (axes[0], None, "Fenêtre extensible"),
            (axes[1], 365, "Fenêtre fixe de 365 jours")):
        decoupes = VAL.plis_origine_glissante(
            config.DEBUT, config.FIN_TRAIN, fenetre_fixe=fenetre)
        for p in decoupes:
            y = p.numero
            axe.barh(y, (p.train_fin - p.train_debut).days,
                     left=p.train_debut, height=0.55,
                     color=MODELE, alpha=0.85,
                     label="entraînement" if y == 1 else None)
            axe.barh(y, (p.test_debut - p.train_fin).days,
                     left=p.train_fin, height=0.55,
                     color="white", edgecolor=ALERTE, hatch="////", linewidth=0.8,
                     label="trou de 15 jours" if y == 1 else None)
            axe.barh(y, (p.test_fin - p.test_debut).days + 1,
                     left=p.test_debut, height=0.55,
                     color=NAIVE, label="test" if y == 1 else None)

        axe.set_title(titre)
        axe.set_yticks([p.numero for p in decoupes])
        axe.set_xlim(pd.Timestamp("2012-11-01"), pd.Timestamp("2017-10-01"))
        axe.set_xticks(pd.date_range("2013-01-01", "2017-01-01", freq="YS"))
        axe.set_xticklabels(range(2013, 2018))
        axe.axvline(pd.Timestamp(config.FIN_TRAIN), color=ALERTE,
                    linestyle="--", linewidth=1.2)

    axes[0].set_ylabel("pli")
    axes[0].legend(loc="lower left", framealpha=0.95)
    figure.suptitle("Extensible : 2,6 M de lignes par pli. Fixe : 595 140, "
                    "8 secondes au lieu de 37, et 9,4 % de RMSLE en moins.",
                    fontsize=11)
    enregistrer(figure, "d2_plis.png")


# ------------------------------------------------- D4 : l'erreur par décile


def deciles(err: pd.DataFrame) -> None:
    """Les deux métriques ne regardent pas les mêmes séries."""
    volume = err.groupby(CLES, observed=True)["sales"].sum()
    rang = pd.qcut(volume, 10, labels=False, duplicates="drop")
    err = err.assign(decile=err.set_index(CLES).index.map(rang))

    part = err.groupby("decile", observed=True).agg(
        rmse2=("erreur2", "sum"), rmsle2=("log_erreur2", "sum"))
    part = (part / part.sum() * 100).reset_index()

    figure, axe = plt.subplots(figsize=(11, 3.8))
    largeur = 0.4
    axe.bar(part["decile"] - largeur / 2, part["rmse2"], largeur,
            color=ENCRE, label="part de la RMSE²")
    axe.bar(part["decile"] + largeur / 2, part["rmsle2"], largeur,
            color=MODELE, label="part de la RMSLE²")

    for _, r in part.iterrows():
        if r["rmse2"] > 3:
            axe.text(r["decile"] - largeur / 2, r["rmse2"] + 1.5,
                     f"{r['rmse2']:.1f}", ha="center", fontsize=8, color=ENCRE)
        if r["rmsle2"] > 3:
            axe.text(r["decile"] + largeur / 2, r["rmsle2"] + 1.5,
                     f"{r['rmsle2']:.1f}", ha="center", fontsize=8, color=MODELE)

    axe.set_xlabel("décile de volume (0 = les séries les plus creuses)")
    axe.set_ylabel("part de l'erreur totale, %")
    axe.set_xticks(range(10))
    axe.set_title("Une métrique est une déclaration de qui compte : la RMSE mesure "
                  "le décile 9, la RMSLE les déciles creux\n"
                  "(modèle log1p, cinq plis fixes de 365 jours)", fontsize=10)
    axe.legend()
    enregistrer(figure, "d4_deciles.png")


# ------------------------------------------ E4 : la couverture par quintile


def couverture() -> None:
    """80,28 % est la moyenne de 64 % et de 97 %."""
    pr = pd.read_parquet(config.TRAITE / "backtest_intervalles.parquet")
    sous = pr[pr["pli"] >= 2]
    methodes = {"régression quantile": ("qr_bas", "qr_haut"),
                "résidus globaux": ("res_bas", "res_haut"),
                "résidus par quintile": ("resq_bas", "resq_haut")}
    couleurs = {"régression quantile": TEMOIN, "résidus globaux": ALERTE,
                "résidus par quintile": MODELE}

    figure, axe = plt.subplots(figsize=(11, 3.8))
    x = np.arange(len(ETIQUETTES))
    largeur = 0.26

    for i, (nom, (bas, haut)) in enumerate(methodes.items()):
        valeurs = (sous.groupby("quintile", observed=True)
                   .apply(lambda d, b=bas, h=haut: (
                       (d["sales"] >= d[b]) & (d["sales"] <= d[h])).mean() * 100,
                          include_groups=False)
                   .reindex(ETIQUETTES))
        axe.bar(x + (i - 1) * largeur, valeurs, largeur, label=nom,
                color=couleurs[nom])

    axe.axhline(80, color=ENCRE, linestyle="--", linewidth=1.2)
    axe.text(len(ETIQUETTES) - 0.45, 81.5, "niveau visé : 80 %", fontsize=8,
             color=ENCRE, ha="right")
    axe.set_xticks(x, ETIQUETTES)
    axe.set_ylabel("couverture observée, %")
    axe.set_ylim(55, 105)
    axe.set_title("Couverture conditionnelle : des résidus globaux couvrent 64 % des "
                  "séries creuses et 97 % des grosses, pour 80 % annoncés")
    axe.legend(loc="lower right")
    enregistrer(figure, "e4_couverture.png")


# ------------------------------------------------ E6 : où est l'erreur


def erreur(err: pd.DataFrame) -> None:
    total = err["erreur2"].sum()

    figure, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    par_famille = (err.groupby("family", observed=True)["erreur2"].sum()
                   / total * 100).sort_values(ascending=False).head(8)[::-1]
    axes[0].barh(par_famille.index, par_famille, color=ENCRE)
    axes[0].set_title("par famille (8 premières)")
    axes[0].set_xlabel("part de l'erreur², %")

    par_quintile = (err.groupby("quintile", observed=True)["erreur2"].sum()
                    / total * 100).reindex(ETIQUETTES)
    axes[1].barh(par_quintile.index, par_quintile, color=MODELE)
    axes[1].set_title("par quintile de volume")
    axes[1].set_xlabel("part de l'erreur², %")
    axes[1].text(par_quintile.iloc[-1] - 3, 4, f"{par_quintile.iloc[-1]:.1f} %",
                 va="center", ha="right", color="white", fontsize=9)

    par_regime = (err.groupby("regime", observed=True)["erreur2"].sum()
                  / total * 100).sort_values()
    axes[2].barh(par_regime.index, par_regime, color=NAIVE)
    axes[2].set_title("par régime")
    axes[2].set_xlabel("part de l'erreur², %")

    figure.suptitle("Quinze séries sur 1 635 portent 43 % de l'erreur², "
                    "et le quintile le plus gros en porte 98,6 %", fontsize=11)
    enregistrer(figure, "e6_erreur.png")


# ------------------------------- F : ce que montre le tableau de bord


def apercu(magasin: int = 44, famille: str = "PRODUCE") -> None:
    """Le contenu du tableau de bord pour la série que E6 a désignée.

    Ce n'est pas une capture d'écran : c'est le même tracé, depuis les mêmes
    fichiers que ceux que lit l'application.
    """
    def extraire(chemin: Path) -> pd.DataFrame:
        d = pd.read_parquet(chemin)
        return d[(d["store_nbr"] == magasin)
                 & (d["family"] == famille)].sort_values("date")

    hist = extraire(prevision.APP_HISTORIQUE)
    bt = extraire(prevision.APP_BACKTEST)
    prev = extraire(prevision.APP_PREVISIONS)
    series = pd.read_parquet(prevision.APP_SERIES)
    mesures = series[(series["store_nbr"] == magasin)
                     & (series["family"] == famille)].iloc[0]

    coupure = pd.Timestamp(config.FIN_TRAIN)
    hist = hist[hist["date"] >= coupure - pd.Timedelta(days=119)]

    figure, axe = plt.subplots(figsize=(13, 4.4))
    axe.fill_between(bt["date"], bt["resq_bas"], bt["resq_haut"],
                     color=TEMOIN, alpha=0.3, label="bande 80 % (backtest)")
    axe.fill_between(prev["date"], prev["bas"], prev["haut"],
                     color=MODELE, alpha=0.3, label="bande 80 % (prévision)")
    axe.plot(hist["date"], hist["sales"], "o-", ms=2.5, lw=1.2,
             color=ENCRE, label="réel")
    axe.plot(pd.concat([bt["date"], prev["date"]]),
             pd.concat([bt["prevu"], prev["prevu"]]),
             lw=1.6, color=MODELE, label="modèle")
    axe.plot(pd.concat([bt["date"], prev["date"]]),
             pd.concat([bt["naive"], prev["naive"]]),
             lw=1.4, color=NAIVE, alpha=0.85, label="naïve saisonnière")
    axe.axvline(coupure, color=ALERTE, linestyle="--", linewidth=1.5)
    axe.text(coupure, axe.get_ylim()[1] * 0.98, " coupure d'entraînement ",
             color=ALERTE, fontsize=8, va="top")

    rmse = f"{mesures['RMSE']:,.0f}".replace(",", " ")
    axe.set_title(f"Magasin {magasin} — {famille} : RMSE {rmse}, soit "
                  f"{mesures['× naive']:.2f} fois la naïve saisonnière. "
                  f"Ici, la règle à une ligne bat le modèle.")
    axe.set_ylabel("ventes")
    axe.legend(loc="upper left", ncols=5, framealpha=0.95)
    enregistrer(figure, "f_apercu.png")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    print("figures écrites :")

    plis()

    chemin = config.TRAITE / "analyse_erreurs.parquet"
    if chemin.exists():
        err = pd.read_parquet(chemin)
        deciles(err)
        erreur(err)
    else:
        print("  (analyse_erreurs.parquet absent : lancer le notebook 05, partie E6)")

    if (config.TRAITE / "backtest_intervalles.parquet").exists():
        couverture()

    if prevision.APP_PREVISIONS.exists():
        apercu()
    else:
        print("  (artefacts absents : lancer scripts/produire_artefacts.py)")


if __name__ == "__main__":
    main()
