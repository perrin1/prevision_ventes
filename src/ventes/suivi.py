

from __future__ import annotations

import re
import subprocess
import tempfile
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from . import config

EXPERIENCE: str = "prevision_ventes"
MESURES: tuple[str, ...] = ("RMSE", "MAE", "RMSLE")


def propre(nom: str) -> str:
    ascii_ = unicodedata.normalize("NFKD", nom).encode("ascii", "ignore").decode()
    return re.sub(r"[^0-9A-Za-z_]+", "_", ascii_.replace("%", "pct")).strip("_")


def demarrer(nom: str = EXPERIENCE, racine: Path | None = None) -> str:

    racine = racine or config.RACINE
    (racine / "mlruns").mkdir(parents=True, exist_ok=True)
    (racine / "mlartifacts").mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(f"sqlite:///{(racine / 'mlruns' / 'suivi.db').as_posix()}")
    if mlflow.get_experiment_by_name(nom) is None:
        mlflow.create_experiment(
            nom, artifact_location=(racine / "mlartifacts").as_uri())
    mlflow.set_experiment(nom)
    return mlflow.get_tracking_uri()


def commit() -> str:

    def git(*args: str) -> str:
        return subprocess.run(("git", *args), cwd=config.RACINE, text=True,
                              capture_output=True, check=True).stdout.strip()

    try:
        return git("rev-parse", "--short", "HEAD") + (
            "-sale" if git("status", "--porcelain") else "")
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "inconnu"


def protocole(plis, variables: Iterable[str], cible: str,
              recalage: bool) -> dict[str, Any]:

    debuts = {p.train_debut for p in plis}
    tailles = {(p.train_fin - p.train_debut).days + 1 for p in plis}

    return {
        "horizon": config.HORIZON,
        "fenetre": f"fixe_{tailles.pop()}j" if len(debuts) > 1 else "extensible",
        "n_plis": len(plis),
        "test_fin_max": max(p.test_fin for p in plis).date().isoformat(),
        "recalage_origine": recalage,
        "n_variables": len(list(variables)),
        "cible": cible,
    }


def journaliser(
    nom: str,
    params: dict[str, Any],
    table: pd.DataFrame,
    *,
    metriques: dict[str, float] | None = None,
    artefacts: dict[str, pd.DataFrame] | None = None,
    tags: dict[str, str] | None = None,
    imbrique: bool = False,
) -> str:

    limite = params.get("test_fin_max")
    assert limite is None or pd.Timestamp(limite).date() <= config.FIN_TRAIN, \
        f"score calculé après {config.FIN_TRAIN} : le test final est consommé"

    with mlflow.start_run(run_name=nom, nested=imbrique) as execution:
        mlflow.set_tags({"commit": commit(), **(tags or {})})
        mlflow.log_params({propre(k): v for k, v in params.items()})

        for mesure in table.columns:
            serie = pd.to_numeric(table[mesure], errors="coerce").dropna()
            if serie.empty:
                continue
            cle = propre(mesure)
            for pli, valeur in serie.items():
                mlflow.log_metric(cle, float(valeur), step=int(pli))
            mlflow.log_metric(f"{cle}_moyenne", float(serie.mean()))
            if len(serie) > 1 and serie.min() > 0:
                mlflow.log_metric(f"{cle}_etendue_pct",
                                  float((serie.max() / serie.min() - 1) * 100))

        for cle, valeur in (metriques or {}).items():
            mlflow.log_metric(propre(cle), float(valeur))

        with tempfile.TemporaryDirectory() as dossier:
            for fichier, contenu in (artefacts or {}).items():
                chemin = Path(dossier) / fichier
                contenu.to_csv(chemin, encoding="utf-8")
                mlflow.log_artifact(str(chemin))

        return execution.info.run_id


def par_pli(predictions: pd.DataFrame, colonne: str,
            verite: str = "sales") -> pd.DataFrame:
    from .validation import mesurer

    return predictions.groupby("pli").apply(
        lambda x: pd.Series(mesurer(x[verite].to_numpy(), x[colonne].to_numpy())),
        include_groups=False)


def poids(racine: Path | None = None) -> str:
    racine = racine or config.RACINE
    bouts = []
    for nom in ("mlruns", "mlartifacts"):
        d = racine / nom
        fichiers = [f for f in d.rglob("*") if f.is_file()] if d.exists() else []
        bouts.append(f"{nom} {sum(f.stat().st_size for f in fichiers) / 1e6:.1f} Mo"
                     f" ({len(fichiers)} fichiers)")
    return " | ".join(bouts)


def commande_ui(racine: Path | None = None) -> str:
    racine = racine or config.RACINE
    return ("mlflow ui --backend-store-uri "
            f"sqlite:///{(racine / 'mlruns' / 'suivi.db').as_posix()}"
            f" --default-artifact-root {(racine / 'mlartifacts').as_uri()}")
