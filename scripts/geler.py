"""Gèle le projet : versions exactes des dépendances et empreintes des données.

`pyproject.toml` déclare ce avec quoi le projet est **compatible** (`>=`).
Les fichiers produits ici déclarent ce avec quoi il a **effectivement tourné**
(`==`). Les deux sont nécessaires et ne disent pas la même chose : le premier
sert à installer, le second à reproduire.

La fermeture transitive est calculée depuis l'environnement installé, pas
depuis un `pip freeze` : l'environnement de travail contient des paquets
d'autres projets, et les embarquer ferait mentir le gel.

    python scripts/geler.py
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import platform
import re
import sys
from pathlib import Path

from packaging.requirements import Requirement

RACINE = Path(__file__).resolve().parents[1]

# Les marqueurs qui changent d'une machine à l'autre, et eux seuls, sont repris
# dans le verrou : ceux qui portent sur la version de Python n'ont pas de sens
# dans un fichier déjà épinglé à une version de Python.
PLATEFORME = re.compile(r"sys_platform|platform_system|platform_machine|os_name")

RUNTIME = ("pandas", "numpy", "pyarrow", "matplotlib", "seaborn", "scipy",
           "statsmodels", "scikit-learn", "lightgbm", "mlflow", "streamlit")
DEV = ("jupyter", "ipykernel", "nbformat", "pytest", "ruff", "mypy", "nbstripout")

DONNEES = ("train.csv", "test.csv", "stores.csv", "oil.csv",
           "holidays_events.csv", "transactions.csv", "sample_submission.csv")

ENTETE = """# Gelé par `python scripts/geler.py` — ne pas éditer à la main.
# Fermeture transitive des dépendances {quoi} déclarées dans pyproject.toml,
# aux versions avec lesquelles les résultats du README ont été produits.
# Python {python} — {plateforme}
#
#     python -m pip install -r {fichier}
"""


def fermeture(racines: tuple[str, ...]) -> dict[str, tuple[str, str | None]]:
    """Les paquets atteignables depuis `racines`, leur version et leur marqueur.

    Le marqueur compte : `pywin32` n'existe pas sous Linux, et un verrou qui
    l'exigerait sans condition ferait échouer l'installation ailleurs que sur
    la machine du gel. Un paquet ne garde un marqueur que si **tous** les
    chemins qui y mènent en portent un ; dès qu'un chemin est inconditionnel,
    le paquet l'est aussi.
    """
    versions: dict[str, str] = {}
    marqueurs: dict[str, set[str | None]] = {}
    pile: list[tuple[str, str | None]] = [(nom, None) for nom in racines]
    vus: set[tuple[str, str | None]] = set()

    while pile:
        nom, marqueur = pile.pop()
        cle = nom.lower().replace("_", "-")
        if (cle, marqueur) in vus:
            continue
        vus.add((cle, marqueur))
        marqueurs.setdefault(cle, set()).add(marqueur)

        if cle in versions:
            continue
        try:
            dist = md.distribution(nom)
        except md.PackageNotFoundError:
            print(f"  ATTENTION : {nom} n'est pas installé, il sera absent du gel")
            marqueurs.pop(cle, None)
            continue

        versions[cle] = dist.version
        for brut in dist.requires or []:
            exigence = Requirement(brut)
            # Un `extra` non demandé n'est pas une dépendance du projet.
            if exigence.marker and not exigence.marker.evaluate({"extra": ""}):
                continue
            texte = str(exigence.marker) if exigence.marker else None
            herite = texte if (texte and PLATEFORME.search(texte)) else marqueur
            pile.append((exigence.name, herite))

    sortie = {}
    for cle, version in sorted(versions.items()):
        vus_marqueurs = marqueurs.get(cle, {None})
        retenu = (next(iter(vus_marqueurs))
                  if len(vus_marqueurs) == 1 and None not in vus_marqueurs
                  else None)
        sortie[cle] = (version, retenu)
    return sortie


def ecrire(fichier: Path, paquets: dict[str, tuple[str, str | None]],
           quoi: str) -> None:
    entete = ENTETE.format(quoi=quoi, python=platform.python_version(),
                           plateforme=platform.platform(terse=True),
                           fichier=fichier.name)
    corps = "".join(
        f"{nom}=={version}" + (f" ; {marqueur}\n" if marqueur else "\n")
        for nom, (version, marqueur) in paquets.items())
    fichier.write_text(entete + "\n" + corps, encoding="utf-8")
    print(f"  {fichier.relative_to(RACINE)} : {len(paquets)} paquets")


def empreinte(chemin: Path) -> dict[str, object]:
    """SHA-256 par blocs : `train.csv` pèse 122 Mo."""
    somme = hashlib.sha256()
    with chemin.open("rb") as fichier:
        for bloc in iter(lambda: fichier.read(1 << 20), b""):
            somme.update(bloc)
    return {"octets": chemin.stat().st_size, "sha256": somme.hexdigest()}


def main() -> None:
    print("versions des dépendances :")
    ecrire(RACINE / "requirements.txt", fermeture(RUNTIME), "d'exécution")
    ecrire(RACINE / "requirements-dev.txt", fermeture(RUNTIME + DEV), "complètes")

    print("\nempreintes des données brutes :")
    brut = RACINE / "data" / "raw"
    empreintes: dict[str, object] = {}
    for nom in DONNEES:
        chemin = brut / nom
        if not chemin.exists():
            print(f"  ATTENTION : {nom} absent")
            continue
        empreintes[nom] = empreinte(chemin)
        print(f"  {nom:26s} {empreintes[nom]['octets'] / 1e6:7.1f} Mo  "
              f"{empreintes[nom]['sha256'][:16]}…")

    (brut.parent / "EMPREINTES.json").write_text(
        json.dumps({
            "source": "Kaggle — store-sales-time-series-forecasting",
            "python": platform.python_version(),
            "plateforme": platform.platform(terse=True),
            "fichiers": empreintes,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n  data/EMPREINTES.json : {len(empreintes)} fichiers")
    print(f"\npython {sys.version.split()[0]} — gel terminé")


if __name__ == "__main__":
    main()
