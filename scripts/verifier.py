"""Vérifie que l'environnement et les données correspondent au gel.

Entre « le code tourne » et « le code reproduit les chiffres du README », il y
a l'environnement et les données. Ce script dit lequel des deux a bougé, avant
qu'un écart de résultat ne soit attribué au modèle.

    python scripts/verifier.py

Code de sortie 0 si tout concorde, 1 sinon.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import platform
import sys
from pathlib import Path

from packaging.requirements import Requirement

RACINE = Path(__file__).resolve().parents[1]
EMPREINTES = RACINE / "data" / "EMPREINTES.json"
VERROU = RACINE / "requirements.txt"

PYTHON_MINIMAL = (3, 12)
OK, ECART, ABSENT = "ok", "écart", "absent"


def verifier_python(attendu: str | None) -> list[tuple[str, str, str]]:
    courant = platform.python_version()
    majeur_mineur = tuple(int(x) for x in courant.split(".")[:2])

    if majeur_mineur < PYTHON_MINIMAL:
        etat = ECART
    elif attendu and courant != attendu:
        etat = "mineur"
    else:
        etat = OK
    return [("python", f"{courant} (gelé : {attendu or '?'})", etat)]


def verifier_paquets() -> list[tuple[str, str, str]]:
    if not VERROU.exists():
        return [("requirements.txt", "absent — lancer scripts/geler.py", ABSENT)]

    resultats = []
    for ligne in VERROU.read_text(encoding="utf-8").splitlines():
        ligne = ligne.strip()
        if not ligne or ligne.startswith("#"):
            continue

        exigence = Requirement(ligne)
        # Un paquet marqué pour une autre plateforme n'a pas à être installé ici.
        if exigence.marker and not exigence.marker.evaluate():
            continue
        attendu = str(exigence.specifier).removeprefix("==")

        try:
            installe = md.version(exigence.name)
        except md.PackageNotFoundError:
            resultats.append((exigence.name, f"absent (gelé : {attendu})", ABSENT))
            continue
        if installe != attendu:
            resultats.append((exigence.name, f"{installe} (gelé : {attendu})", ECART))
    return resultats


def verifier_donnees() -> list[tuple[str, str, str]]:
    if not EMPREINTES.exists():
        return [("EMPREINTES.json", "absent — lancer scripts/geler.py", ABSENT)]

    gel = json.loads(EMPREINTES.read_text(encoding="utf-8"))
    brut = RACINE / "data" / "raw"
    resultats = []

    for nom, attendu in gel["fichiers"].items():
        chemin = brut / nom
        if not chemin.exists():
            resultats.append((nom, "absent de data/raw/", ABSENT))
            continue
        if chemin.stat().st_size != attendu["octets"]:
            resultats.append((nom, f"taille {chemin.stat().st_size} "
                                   f"≠ {attendu['octets']}", ECART))
            continue

        somme = hashlib.sha256()
        with chemin.open("rb") as fichier:
            for bloc in iter(lambda: fichier.read(1 << 20), b""):
                somme.update(bloc)
        if somme.hexdigest() != attendu["sha256"]:
            resultats.append((nom, "contenu différent (sha256)", ECART))

    return resultats


def main() -> int:
    gel = (json.loads(EMPREINTES.read_text(encoding="utf-8"))
           if EMPREINTES.exists() else {})

    sections = {
        "interpréteur": verifier_python(gel.get("python")),
        "dépendances": verifier_paquets(),
        "données brutes": verifier_donnees(),
    }

    probleme = False
    for titre, resultats in sections.items():
        fautifs = [r for r in resultats if r[2] in (ECART, ABSENT)]
        if not fautifs:
            print(f"  {titre:16s} conforme au gel")
            continue
        probleme = probleme or any(r[2] in (ECART, ABSENT) for r in fautifs)
        print(f"  {titre:16s} {len(fautifs)} écart(s) :")
        for nom, detail, etat in fautifs[:15]:
            print(f"      [{etat:6s}] {nom:28s} {detail}")
        if len(fautifs) > 15:
            print(f"      … et {len(fautifs) - 15} de plus")

    artefacts = [f for f in (
        RACINE / "data" / "processed" / "app_previsions.parquet",
        RACINE / "data" / "processed" / "app_backtest.parquet",
        RACINE / "data" / "processed" / "app_historique.parquet",
        RACINE / "data" / "processed" / "app_series.parquet",
        RACINE / "data" / "processed" / "app_meta.json",
        RACINE / "models" / "modele_final.pkl",
    ) if not f.exists()]
    if artefacts:
        print(f"  {'tableau de bord':16s} {len(artefacts)} artefact(s) manquant(s) — "
              "lancer scripts/produire_artefacts.py")
    else:
        print(f"  {'tableau de bord':16s} artefacts présents")

    print("\n" + ("des écarts ont été trouvés : les chiffres du README ne sont "
                  "pas garantis" if probleme else
                  "tout concorde : les chiffres du README sont reproductibles"))
    return 1 if probleme else 0


if __name__ == "__main__":
    sys.exit(main())
