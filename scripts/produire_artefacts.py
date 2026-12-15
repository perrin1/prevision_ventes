"""Produit les artefacts du tableau de bord. À lancer une fois, après les notebooks.

    python scripts/produire_artefacts.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ventes import prevision

if __name__ == "__main__":
    prevision.produire()
