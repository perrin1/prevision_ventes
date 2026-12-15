from pathlib import Path
from typing import Final
import datetime as dt


RACINE: Final[Path] = Path(__file__).resolve().parents[2]

DONNEES: Final[Path] = RACINE / "data"
BRUT: Final[Path] = DONNEES / "raw"
INTERIM: Final[Path] = DONNEES / "interim"
TRAITE: Final[Path] = DONNEES / "processed"

MODELES: Final[Path] = RACINE / "models"
FIGURES: Final[Path] = RACINE / "rapports" / "figures"


VENTES: Final[Path] = BRUT / "train.csv"
MAGASINS: Final[Path] = BRUT / "stores.csv"
PETROLE: Final[Path] = BRUT / "oil.csv"
FERIES: Final[Path] = BRUT / "holidays_events.csv"
TRANSACTIONS: Final[Path] = BRUT / "transactions.csv"



DEBUT: Final[dt.date] = dt.date(2013, 1, 1)
FIN: Final[dt.date] = dt.date(2017, 8, 15)

HORIZON: Final[int] = 15

FIN_TRAIN: Final[dt.date] = FIN - dt.timedelta(days=HORIZON)