from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from db_utils.smiles_utils import fetch_smiles
from db_utils.pubchem_synonyms import PUBCHEM_API_SYNONYMS

# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parent.parent.parent

DB_PATH = (
    BASE_DIR
    / "db"
    / "work"
    / "api_properties.db"
)

OVERRIDES_PATH = (
    BASE_DIR
    / "data"
    / "api_smiles_overrides.csv"
)

def fetch_api_smiles():

    fetch_smiles(
        db_path=DB_PATH,
        table_name="api_properties",
        id_column="api",
        synonyms=PUBCHEM_API_SYNONYMS,
        overrides_path=OVERRIDES_PATH
    )