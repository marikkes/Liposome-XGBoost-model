from pathlib import Path

from db_utils.descriptor_pipeline import calculate_database_descriptors
from api_extra_features import extra_features_from_smiles

BASE_DIR = Path(__file__).resolve().parent.parent.parent

DB_PATH = (
    BASE_DIR
    / "db"
    / "work"
    / "api_properties.db"
)

def calculate_api_descriptors():

    calculate_database_descriptors(
        db_path=DB_PATH,
        table_name="api_properties",
        id_column="api",
        extra_descriptor_fn=extra_features_from_smiles,
    )