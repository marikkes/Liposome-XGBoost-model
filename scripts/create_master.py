import sqlite3
from pathlib import Path
from datetime import date

BASE_DIR = Path(__file__).resolve().parent.parent

today = date.today().isoformat()  # YYYY-MM-DD
db_path = BASE_DIR / "db" / "master" / f"formulations_{today}.db"

db_path.parent.mkdir(parents=True, exist_ok=True)

conn = sqlite3.connect(db_path)
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS formulations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,

    source_sr_no TEXT,
    method TEXT,

    lipid_1 TEXT,
    lipid_1_qty_raw TEXT,
    lipid_1_qty REAL,
    lipid_1_mol_fraction REAL,

    lipid_2 TEXT,
    lipid_2_qty_raw TEXT,
    lipid_2_qty REAL,
    lipid_2_mol_fraction REAL,

    lipid_3 TEXT,
    lipid_3_qty_raw TEXT,
    lipid_3_qty REAL,
    lipid_3_mol_fraction REAL,
    
    total_lipid_amount_raw TEXT,

    molar_conversion_method TEXT,
    molar_conversion_notes TEXT,
    molar_masses_used TEXT,

    api TEXT,
    api_qty REAL,
    api_qty_raw TEXT,
    api_to_lipid_ratio REAL,

    ee_mean REAL,
    ee_std REAL,

    comments TEXT,
    doi TEXT
);
""")

conn.commit()
conn.close()

print(f"✅ Initial master opprettet: {db_path.name}")