import pandas as pd
import sqlite3
import re
from pathlib import Path
import datetime as dt

from liposome_molar_ratios import (
    MolarMassProvider,
    convert_row,
    load_sheet,
    TOTAL_COL,
)

# NEW: parsing of the formulation-process columns
from process_parameters import (
    PROCESS_DB_COLUMNS,
    check_process_columns,
    parse_process_parameters,
)

# NEW: True  -> rows already in the database (same source_sr_no) are UPDATED,
#      False -> every run appends, so re-running the import creates duplicates.
UPDATE_EXISTING = True

_NUM = r"\d+(?:[.,]\d+)?"                      # one number, '.' or ',' decimal
_PM = r"(?:±|\+/-|\+-)"                        # plus/minus sign variants
_MEAN_SD = re.compile(rf"({_NUM})\s*{_PM}\s*({_NUM})")
_MEAN_ONLY = re.compile(rf"({_NUM})")
_MISSING = {"", "NR", "NA", "N/A", "-", "—", "–", "NAN"}

def ensure_conversion_columns(conn):

    # Check that the formulations table exists
    table_exists = conn.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        AND name = 'formulations'
    """).fetchone()

    if table_exists is None:
        raise RuntimeError(
            "The formulations table does not exist. "
            "Initialize the database first."
        )

    # All columns expected by the Excel importer
    additions = {
        "source_sr_no": "TEXT",

        "method": "TEXT",

        "lipid_1": "TEXT",
        "lipid_1_qty_raw": "TEXT",
        "lipid_1_qty": "REAL",
        "lipid_1_mol_fraction": "REAL",

        "lipid_2": "TEXT",
        "lipid_2_qty_raw": "TEXT",
        "lipid_2_qty": "REAL",
        "lipid_2_mol_fraction": "REAL",

        "lipid_3": "TEXT",
        "lipid_3_qty_raw": "TEXT",
        "lipid_3_qty": "REAL",
        "lipid_3_mol_fraction": "REAL",

        "total_lipid_amount_raw": "TEXT",

        "molar_conversion_method": "TEXT",
        "molar_conversion_notes": "TEXT",
        "molar_masses_used": "TEXT",

        "api": "TEXT",
        "api_qty": "REAL",
        "api_qty_raw": "TEXT",
        "api_to_lipid_ratio": "REAL",

        "ee_mean": "REAL",
        "ee_std": "REAL",

        "comments": "TEXT",
        "doi": "TEXT",

        # NEW: process parameters (hydration, solvent, extrusion, coating ...)
        **PROCESS_DB_COLUMNS,
    }

    # Get existing columns
    existing = {
        row[1]
        for row in conn.execute(
            "PRAGMA table_info(formulations)"
        )
    }

    # Add only missing columns
    added = []

    for column, dtype in additions.items():

        if column not in existing:

            conn.execute(
                f"ALTER TABLE formulations "
                f"ADD COLUMN {column} {dtype}"
            )

            added.append(column)

    conn.commit()

    if added:
        print(f"Added missing database columns: {added}")
    else:
        print("Database schema is already up to date.")

def to_float(text):
    """'27,9' -> 27.9 ; '1.5' -> 1.5 ; returns None if text has no number."""
    if text is None:
        return None
    m = re.search(_NUM, str(text))
    return float(m.group().replace(",", ".")) if m else None

# ---------- 1. Hjelpefunksjon for EE parsing ----------
def parse_ee(value):
    """Return (mean, std). std is None when not reported. (None, None) if unparseable."""
    if value is None:
        return None, None
    # Excel turned something like '27.1' into a date -> cannot be recovered reliably
    if isinstance(value, (dt.datetime, dt.date, pd.Timestamp)):
        return None, None
    if isinstance(value, (int, float)):
        if pd.isna(value) or value < 0:
            return None, None
        return float(value), None

    s = str(value).replace("\u00a0", " ").replace("%", "").strip()
    s = s.lstrip("~≈ ").strip()
    if s.upper() in _MISSING:
        return None, None

    m = _MEAN_SD.fullmatch(s)
    if m:
        return to_float(m.group(1)), to_float(m.group(2))
    m = _MEAN_ONLY.fullmatch(s)
    if m:
        return to_float(m.group(1)), None

    # several compounds in one cell, ranges, free text ... -> don't guess
    return None, None


# NEW: insert new rows, update rows that were imported before
def _py(v):
    """numpy/NaN -> plain Python / None so sqlite3 can bind it."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v.item() if hasattr(v, "item") else v


def write_records(conn, df_db):

    if not UPDATE_EXISTING:
        df_db.to_sql("formulations", conn, if_exists="append", index=False)
        print(f"Inserted {len(df_db)} rows (UPDATE_EXISTING = False).")
        return

    dupes = conn.execute("""
        SELECT source_sr_no, COUNT(*) FROM formulations
        WHERE source_sr_no IS NOT NULL
        GROUP BY source_sr_no HAVING COUNT(*) > 1
    """).fetchall()
    if dupes:
        print(f"WARNING: {len(dupes)} source_sr_no values already occur more than once "
              f"in the database (e.g. {dupes[:3]}). Only one copy of each is updated.")

    existing = dict(conn.execute(
        "SELECT source_sr_no, rowid FROM formulations WHERE source_sr_no IS NOT NULL"
    ).fetchall())

    columns = list(df_db.columns)
    set_clause = ", ".join(f"{c} = ?" for c in columns)

    updates, inserts = [], []
    for rec in df_db.to_dict("records"):
        values = {k: _py(v) for k, v in rec.items()}
        rowid = existing.get(values["source_sr_no"])
        if rowid is None:
            inserts.append(values)
        else:
            updates.append([values[c] for c in columns] + [rowid])

    if updates:
        conn.executemany(
            f"UPDATE formulations SET {set_clause} WHERE rowid = ?",
            updates
        )
    if inserts:
        pd.DataFrame(inserts, columns=columns).to_sql(
            "formulations", conn, if_exists="append", index=False
        )
    conn.commit()

    print(f"Inserted {len(inserts)} new rows, updated {len(updates)} existing rows.")


# ---------- 2. Les Excel ----------
BASE_DIR = Path(__file__).resolve().parent.parent

# ---------- Load standardized Excel dataset ----------

excel_path = (
    BASE_DIR
    / "data"
    / "excel"
    / "Peptide APIs list.xlsx"
)

df = load_sheet(
    excel_path,
    sheet="Standardized dataset"
)

# NEW: stop early if a process column is missing / renamed in the sheet
missing_headers = check_process_columns(df)
if missing_headers:
    raise KeyError(f"Missing columns in the Excel sheet: {missing_headers}")

# ---------- Initialize molar mass provider ----------

overrides_path = BASE_DIR / "data" / "molar_mass_overrides.csv"

provider = MolarMassProvider(
    overrides_path=overrides_path if overrides_path.exists() else None,
    cache_path=BASE_DIR / "data" / "pubchem_cache.json",
    offline=False,
)

# ---------- Convert rows ----------

records = []
manual_count = 0
process_warnings = []   # NEW

for _, row in df.iterrows():

    result = convert_row(
        row,
        provider,
        lenient=False
    )

    # Ignore rows requiring manual review
    if result.status != "OK":
        manual_count += 1
        continue

    # Convert lipid percentages to fractions (0–1)
    mol_fractions = [
        None if x is None else x / 100
        for x in result.lipid_pct
    ]

    # Parse EE using your existing function
    ee_raw = row.get("EE (%)", row.get("EE%"))
    ee_mean, ee_std = parse_ee(ee_raw)

    # Preserve the original quantities as text
    def raw_value(value):
        return None if pd.isna(value) else str(value).strip()

    # Keep numeric quantities where they are directly interpretable.
    # Always interpret comma as a decimal separator.
    def numeric_value(value):

        if value is None:
            return None

        if pd.isna(value):
            return None

        if isinstance(value, str):

            value = value.strip().replace("\u00a0", " ")

            if not value:
                return None

            # Only accept cells containing a single numeric value
            if not re.fullmatch(
                r"[+-]?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?",
                value
            ):
                return None

            value = value.replace(",", ".")

        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None

        return None if pd.isna(number) else number

    # NEW: process parameters (NR / blank -> None -> NULL in the database)
    process_values, warns = parse_process_parameters(row)
    process_warnings += [(result.sr, w) for w in warns]

    record = {
        "source_sr_no": result.sr,

        "method": raw_value(row.get("Primary method")),

        "lipid_1": raw_value(row.get("L-1")),
        "lipid_2": raw_value(row.get("L-2")),
        "lipid_3": raw_value(row.get("L-3")),

        "lipid_1_qty": numeric_value(row.get("Qty")),
        "lipid_2_qty": numeric_value(row.get("Qty2")),
        "lipid_3_qty": numeric_value(row.get("Qty3")),

        "lipid_1_qty_raw": raw_value(row.get("Qty")),
        "lipid_2_qty_raw": raw_value(row.get("Qty2")),
        "lipid_3_qty_raw": raw_value(row.get("Qty3")),

        "lipid_1_mol_fraction": mol_fractions[0],
        "lipid_2_mol_fraction": mol_fractions[1],
        "lipid_3_mol_fraction": mol_fractions[2],

        "api": raw_value(row.get("Drug")),
        "api_qty": numeric_value(row.get("Qty of drug")),
        "api_qty_raw": raw_value(row.get("Qty of drug")),

        "api_to_lipid_ratio": result.api_to_lipid,

        "total_lipid_amount_raw": raw_value(row.get(TOTAL_COL)),

        "ee_mean": ee_mean,
        "ee_std": ee_std,

        "doi": raw_value(row.get("DOI")),
        "comments": raw_value(row.get("Comments")),

        "molar_conversion_method": " | ".join(result.method),
        "molar_conversion_notes": " | ".join(result.notes),

        "molar_masses_used": "; ".join(
            f"{name}: {mw:.2f}"
            for name, mw in result.mw_used.items()
        ),

        **process_values,   # NEW
    }

    records.append(record)


print(f"Successfully converted: {len(records)}")
print(f"Skipped for manual review: {manual_count}")

# NEW: show data-quality warnings from the process columns
if process_warnings:
    print(f"\n{len(process_warnings)} warning(s) in the process columns:")
    for sr, w in process_warnings:
        print(f"  Sr. no. {sr}: {w}")

# ---------- 5. Skriv til SQLite ----------
df_db = pd.DataFrame(records)

if df_db.empty:
    raise RuntimeError("No successfully converted rows to import.")

work_db_path = BASE_DIR / "db" / "work" / "formulations_work.db"

with sqlite3.connect(work_db_path) as conn:

    ensure_conversion_columns(conn)

    write_records(conn, df_db)   # NEW (replaces df_db.to_sql(..., if_exists="append"))

print("Successfully imported converted formulations.")