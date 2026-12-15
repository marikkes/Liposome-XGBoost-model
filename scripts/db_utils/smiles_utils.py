from pathlib import Path
import sqlite3
import pandas as pd
import pubchempy as pcp
import re

from rdkit import Chem

def get_smiles_from_pubchem(
    name,
    synonyms=None
):
    """
    Retrieve SMILES from PubChem.
    Tries the main name first, then synonyms.
    """

    search_names = [name]

    if synonyms and name in synonyms:
        search_names.extend(
            synonyms[name]
        )


    for search_name in search_names:

        try:

            compounds = pcp.get_compounds(
                search_name,
                "name"
            )

            if compounds:

                print(
                    f"  ✓ Found using '{search_name}'"
                )

                # isomeric_smiles is preferred
                return compounds[0].isomeric_smiles


        except Exception:
            continue


    return None



def add_smiles_columns(
    conn,
    table_name
):

    cursor = conn.cursor()

    cursor.execute(
        f"PRAGMA table_info({table_name})"
    )

    columns = [
        row[1]
        for row in cursor.fetchall()
    ]


    if "smiles" not in columns:

        cursor.execute(
            f"""
            ALTER TABLE {table_name}
            ADD COLUMN smiles TEXT
            """
        )


    if "smiles_source" not in columns:

        cursor.execute(
            f"""
            ALTER TABLE {table_name}
            ADD COLUMN smiles_source TEXT
            """
        )


    conn.commit()

def _api_key(name):
    """Normalize API names for case-insensitive matching."""
    return " ".join(str(name).strip().casefold().split())


def load_smiles_overrides(overrides_path):
    """
    Load and validate manually curated SMILES.

    Manual overrides always take priority over PubChem.
    """

    if overrides_path is None:
        return {}

    overrides_path = Path(overrides_path)

    if not overrides_path.exists():
        raise FileNotFoundError(
            f"SMILES override file not found: {overrides_path}"
        )

    override_df = pd.read_csv(
        overrides_path,
        dtype=str,
        keep_default_na=False
    )

    required_columns = {"api", "smiles"}

    missing = required_columns - set(override_df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in SMILES override file: {missing}"
        )

    overrides = {}

    for _, row in override_df.iterrows():

        api = row["api"].strip()
        smiles = row["smiles"].strip()
        source = row["smiles_source"].strip()

        if not api or not smiles:
            continue

        key = _api_key(api)

        if key in overrides:
            raise ValueError(
                f"Duplicate SMILES override for API: {api}"
            )

        # Remove formatting escapes before parentheses.
        smiles = smiles.replace(r"\(", "(").replace(r"\)", ")")

        # Validate using RDKit.
        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            raise ValueError(
                f"Invalid SMILES for {api} in {overrides_path}"
            )

        # Count explicitly specified atom stereocentres.
        chiral_centres = Chem.FindMolChiralCenters(
            mol,
            includeUnassigned=True,
            includeCIP=True
        )

        defined_centres = sum(
            label != "?"
            for _, label in chiral_centres
        )

        require_stereo = (
            row.get("require_stereochemistry", "")
            .strip()
            .lower()
            in {"true", "yes", "y", "1"}
        )

        if require_stereo and defined_centres == 0:
            raise ValueError(
                f"{api} requires defined stereochemistry, "
                "but no defined atom stereocentres were found."
            )

        # Store canonical isomeric SMILES.
        canonical_smiles = Chem.MolToSmiles(
            mol,
            isomericSmiles=True
        )

        overrides[key] = {
            "smiles": canonical_smiles,
            "source": source,
            "defined_stereocentres": defined_centres
        }

        print(
            f"Validated manual SMILES override: {api} "
            f"({defined_centres} defined stereocentres)"
        )

    return overrides

def fetch_smiles(
    db_path,
    table_name,
    id_column,
    synonyms=None,
    overrides_path=None
):

    # Load and validate manual overrides before modifying the database.
    overrides = load_smiles_overrides(overrides_path)

    with sqlite3.connect(db_path) as conn:

        add_smiles_columns(
            conn,
            table_name
        )

        df = pd.read_sql(
            f"""
            SELECT *
            FROM {table_name}
            """,
            conn
        )

        print(f"\nLoaded {len(df)} APIs.")

        if overrides:
            print(f"Manual SMILES overrides: {len(overrides)}")

        for idx, row in df.iterrows():

            name = row[id_column]
            key = _api_key(name)

            # -------------------------------------
            # 1. Manual override has highest priority
            # -------------------------------------

            if key in overrides:

                override = overrides[key]

                df.at[idx, "smiles"] = override["smiles"]
                df.at[idx, "smiles_source"] = override["source"]

                print(
                    f"Using manual SMILES override: {name}"
                )

                continue

            # -------------------------------------
            # 2. Preserve existing SMILES
            # -------------------------------------

            existing_smiles = row["smiles"]

            if (
                pd.notna(existing_smiles)
                and str(existing_smiles).strip()
            ):
                continue

            # -------------------------------------
            # 3. Otherwise fetch from PubChem
            # -------------------------------------

            smiles = get_smiles_from_pubchem(
                name,
                synonyms
            )

            if smiles:

                mol = Chem.MolFromSmiles(smiles)

                if mol is None:
                    print(
                        f"Invalid PubChem SMILES: {name}"
                    )
                    df.at[idx, "smiles_source"] = "Invalid PubChem SMILES"
                    continue

                df.at[idx, "smiles"] = Chem.MolToSmiles(
                    mol,
                    isomericSmiles=True
                )

                df.at[idx, "smiles_source"] = "PubChem"

                print(
                    f"Found SMILES: {name}"
                )

            else:

                df.at[idx, "smiles_source"] = "Not found"

                print(
                    f"No SMILES found: {name}"
                )

        # -------------------------------------
        # 4. Update database
        # -------------------------------------

        for _, row in df.iterrows():

            conn.execute(
                f"""
                UPDATE {table_name}
                SET smiles = ?,
                    smiles_source = ?
                WHERE {id_column} = ?
                """,
                (
                    row["smiles"],
                    row["smiles_source"],
                    row[id_column]
                )
            )

        conn.commit()

    print("\nSMILES update completed!")