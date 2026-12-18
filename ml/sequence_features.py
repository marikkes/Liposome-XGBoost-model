"""
Sequence-based features for peptide/protein APIs.

Two kinds of features
---------------------
1. STATIC (one value per API, prefix "seq_"): length, pI, charge at pH 7.4,
   GRAVY, aromaticity, fractions of basic/acidic/hydrophobic residues and the
   Eisenberg hydrophobic moment. Written into api_properties.db so they flow
   through the normal API merge in make_dataset (column becomes api_seq_*).

2. ROW-LEVEL (vary per formulation):
     seq_charge_at_hydration_ph : peptide net charge at THAT row's hydration pH
     net_lipid_charge           : weighted charge of the lipid mixture
     charge_interaction         : product of the two (negative = attraction)
   These can help within an API, because pH and lipids change between rows.

Input: data/api_sequences.csv (see template). Chains are separated by "/".
Terminal flags can be given once ("yes") or per chain ("no/yes").

Charges are Henderson-Hasselbalch estimates with fixed textbook pKa values.
They ignore local pKa shifts, so treat them as approximations.
"""

import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

BASE_DIR = Path(__file__).resolve().parent.parent
SEQ_CSV = BASE_DIR / "data" / "api_sequences.csv"

STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
# "X" = non-standard residue without an ionisable side chain (e.g. pyroglutamate).
# It counts towards length but is ignored in charge and composition.
ALLOWED = STANDARD | {"X"}

# Cell values that mean "unknown / not available" in the CSV
MISSING_MARKERS = {"x", "?", "n/a", "na", "none", "-"}

# pKa values (same defaults as Biopython's IsoelectricPoint)
POS_PKA = {"Nterm": 9.0, "K": 10.0, "R": 12.0, "H": 5.98}
NEG_PKA = {"Cterm": 2.0, "D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}

# Eisenberg consensus hydrophobicity scale
EISENBERG = {
    "A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29, "Q": -0.85,
    "E": -0.74, "G": 0.48, "H": -0.40, "I": 1.38, "L": 1.06, "K": -1.50,
    "M": 0.64, "F": 1.19, "P": 0.12, "S": -0.18, "T": -0.05, "W": 0.81,
    "Y": 0.26, "V": 1.08,
}
HYDROPHOBIC = set("AILMFVW")

# Approximate net charge of each lipid at neutral pH (check against your lipids).
LIPID_CHARGE = {
    # anionic
    "DSPG": -1, "DMPG": -1, "DPPG": -1, "Phosphatidyl Glycerol": -1,
    "DCP": -1, "CHEMS": -1, "Palmitic acid": -1,
    "DSPE-PEG": -1, "MPB-PE": -1,
    # cationic
    "DOTAP": 1, "DMTAP": 1, "Stearylamine": 1,
    # neutral / zwitterionic
    "Soy PC": 0, "HEPC": 0, "DSPC": 0, "DPPC": 0, "DAPC": 0, "DOPE": 0,
    "L-alpha-lecithin": 0, "Egg PC": 0, "DMPC": 0, "Chol": 0,
    "Tween 80": 0, "Sp80": 0,
}


# ---------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------
def _clean(value):
    """Strip a CSV cell; markers like 'x' or '?' count as empty."""
    value = str(value).strip()
    return "" if value.lower() in MISSING_MARKERS else value


def _flag(value):
    return _clean(value).lower() in {"1", "true", "yes", "y"}


def _chain_flags(value, n_chains, api, column):
    """
    One flag for all chains ("yes") or one per chain separated by "/"
    ("no/yes"), in the same order as the chains in the sequence cell.
    """
    text = str(value).strip()
    if "/" in text:
        parts = [_flag(p) for p in text.split("/")]
        if len(parts) != n_chains:
            raise ValueError(
                f"{api}: {column} has {len(parts)} values but the sequence "
                f"has {n_chains} chains."
            )
        return parts
    return [_flag(text)] * n_chains


def load_sequence_table(csv_path=SEQ_CSV):
    """
    Returns dict api -> info. Rows with empty sequence are skipped (the API
    simply gets no sequence features = NaN).
    """
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    info = {}
    for _, row in df.iterrows():
        api = row["api"].strip()
        seq = _clean(row["sequence"]).replace(" ", "").upper()
        if not api or not seq:
            continue
        chains = [c for c in seq.split("/") if c]
        bad = sorted({a for c in chains for a in c if a not in ALLOWED})
        if bad:
            raise ValueError(
                f"{api}: non-standard letters {bad} in sequence. "
                "Use X for a non-standard residue, or leave the sequence empty."
            )
        info[api] = {
            "chains": chains,
            "n_disulfides": int(_clean(row.get("n_disulfides", "")) or 0),
            "c_term_amidated": _chain_flags(
                row.get("c_term_amidated", ""), len(chains), api, "c_term_amidated"),
            "n_term_blocked": _chain_flags(
                row.get("n_term_blocked", ""), len(chains), api, "n_term_blocked"),
            "charge_correction": float(_clean(row.get("charge_correction", "")) or 0.0),
        }
    return info


# ---------------------------------------------------------------------
# Charge, pI
# ---------------------------------------------------------------------
def net_charge(info, ph):
    """Net charge at a given pH for one API (all chains together)."""
    seq = "".join(info["chains"])
    free_cys = max(0, seq.count("C") - 2 * info["n_disulfides"])

    pos = 0.0
    for aa in ("K", "R", "H"):
        pos += seq.count(aa) / (1.0 + 10 ** (ph - POS_PKA[aa]))
    n_free_n = sum(1 for blocked in info["n_term_blocked"] if not blocked)
    pos += n_free_n / (1.0 + 10 ** (ph - POS_PKA["Nterm"]))

    neg = 0.0
    for aa, n in (("D", seq.count("D")), ("E", seq.count("E")),
                  ("Y", seq.count("Y")), ("C", free_cys)):
        neg += n / (1.0 + 10 ** (NEG_PKA[aa] - ph))
    n_free_c = sum(1 for amidated in info["c_term_amidated"] if not amidated)
    neg += n_free_c / (1.0 + 10 ** (NEG_PKA["Cterm"] - ph))

    return pos - neg + info["charge_correction"]


def isoelectric_point(info):
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if net_charge(info, mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def hydrophobic_moment(seq, angle_deg=100.0):
    """Eisenberg moment per residue, assuming an alpha-helix (100 deg/residue)."""
    if len(seq) < 3:
        return np.nan
    delta = math.radians(angle_deg)
    sx = sum(EISENBERG.get(a, 0.0) * math.cos(i * delta) for i, a in enumerate(seq))
    sy = sum(EISENBERG.get(a, 0.0) * math.sin(i * delta) for i, a in enumerate(seq))
    return math.hypot(sx, sy) / len(seq)


# ---------------------------------------------------------------------
# Static features
# ---------------------------------------------------------------------
def static_features(info):
    seq = "".join(info["chains"])
    plain = seq.replace("X", "")          # residues with known properties
    pa = ProteinAnalysis(plain)
    n = len(seq)                          # X still counts towards length
    longest = max(info["chains"], key=len)
    return {
        "seq_length": n,
        "seq_n_chains": len(info["chains"]),
        "seq_pI": isoelectric_point(info),
        "seq_charge_ph7_4": net_charge(info, 7.4),
        "seq_frac_basic": (seq.count("K") + seq.count("R")) / n,
        "seq_frac_acidic": (seq.count("D") + seq.count("E")) / n,
        "seq_frac_hydrophobic": sum(seq.count(a) for a in HYDROPHOBIC) / n,
        "seq_gravy": pa.gravy(),
        "seq_aromaticity": pa.aromaticity(),
        "seq_hydrophobic_moment": hydrophobic_moment(longest),
    }


def write_static_features_to_db(db_path, csv_path=SEQ_CSV,
                                table="api_properties", id_column="api"):
    """
    Add/update seq_* columns in the API table. APIs without a sequence keep
    NULL (NaN). Names must match the id column exactly.
    """
    table_info = load_sequence_table(csv_path)
    feats = {api: static_features(i) for api, i in table_info.items()}
    columns = list(next(iter(feats.values())).keys())

    with sqlite3.connect(db_path) as con:
        existing = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        for c in columns:
            if c not in existing:
                con.execute(f'ALTER TABLE {table} ADD COLUMN "{c}" REAL')

        db_apis = [r[0] for r in con.execute(f"SELECT {id_column} FROM {table}")]
        for api in db_apis:
            if api in feats:
                sets = ", ".join(f'"{c}" = ?' for c in columns)
                con.execute(
                    f"UPDATE {table} SET {sets} WHERE {id_column} = ?",
                    [feats[api][c] for c in columns] + [api],
                )
        con.commit()

    print("Sequence features written for:", sorted(set(db_apis) & set(feats)))
    print("APIs in DB without sequence (NaN):", sorted(set(db_apis) - set(feats)))
    print("Names in CSV not found in DB:", sorted(set(feats) - set(db_apis)))


# ---------------------------------------------------------------------
# Row-level features
# ---------------------------------------------------------------------
def lipid_fraction_columns(columns):
    return [
        c for c in columns
        if c.startswith("lipid_") and c.endswith("_fraction")
        and not c.startswith(("lipid_1", "lipid_2", "lipid_3"))
    ]


def net_lipid_charge(df, fraction_cols=None):
    cols = fraction_cols or lipid_fraction_columns(df.columns)
    charges, unknown = [], []
    for c in cols:
        name = c[len("lipid_"):-len("_fraction")]
        if name not in LIPID_CHARGE:
            unknown.append(name)
        charges.append(LIPID_CHARGE.get(name, 0))
    if unknown:
        print(f"WARNING: no charge defined for lipids {unknown}; treated as 0. "
              "Add them to LIPID_CHARGE.")
    return df[cols].fillna(0.0).to_numpy(dtype=float) @ np.array(charges, dtype=float)


def row_level_charge_features(df, api_col="api", ph=None, csv_path=SEQ_CSV,
                              fallback_ph=None):
    """
    df must contain the API names and the lipid fraction columns.
    ph: Series of hydration pH aligned with df (strings are coerced).
    fallback_ph: pH used when hydration pH is missing; None keeps NaN.
    """
    info = load_sequence_table(csv_path)
    ph_values = (pd.to_numeric(ph, errors="coerce")
                 if ph is not None else pd.Series(np.nan, index=df.index))
    if fallback_ph is not None:
        ph_values = ph_values.fillna(fallback_ph)

    charge = []
    for api, p in zip(df[api_col], ph_values):
        if api in info and not pd.isna(p):
            charge.append(net_charge(info[api], float(p)))
        else:
            charge.append(np.nan)

    out = pd.DataFrame(index=df.index)
    out["seq_charge_at_hydration_ph"] = charge
    out["net_lipid_charge"] = net_lipid_charge(df)
    out["charge_interaction"] = out["seq_charge_at_hydration_ph"] * out["net_lipid_charge"]
    return out


if __name__ == "__main__":
    # Run AFTER the API database has been created and its descriptors
    # calculated:   python ml/sequence_features.py
    write_static_features_to_db(BASE_DIR / "db" / "work" / "api_properties.db")