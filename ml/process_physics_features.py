"""
Physically motivated process features that vary per formulation.

Hydrating (and extruding) a lipid film ABOVE the gel-to-liquid-crystalline
transition temperature (Tm) of the lipids is a classic requirement for good
vesicle formation and loading. Whether a given hydration temperature is
"above Tm" depends on the lipid mixture, so the difference is more
informative than either number alone.

Features returned by tm_features():
    tm_weighted             fraction-weighted Tm of the bilayer lipids (deg C)
    tm_max                  highest Tm among lipids with >= min_fraction (deg C)
    tm_coverage             share of bilayer lipid with a known Tm (0..1)
    hydration_minus_tm      hydration temperature - tm_weighted
    hydration_minus_tm_max  hydration temperature - tm_max

Everything is derived from columns that are already in X (lipid fractions and
hydration temperature), so the SAME function can be applied to training data
and to candidate formulations in the optimiser.

Tm values live in data/lipid_tm.csv. Check them: Tm depends on hydration,
method and purity, and natural mixtures (egg/soy PC) have broad ranges.
Rows with role "excluded" (cholesterol, surfactants, charge inducers, PEG
lipids) are left out of the weighting. Lipids with role "bilayer" but no Tm
lower tm_coverage.
"""

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
TM_CSV = BASE_DIR / "data" / "lipid_tm.csv"

ROOM_TEMP_C = 23.0          # used when the paper only says "room temperature"
MIN_FRACTION_FOR_TM_MAX = 0.05


def lipid_fraction_columns(columns):
    """Per-lipid-type fraction columns (not the lipid_1/2/3 slot columns)."""
    return [
        c for c in columns
        if c.startswith("lipid_") and c.endswith("_fraction")
        and not c.startswith(("lipid_1", "lipid_2", "lipid_3"))
    ]


def load_tm_table(csv_path=TM_CSV):
    """Returns (tm dict name -> float or nan, role dict name -> 'bilayer'/'excluded')."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    tm, role = {}, {}
    for _, row in df.iterrows():
        name = row["lipid"].strip()
        if not name:
            continue
        value = row["tm_c"].strip()
        tm[name] = float(value) if value else np.nan
        role[name] = (row.get("role", "bilayer").strip().lower() or "bilayer")
    return tm, role


def tm_features(df, hydration_temp, room_flag=None, csv_path=TM_CSV,
                room_temp_c=ROOM_TEMP_C, min_fraction=MIN_FRACTION_FOR_TM_MAX):
    """
    df: DataFrame with the lipid_<name>_fraction columns (X is fine).
    hydration_temp: Series of hydration temperature in deg C (aligned with df).
    room_flag: optional Series, 1 where the paper says "room temperature";
               used to fill missing temperatures.
    """
    tm_table, role_table = load_tm_table(csv_path)
    cols = lipid_fraction_columns(df.columns)
    names = [c[len("lipid_"):-len("_fraction")] for c in cols]

    unknown = [n for n in names if n not in tm_table]
    if unknown:
        print(f"WARNING: lipids missing from {Path(csv_path).name}: {unknown} "
              "(ignored in Tm features). Add them to the CSV.")

    tm = np.array([tm_table.get(n, np.nan) for n in names], dtype=float)
    bilayer = np.array([role_table.get(n, "excluded") == "bilayer" for n in names])
    known = ~np.isnan(tm) & bilayer

    F = df[cols].fillna(0.0).to_numpy(dtype=float)
    f_known = F[:, known]
    known_sum = f_known.sum(axis=1)
    bilayer_sum = F[:, bilayer].sum(axis=1)

    with np.errstate(invalid="ignore", divide="ignore"):
        tm_weighted = np.where(known_sum > 0,
                               (f_known * tm[known]).sum(axis=1) / known_sum, np.nan)
        coverage = np.where(bilayer_sum > 0, known_sum / bilayer_sum, np.nan)

    total = F.sum(axis=1, keepdims=True)
    share = np.divide(F, total, out=np.zeros_like(F), where=total > 0)
    masked = np.where((share >= min_fraction) & known, tm, -np.inf)
    tm_max = masked.max(axis=1)
    tm_max = np.where(np.isfinite(tm_max), tm_max, np.nan)

    temp = pd.to_numeric(hydration_temp, errors="coerce")
    if room_flag is not None:
        is_room = pd.to_numeric(room_flag, errors="coerce").fillna(0) == 1
        temp = temp.where(~(temp.isna() & is_room), room_temp_c)

    out = pd.DataFrame(index=df.index)
    out["tm_weighted"] = tm_weighted
    out["tm_max"] = tm_max
    out["tm_coverage"] = coverage
    out["hydration_minus_tm"] = temp.to_numpy() - tm_weighted
    out["hydration_minus_tm_max"] = temp.to_numpy() - tm_max
    return out