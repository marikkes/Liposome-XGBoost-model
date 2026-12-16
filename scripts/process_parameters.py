"""
process_parameters.py
=====================

Parsing (Excel -> database) and encoding (database -> model features) of the
formulation-process columns:

    Hydration pH, Hydration temperature, API loading route, Hydration medium,
    Organic solvent, Post-PEGylation (+ duration), Lyophilization,
    Extrusion performed (+ pore size), Sonication, Coating (+ layer 1/2),
    Number of dehydration-rehydration cycles, Rehydration medium

Missing-value policy
--------------------
* "NR" (not reported), "NA", "-", empty cells  ->  NULL in the database.
* A blank can ALSO mean "not applicable" (pore size when no extrusion, duration
  when no PEGylation, rehydration medium when 0 cycles, coating layers when no
  coating).  The database keeps NULL for both; `encode_process_features`
  separates them again using the parent Y/N column:
      not applicable -> 0 / "none"          (a real value: "nothing was done")
      applicable but NR -> NaN + "_missing" flag / "unknown" category
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

ROOM_TEMP_C = 25.0     # "Room temperature" is stored as this value (+ a flag). Change if you prefer.
MISSING_TOKENS = {"", "NR", "NA", "N/A", "NAN", "-", "—", "–"}

# Excel header -> database column
EXCEL_TO_DB = {
    "Hydration pH": "hydration_ph",
    "Hydration temperature": "hydration_temp_c",          # also fills hydration_temp_room
    "API loading route": "api_loading_route",
    "Hydration medium": "hydration_medium",
    "Organic solvent": "organic_solvent",
    "Post-PEGylation": "post_pegylation",
    "Post-PEGylation duration": "post_pegylation_duration_h",
    "Lyophilization": "lyophilization",
    "Extrusion performed": "extrusion_performed",
    "Final extrusion pore size": "extrusion_pore_nm",
    "Sonication": "sonication",
    "Coating": "coating",
    "Coating layer 1": "coating_layer_1",
    "Coating layer 2": "coating_layer_2",
    "Number of dehydration–rehydration cycles": "dr_cycles",
    "Rehydration medium": "rehydration_medium",
}
PROCESS_EXCEL_HEADERS = list(EXCEL_TO_DB)

PROCESS_DB_COLUMNS = {   # column -> SQLite type (used by ensure_conversion_columns)
    "hydration_ph": "REAL",
    "hydration_temp_c": "REAL",
    "hydration_temp_room": "INTEGER",
    "api_loading_route": "TEXT",
    "hydration_medium": "TEXT",
    "organic_solvent": "TEXT",
    "post_pegylation": "INTEGER",
    "post_pegylation_duration_h": "REAL",
    "lyophilization": "INTEGER",
    "extrusion_performed": "INTEGER",
    "extrusion_pore_nm": "REAL",
    "sonication": "INTEGER",
    "coating": "INTEGER",
    "coating_layer_1": "TEXT",
    "coating_layer_2": "TEXT",
    "dr_cycles": "INTEGER",
    "rehydration_medium": "TEXT",
}

KNOWN_LOADING_ROUTES = {
    "aqueous co-hydration of lipid film",
    "co-dissolved with lipids in organic phase",
    "preformed-vesicle mixing + dehydration-rehydration (drv)",
    "post-loading of preformed vesicles",
    "rehydration of freeze-dried empty liposomes (fdel)",
    "incorporation into lipid film before hydration",
}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _norm_text(s) -> str:
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", str(s))
    return re.sub(r"\s+", " ", s.replace("\u00a0", " ")).strip().lower()


def get_cell(row, header):
    """Value of `header` in a row; tolerant to en-dash vs hyphen in the header."""
    if header in row.index:
        return row[header]
    target = _norm_text(header)
    for c in row.index:
        if _norm_text(c) == target:
            return row[c]
    return None


def check_process_columns(df) -> list:
    have = {_norm_text(c) for c in df.columns}
    return [h for h in PROCESS_EXCEL_HEADERS if _norm_text(h) not in have]


def is_missing(v) -> bool:
    if v is None:
        return True
    try:
        if pd.isna(v):
            return True
    except (TypeError, ValueError):
        pass
    return str(v).replace("\u00a0", " ").strip().upper() in MISSING_TOKENS


def parse_text(v):
    return None if is_missing(v) else re.sub(r"\s+", " ", str(v).replace("\u00a0", " ")).strip()


def parse_yes_no(v):
    if is_missing(v):
        return None
    s = str(v).strip().upper()
    if s in {"Y", "YES", "TRUE", "1"}:
        return 1
    if s in {"N", "NO", "FALSE", "0"}:
        return 0
    raise ValueError(f"expected Y/N but found '{v}'")


_NUM = r"(-?\d+(?:[.,]\d+)?)"


def parse_float(v):
    if is_missing(v):
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    m = re.fullmatch(rf"[~≈]?\s*{_NUM}", str(v).strip())
    if not m:
        raise ValueError(f"cannot read '{v}' as a number")
    return float(m.group(1).replace(",", "."))


def parse_temperature(v):
    """-> (temperature in C, room-temperature flag)."""
    if is_missing(v):
        return None, None
    if isinstance(v, str) and re.match(r"(?i)^\s*(room|rt\b|ambient)", v):
        return ROOM_TEMP_C, 1
    if isinstance(v, str):
        v = re.sub(r"\s*°?\s*C\s*$", "", v.strip())
    return parse_float(v), 0


def parse_pore_nm(v):
    if is_missing(v):
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    m = re.fullmatch(rf"{_NUM}\s*(nm|µm|μm|um)?", str(v).strip(), flags=re.I)
    if not m:
        raise ValueError(f"cannot read pore size '{v}'")
    val = float(m.group(1).replace(",", "."))
    return val * 1000 if (m.group(2) or "nm").lower() in ("µm", "μm", "um") else val


def parse_duration_h(v):
    if is_missing(v):
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)    # bare number: assumed hours
    m = re.fullmatch(rf"{_NUM}\s*(h|hr|hrs|hour|hours|min|mins|minutes)?", str(v).strip(), flags=re.I)
    if not m:
        raise ValueError(f"cannot read duration '{v}'")
    val = float(m.group(1).replace(",", "."))
    return val / 60 if (m.group(2) or "h").lower().startswith("min") else val


def parse_int(v):
    x = parse_float(v)
    if x is None:
        return None
    if x != int(x):
        raise ValueError(f"expected a whole number but found '{v}'")
    return int(x)


# --------------------------------------------------------------------------- #
# 1. Excel row -> database values
# --------------------------------------------------------------------------- #
def parse_process_parameters(row):
    """Return (values for PROCESS_DB_COLUMNS, list of warning strings)."""
    warnings = []

    def read(header, fn):
        try:
            return fn(get_cell(row, header))
        except ValueError as e:
            warnings.append(f"{header}: {e} -> stored as NULL")
            return None

    out = {}
    out["hydration_ph"] = read("Hydration pH", parse_float)
    if out["hydration_ph"] is not None and not 0 <= out["hydration_ph"] <= 14:
        warnings.append(f"Hydration pH {out['hydration_ph']} outside 0-14")
    temp = read("Hydration temperature", parse_temperature) or (None, None)
    out["hydration_temp_c"], out["hydration_temp_room"] = temp

    out["api_loading_route"] = read("API loading route", parse_text)
    if out["api_loading_route"] and _norm_text(out["api_loading_route"]) not in KNOWN_LOADING_ROUTES:
        warnings.append(f"API loading route '{out['api_loading_route'][:60]}...' is not one of the standard "
                        "categories (will be grouped as 'other' when encoding)")
    out["hydration_medium"] = read("Hydration medium", parse_text)
    out["organic_solvent"] = read("Organic solvent", parse_text)

    out["post_pegylation"] = read("Post-PEGylation", parse_yes_no)
    out["post_pegylation_duration_h"] = read("Post-PEGylation duration", parse_duration_h)
    out["lyophilization"] = read("Lyophilization", parse_yes_no)
    out["extrusion_performed"] = read("Extrusion performed", parse_yes_no)
    out["extrusion_pore_nm"] = read("Final extrusion pore size", parse_pore_nm)
    out["sonication"] = read("Sonication", parse_yes_no)
    out["coating"] = read("Coating", parse_yes_no)
    out["coating_layer_1"] = read("Coating layer 1", parse_text)
    out["coating_layer_2"] = read("Coating layer 2", parse_text)
    out["dr_cycles"] = read("Number of dehydration–rehydration cycles", parse_int)
    out["rehydration_medium"] = read("Rehydration medium", parse_text)

    # consistency: a "child" value although the parent step was NOT done
    if out["post_pegylation"] == 0 and out["post_pegylation_duration_h"] is not None:
        warnings.append("Post-PEGylation = N but a duration is given")
    if out["extrusion_performed"] == 0 and out["extrusion_pore_nm"] is not None:
        warnings.append("Extrusion = N but a pore size is given")
    if out["coating"] == 0 and (out["coating_layer_1"] or out["coating_layer_2"]):
        warnings.append("Coating = N but coating layers are given")
    if out["coating_layer_2"] and not out["coating_layer_1"]:
        warnings.append("Coating layer 2 given without layer 1")
    if out["dr_cycles"] == 0 and out["rehydration_medium"]:
        warnings.append("0 dehydration-rehydration cycles but a rehydration medium is given")
    return out, warnings


# --------------------------------------------------------------------------- #
# 2. database columns -> model features
# --------------------------------------------------------------------------- #
LABEL_ALIASES = {   # readable column names for the loading routes
    "aqueous co-hydration of lipid film": "film_hydration",
    "co-dissolved with lipids in organic phase": "codissolved",
    "preformed-vesicle mixing + dehydration-rehydration (drv)": "drv",
    "post-loading of preformed vesicles": "post_loading",
    "rehydration of freeze-dried empty liposomes (fdel)": "fdel",
    "incorporation into lipid film before hydration": "film_incorporation",
}
# \b matters: "methanol" contains "ethanol"
SOLVENT_KEYWORDS = {
    "chloroform": r"chloroform",
    "methanol": r"\bmethanol\b",
    "ethanol": r"\bethanol\b",
    "dichloromethane": r"dichloromethane|\bdcm\b",
    "diethyl_ether": r"diethyl ether",
    "tert_butanol": r"tert-butanol|\bt-butanol\b",
    "tfe": r"\btfe\b|trifluoroethanol",
    "dmso": r"\bdmso\b",
}
MEDIUM_KEYWORDS = {
    "pbs": r"\bd?pbs\b",
    "phosphate_buffer": r"phosphate buffer",
    "water": r"water",
    "krebs_ringer": r"krebs",
    "acetate_buffer": r"acetate",
    "hepes": r"hepes",
    "sugar": r"sucrose|dextrose|trehalose|glucose",
    "dmso": r"\bdmso\b",
    "diethyl_ether": r"diethyl ether",
}


def _slug(s) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")[:40]


def _has_text(v) -> bool:
    return isinstance(v, str) and v.strip() != ""


def _one_hot(labels: pd.Series, prefix, min_count, baseline=None, report=None):
    """One-hot encode; levels with < min_count rows become 'other'; `baseline` level is not emitted."""
    counts = labels.value_counts()
    protected = {"unknown", "other", baseline}
    rare = [k for k, n in counts.items() if n < min_count and k not in protected]
    if rare and report is not None:
        report.append(f"{prefix}: grouped as 'other' (fewer than {min_count} rows): {rare}")
    labels = labels.where(~labels.isin(rare), "other")
    dummies = pd.get_dummies(labels, dtype=np.int8)
    if baseline in dummies.columns:
        dummies = dummies.drop(columns=baseline)
    dummies.columns = [f"{prefix}_{_slug(c)}" for c in dummies.columns]
    return dummies


def _multi_hot(text: pd.Series, keywords, prefix, min_count, applicable=None, report=None):
    """One 0/1 column per keyword (a cell can match several); '<prefix>_unknown' = applicable but NR."""
    low = text.map(lambda v: v.lower() if isinstance(v, str) else None)
    cols = {}
    for name, pat in keywords.items():
        rx = re.compile(pat)
        cols[f"{prefix}_{name}"] = low.map(lambda t, rx=rx: int(isinstance(t, str) and bool(rx.search(t))))
    unknown = ~low.map(lambda t: isinstance(t, str))   # NULL / NaN / None
    if applicable is not None:
        unknown = unknown & applicable
    unk = f"{prefix}_unknown"
    cols[unk] = unknown.astype(int)
    out = pd.DataFrame(cols, index=text.index).astype(np.int8)
    keep = [c for c in out if (c == unk and out[c].sum() > 0) or (c != unk and out[c].sum() >= min_count)]
    dropped = {c: int(out[c].sum()) for c in out if c not in keep and out[c].sum() > 0}
    if dropped and report is not None:
        report.append(f"{prefix}: rare flags merged into '{prefix}_other' (fewer than {min_count} rows): {dropped}")
    result = out[keep].copy()
    # a reported value whose flags were all dropped must not look like "nothing"
    kept_flags = [c for c in keep if c != unk]
    dropped_flags = [c for c in out if c not in keep and c != unk]
    known = ~unknown & low.map(lambda t: isinstance(t, str))

    lost_info = (out[dropped_flags].sum(axis=1) > 0) if dropped_flags \
        else pd.Series(False, index=out.index)
    nothing_kept = (result[kept_flags].sum(axis=1) == 0) if kept_flags \
        else pd.Series(True, index=out.index)

    other = known & (lost_info | nothing_kept)
    if other.any():
        result[f"{prefix}_other"] = other.astype(np.int8)
    return result


def encode_process_features(df: pd.DataFrame, min_category_count: int = 2, verbose: bool = True) -> pd.DataFrame:
    """Numeric model features for the process columns (same index as `df`)."""
    missing = [c for c in PROCESS_DB_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Process columns missing from the dataframe: {missing}. Re-run the Excel import and make "
                       "sure load_and_engineer_features() passes these database columns through.")
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    f = pd.DataFrame(index=df.index)
    report = []

    # ---- numeric --------------------------------------------------------------------
    f["hydration_ph"] = num("hydration_ph")
    f["hydration_temp_c"] = num("hydration_temp_c")
    f["hydration_temp_room"] = num("hydration_temp_room").fillna(0)
    for c in ["post_pegylation", "lyophilization", "extrusion_performed", "sonication", "coating", "dr_cycles"]:
        f[c] = num(c)

    # ---- "not applicable" = a real 0, "applicable but NR" stays NaN ----------------------
    f["post_pegylation_duration_h"] = num("post_pegylation_duration_h").where(f["post_pegylation"] != 0, 0.0)
    f["extrusion_pore_nm"] = num("extrusion_pore_nm").where(f["extrusion_performed"] != 0, 0.0)

    l1, l2 = df["coating_layer_1"].map(_has_text), df["coating_layer_2"].map(_has_text)
    n_layers = (l1.astype(int) + l2.astype(int)).astype(float)
    n_layers = n_layers.mask((f["coating"] == 1) & (n_layers == 0))   # coated, layers NR
    n_layers = n_layers.mask(f["coating"].isna() & (n_layers == 0))   # coating unknown
    f["n_coating_layers"] = n_layers.mask(f["coating"] == 0, 0.0)

    # missing flags only where something is actually missing (no constant columns)
    for c in list(f.columns):
        if c not in ("hydration_temp_room", "n_coating_layers") and f[c].isna().any():
            f[f"{c}_missing"] = f[c].isna().astype(np.int8)

    # ---- categorical ---------------------------------------------------------------------
    def route_label(v):
        if not _has_text(v):
            return "unknown"
        return LABEL_ALIASES.get(_norm_text(v), v.strip())
    routes = df["api_loading_route"].map(route_label)
    # non-standard free text is grouped as "other" regardless of how often it occurs
    routes = routes.where(~((routes != "unknown") & ~routes.isin(list(LABEL_ALIASES.values()))), "other")
    parts = [f, _one_hot(routes, "api_loading_route", min_category_count, report=report)]

    coat = f["coating"]
    for i, layer in enumerate(["coating_layer_1", "coating_layer_2"], start=1):
        labels = []
        for text, c in zip(df[layer], coat):
            if _has_text(text):
                labels.append(text.strip())
            elif i == 1 and c != 0:
                labels.append("unknown")      # coated (or unknown) but layer 1 not reported
            else:
                labels.append("none")
        parts.append(_one_hot(pd.Series(labels, index=df.index), layer, min_category_count,
                              baseline="none", report=report))

    parts.append(_multi_hot(df["organic_solvent"], SOLVENT_KEYWORDS, "organic_solvent", min_category_count, report=report))
    parts.append(_multi_hot(df["hydration_medium"], MEDIUM_KEYWORDS, "hydration_medium", min_category_count, report=report))
    parts.append(_multi_hot(df["rehydration_medium"], MEDIUM_KEYWORDS, "rehydration_medium", min_category_count,
                            applicable=(f["dr_cycles"] != 0), report=report))

    out = pd.concat(parts, axis=1)
    if verbose:
        print(f"\nProcess features: {out.shape[1]} columns")
        for line in report:
            print("  -", line)
    return out