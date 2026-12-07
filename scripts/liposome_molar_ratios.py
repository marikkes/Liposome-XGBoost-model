#!/usr/bin/env python3
"""
liposome_molar_ratios.py
========================

Reads the "Standardized dataset" sheet of Peptide_APIs_list.xlsx, converts the
lipid / API quantities (columns Qty, Qty2, Qty3, Qty of drug) into molar
ratios, and calculates the total API-to-lipid molar ratio per row.

Conversion rules
----------------
* "(mol/mol)" and "mol%" values are used directly as relative molar amounts.
* Masses (mg, g, ug), "parts (w/w)", mass concentrations (mg/mL, ug/mL,
  % w/v) are converted to moles with molar masses from PubChem (PUG REST).
* Molar amounts / molar concentrations (umol, mM, uM) are used directly.
* "conc x volume" (e.g. "250 ug/mL x 1 mL") is converted to an absolute amount.
* "X mg / Y mg lipid" (API only) is converted with the mole-fraction-weighted
  average lipid molar mass.

* "Total lipid amount" column (optional): used ONLY when the lipid amounts in
  the row are relative (mol/mol, mol%, parts w/w) and the API cannot be related
  to them directly.  Accepted units: umol/mmol (moles), mg/g (mass), mM/uM
  (molar conc.) and mg/mL, ug/mL, % w/v (mass conc.).  A total given as mass
  or mass concentration is converted with the mole-fraction-weighted average
  lipid molar mass.  If the lipids are already absolute the column is ignored.
  A total given as an amount (mg, umol) can only be combined with an API
  amount, and a total given as a concentration only with an API concentration;
  mixing the two needs a volume and is flagged MANUAL.

Anything ambiguous is NOT guessed. The row gets Status = "MANUAL" plus a
reason code and a plain-language reason. Typical triggers:

  - Any lipid component has a quantity of zero -> the entire formulation
    is flagged MANUAL (ZERO), even if the other lipid components have
    positive quantities.
  - Any lipid component has a negative quantity -> the entire formulation
    is flagged MANUAL (VALUE).
  - Total lipid amount is zero or negative -> no valid lipid composition
    can be calculated (ZERO).
  - Lipid amounts are only relative (mol/mol, mol%) while the API is a mass or
    concentration -> no absolute lipid amount, so no API:lipid ratio exists.
  - API is "NR", a range, an activity unit (AU/mL), or has extra text.
  - Mass in one component and concentration in another (volume unknown).
  - Unit-less numbers / "1 part" (basis unclear; see --lenient).
  - Two or more compounds in one cell ("A + B").

Reason codes:
  ZERO          = zero lipid quantity or non-positive total lipid amount.
  VALUE         = negative lipid quantity.
  NO_ABS_LIPID  = only relative lipid amounts; no absolute lipid amount.
  UNIT          = missing or incompatible units.
  VOLUME        = mass and concentration cannot be combined without volume.
  NR            = quantity not reported.
  MW            = molar mass unavailable or ambiguous.
  FORMAT        = unrecognised quantity format.
  MIX           = multiple compounds in one cell.
  SUM           = reported lipid mol% do not sum to approximately 100%.

Usage
-----
    python liposome_molar_ratios.py "..\data\excel\Peptide APIs list.xlsx"
    python liposome_molar_ratios.py Peptide_APIs_list.xlsx -o results.xlsx \
        --overrides molar_mass_overrides.csv --lenient

    --overrides  CSV with columns  name,molar_mass[,source]  (g/mol).  Used
                 before PubChem.  `name` may be the exact spreadsheet name
                 (e.g. "Lipoid E80", "P5 peptide") or its short key.
    --lenient    Accept two inferences that are NOT explicit in the data:
                   1) a unit-less lipid number in a row where the other lipids
                      are (mol/mol) or mol% (or the Comments say "molar ratio")
                      is taken as the same molar unit;
                   2) an API of "N part" next to (mol/mol) lipids is taken as
                      N molar parts (i.e. lipids are expressed per N mol API).
                 Every inferred row is annotated in the "Assumptions" column.
    --offline    Never contact PubChem (use cache + overrides only).
    --cache      JSON cache of PubChem answers (default: pubchem_cache.json).

Requires: pandas, openpyxl (standard library only for the PubChem calls).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

SHEET_DEFAULT = "Standardized dataset"
PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
MW_TOLERANCE = 0.005  # multiple PubChem hits must agree within 0.5 %

LIPID_SLOTS = [("L-1", "Qty"), ("L-2", "Qty2"), ("L-3", "Qty3")]
TOTAL_COL = "Total lipid amount"   # optional column: total of ALL lipids in the row
REQUIRED_COLS = ["Sr. no."] + [c for pair in LIPID_SLOTS for c in pair] + ["Drug", "Qty of drug"]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class Ambiguous(Exception):
    """Raised when a value cannot be converted unambiguously -> manual row."""

    def __init__(self, message: str, code: str = "OTHER"):
        super().__init__(message)
        self.code = code


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
BLANK_TOKENS = {"", "—", "–", "-", "nan", "none", "n/a", "na"}


def clean(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return ""
    s = str(x).replace("\xa0", " ").replace("\u2009", " ").strip()
    return re.sub(r"\s+", " ", s)


def is_blank(s: str) -> bool:
    return s.lower() in BLANK_TOKENS


def norm(s) -> str:
    return clean(s).lower()


def uniq(seq):
    seen, out = set(), []
    for x in seq:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def fmt_sig(x: float, n: int = 4) -> float:
    return float(f"{x:.{n}g}")


# --------------------------------------------------------------------------- #
# Quantity parsing
# --------------------------------------------------------------------------- #
NUM = r"([+-]?\d+(?:[.,]\d+)?)"
MASS_G = {"g": 1.0, "mg": 1e-3, "µg": 1e-6, "μg": 1e-6, "ug": 1e-6, "ng": 1e-9}
MOL = {"mol": 1.0, "mmol": 1e-3, "µmol": 1e-6, "μmol": 1e-6, "umol": 1e-6, "nmol": 1e-9}
MOLAR = {"M": 1.0, "mM": 1e-3, "µM": 1e-6, "μM": 1e-6, "uM": 1e-6, "nM": 1e-9}
VOL_L = {"L": 1.0, "mL": 1e-3, "ml": 1e-3, "µL": 1e-6, "μL": 1e-6, "uL": 1e-6}


def _alt(d):
    return "|".join(sorted(map(re.escape, d), key=len, reverse=True))


_MASS, _MOL, _MOLAR, _VOL = _alt(MASS_G), _alt(MOL), _alt(MOLAR), _alt(VOL_L)


@dataclass
class Qty:
    """kind: mol_ratio | mol_pct | rel_mass | part | bare | mass (g) | moles (mol)
    | conc_molar (mol/L) | conc_mass (g/L) | mass_per_lipid_mass (g/g) | nr"""

    kind: str
    value: float
    raw: str
    notes: list = field(default_factory=list)


def to_float(txt: str) -> float:
    if re.fullmatch(r"\d+,\d{3}", txt):
        raise Ambiguous(f"'{txt}' could be a thousands separator or a decimal comma", "FORMAT")
    return float(txt.replace(",", "."))


def parse_qty(raw) -> Qty | None:
    """Return Qty, None if the cell is blank/dash, or raise Ambiguous."""
    s = clean(raw)
    if is_blank(s):
        return None
    if re.match(r"(?i)^nr\b", s):
        return Qty("nr", math.nan, s)

    notes = []
    m = re.fullmatch(rf"{NUM}\s*±\s*{NUM}\s*(.*)", s)
    if m:
        notes.append(f"'± {m.group(2)}' ignored, mean value used")
        s = f"{m.group(1)} {m.group(3)}".strip()

    # concentration x volume  ->  absolute amount
    m = re.fullmatch(rf"(.+?)\s*[×x*]\s*{NUM}\s*({_VOL})", s)
    if m:
        inner = parse_qty(m.group(1))
        vol = to_float(m.group(2)) * VOL_L[m.group(3)]
        if inner and inner.kind == "conc_mass":
            return Qty("mass", inner.value * vol, str(raw), notes + inner.notes)
        if inner and inner.kind == "conc_molar":
            return Qty("moles", inner.value * vol, str(raw), notes + inner.notes)
        raise Ambiguous(f"unrecognised quantity '{clean(raw)}'", "FORMAT")

    simple = [
        (rf"{NUM}\s*\(\s*mol\s*/\s*mol\s*\)", "mol_ratio"),
        (rf"{NUM}\s*mol\s*%", "mol_pct"),
        (rf"{NUM}\s*parts?\s*\(\s*w\s*/\s*w\s*\)", "rel_mass"),
        (rf"{NUM}\s*parts?", "part"),
        (rf"{NUM}", "bare"),
    ]
    for pat, kind in simple:
        m = re.fullmatch(pat, s, flags=re.IGNORECASE)
        if m:
            return Qty(kind, to_float(m.group(1)), str(raw), notes)

    m = re.fullmatch(rf"{NUM}\s*({_MASS})\s*/\s*{NUM}\s*({_MASS})\s*lipid", s)
    if m:
        v = (to_float(m.group(1)) * MASS_G[m.group(2)]) / (to_float(m.group(3)) * MASS_G[m.group(4)])
        return Qty("mass_per_lipid_mass", v, str(raw), notes)

    m = re.fullmatch(rf"{NUM}\s*%\s*\(\s*w\s*/\s*v\s*\)", s)
    if m:  # 1 % w/v = 10 g/L
        return Qty("conc_mass", to_float(m.group(1)) * 10.0, str(raw), notes)

    m = re.fullmatch(rf"{NUM}\s*({_MASS})\s*/\s*({_VOL})", s)
    if m:
        return Qty("conc_mass", to_float(m.group(1)) * MASS_G[m.group(2)] / VOL_L[m.group(3)], str(raw), notes)

    m = re.fullmatch(rf"{NUM}\s*({_MOLAR})", s)
    if m:
        return Qty("conc_molar", to_float(m.group(1)) * MOLAR[m.group(2)], str(raw), notes)

    m = re.fullmatch(rf"{NUM}\s*({_MASS})", s)
    if m:
        return Qty("mass", to_float(m.group(1)) * MASS_G[m.group(2)], str(raw), notes)

    m = re.fullmatch(rf"{NUM}\s*({_MOL})(?:\s*/\s*vial)?", s)
    if m:
        return Qty("moles", to_float(m.group(1)) * MOL[m.group(2)], str(raw), notes)

    raise Ambiguous(f"unrecognised quantity '{clean(raw)}'", "FORMAT")


# --------------------------------------------------------------------------- #
# Name resolution (spreadsheet name -> PubChem queries)
# --------------------------------------------------------------------------- #
@dataclass
class Entity:
    raw: str
    role: str  # lipid | api
    key: str
    queries: list
    undefined: str | None = None  # reason why no single molar mass exists
    note: str | None = None


def name_variants(raw) -> list:
    s = norm(raw)
    out = [s]
    base = re.sub(r"\s*\(.*?\)", "", s).strip()
    if base and base != s:
        out.append(base)
    out += [m.strip() for m in re.findall(r"\(([^)]*)\)", s) if m.strip()]
    return out


# Well-defined lipids. Queries are tried in order; the audit sheet records which
# compound (title / formula / CID) PubChem actually returned, so salt forms
# (DOTAP chloride, DMPG sodium ...) can be verified by eye.
LIPID_DEFS = [
    dict(key="cholesterol", aliases=["cholesterol", "chol"], queries=["cholesterol"]),
    dict(key="DSPC", aliases=["dspc"], queries=["1,2-distearoyl-sn-glycero-3-phosphocholine", "DSPC"]),
    dict(key="DPPC", aliases=["dppc"], queries=["1,2-dipalmitoyl-sn-glycero-3-phosphocholine", "DPPC"]),
    dict(key="DMPC", aliases=["dmpc"], queries=["1,2-dimyristoyl-sn-glycero-3-phosphocholine", "DMPC"]),
    dict(key="DAPC", aliases=["dapc"], queries=["1,2-diarachidoyl-sn-glycero-3-phosphocholine", "DAPC"],
         note="DAPC assumed to be 1,2-diarachidoyl (20:0) PC"),
    dict(key="DOPE", aliases=["dope"], queries=["1,2-dioleoyl-sn-glycero-3-phosphoethanolamine", "DOPE"]),
    dict(key="DSPE", aliases=["dspe"], queries=["1,2-distearoyl-sn-glycero-3-phosphoethanolamine", "DSPE"]),
    dict(key="DCP", aliases=["dcp", "dicetyl phosphate"], queries=["dicetyl phosphate", "dihexadecyl phosphate"]),
    dict(key="stearylamine", aliases=["sa", "stearylamine"], queries=["octadecylamine", "stearylamine"]),
    dict(key="CHEMS", aliases=["chems"], queries=["cholesteryl hemisuccinate", "cholesterol hemisuccinate"]),
    dict(key="palmitic acid", aliases=["pa", "palmitic acid"], queries=["palmitic acid"]),
    dict(key="Span 80", aliases=["span 80", "sp80", "sorbitan monooleate"], queries=["sorbitan monooleate"]),
    dict(key="MPB-PE", aliases=["mpb-pe"], queries=["MPB-PE"]),
    dict(key="Soy PC", aliases=["soy pc","l-alpha-phosphatidylcholine (soy)"], queries=["L-alpha-phosphatidylcholine (Soy)"]),
    dict(key="DSPE-PEG", aliases=["mpeg-2000-dspe"], queries=["PEG2000-DSPE"]),
    dict(key="Tween 80", aliases=["tween 80"], queries=["DTXSID10864155"]),
]
LIPID_INDEX = {a: d for d in LIPID_DEFS for a in d["aliases"]}

LIPID_UNDEFINED_RULES = [
    (r"^pg$", "'PG' does not specify the acyl chains"),
    (r"dp7-c|dab-est-13|dspe-pg8g", "custom / non-commercial compound"),
]

API_ALIASES = {
    "salmon calcitonin": ["calcitonin salmon", "salmon calcitonin"],
    "microcin j25": ["microcin J25"],
    "azithromycin": ["azithromycin"],
    "bovine insulin": ["insulin bovine", "bovine insulin"],
    "human insulin": ["insulin human", "human insulin"],
    "recombinant human insulin": ["insulin human", "human insulin"],
    "human amylin": ["amylin human", "islet amyloid polypeptide"],
    "polymyxin b sulphate": ["polymyxin B sulfate"],
    "polymyxin b": ["polymyxin B"],
    "muramyl dipeptide": ["muramyl dipeptide"],
    "adamantylamide dipeptide": ["adamantylamide dipeptide"],
    "vpp": ["Val-Pro-Pro"],
    "pediocin ach": ["pediocin PA-1", "pediocin AcH"],
    "ll-37": ["LL-37", "cathelicidin LL-37"],
    "ova 323-339": ["ovalbumin 323-339", "OVA 323-339"],
    "rlx2": ["human relaxin 2", "Serelaxin"],
    "p5 peptide": ["Elaawcrwgfllallppgiag", "ELAAWCRWGFLLALLPPGIAG"],
}
API_UNDEFINED_RULES = [
    (r"\+", "more than one API in the cell"),
    (r"fraction", "peptide fraction: no single molar mass (average MW only in the paper)"),
    (r"ova 323-339 \d+k", "modified OVA peptide (extra Lys): needs its own molar mass"),
    (r"^glp-1$", "GLP-1 form (7-36 amide vs 7-37) not specified"),
]


def resolve_lipid(raw) -> Entity:
    variants = name_variants(raw)
    if "+" in clean(raw):
        return Entity(clean(raw), "lipid", norm(raw), [], "more than one lipid in the cell")
    for v in variants:
        d = LIPID_INDEX.get(v)
        if d:
            return Entity(clean(raw), "lipid", d["key"], d["queries"], None, d.get("note"))
    for pat, reason in LIPID_UNDEFINED_RULES:
        if any(re.search(pat, v) for v in variants):
            return Entity(clean(raw), "lipid", norm(raw), [], reason)
    return Entity(clean(raw), "lipid", norm(raw), uniq([clean(raw), variants[-1] if len(variants) > 1 else ""]),
                  None, "not in built-in alias table: PubChem searched with the raw name")


def resolve_api(raw) -> Entity:
    s = norm(raw)
    for pat, reason in API_UNDEFINED_RULES:
        if re.search(pat, s):
            return Entity(clean(raw), "api", s, [], reason)
    base = re.sub(r"\s*\(.*?\)", "", s).strip()
    # NB: abbreviations in brackets are deliberately NOT searched ("AZT" is zidovudine!)
    queries = API_ALIASES.get(base, [clean(re.sub(r"\s*\(.*?\)", "", clean(raw)))])
    return Entity(clean(raw), "api", base, queries, None, None)


# --------------------------------------------------------------------------- #
# Molar-mass provider (overrides -> cache -> PubChem)
# --------------------------------------------------------------------------- #
class MolarMassProvider:
    def __init__(self, overrides_path=None, cache_path="pubchem_cache.json", offline=False, delay=0.25):
        self.overrides = {}
        if overrides_path:
            with open(overrides_path, newline="", encoding="utf-8-sig") as fh:
                for r in csv.DictReader(fh):
                    name = norm(r.get("name", ""))
                    val = r.get("molar_mass") or r.get("molar_mass_g_mol")
                    if name and val:
                        self.overrides[name] = (float(str(val).replace(",", ".")), clean(r.get("source", "")) or "override CSV")
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = {}
        if self.cache_path and self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.offline = offline
        self.delay = delay
        self._last_call = 0.0
        self.audit = {}   # entity.raw -> dict
        self._memo = {}   # (role, raw) -> (mw) or Ambiguous

    # -- PubChem ----------------------------------------------------------- #
    def _query(self, q: str):
        """Return list of property dicts, [] if not found, None if unavailable."""
        if q in self.cache:
            return self.cache[q]
        if self.offline:
            return None
        url = f"{PUG}/compound/name/{urllib.parse.quote(q, safe='')}/property/MolecularWeight,MolecularFormula,Title/JSON"
        for attempt in range(3):
            wait = self.delay - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.time()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "liposome-molar-ratios/1.0"})
                with urllib.request.urlopen(req, timeout=25) as resp:
                    props = json.load(resp)["PropertyTable"]["Properties"]
                self.cache[q] = props
                self._save_cache()
                return props
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    self.cache[q] = []
                    self._save_cache()
                    return []
                time.sleep(1.5 * (attempt + 1))   # 503 busy / 429 throttled -> retry
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        return None

    def _save_cache(self):
        if self.cache_path:
            self.cache_path.write_text(json.dumps(self.cache, indent=1), encoding="utf-8")

    # -- public ------------------------------------------------------------ #
    def mw(self, ent: Entity) -> float:
        memo_key = (ent.role, ent.raw)
        if memo_key in self._memo:
            r = self._memo[memo_key]
            if isinstance(r, Exception):
                raise r
            return r
        try:
            val = self._resolve(ent)
            self._memo[memo_key] = val
            return val
        except Ambiguous as e:
            self._memo[memo_key] = e
            raise

    def _resolve(self, ent: Entity) -> float:
        rec = dict(role=ent.role, status="", mw=None, source="", query="", cids="", title="",
                   formula="", message="", tried="; ".join(ent.queries))
        self.audit[ent.raw] = rec
        for k in (norm(ent.raw), norm(ent.key), *name_variants(ent.raw)):
            if k in self.overrides:
                rec.update(status="override", mw=self.overrides[k][0], source=self.overrides[k][1])
                return rec["mw"]
        if ent.undefined:
            rec.update(status="undefined", message=ent.undefined + " - add to the overrides CSV to use it")
            raise Ambiguous(f"molar mass of '{ent.raw}' not defined: {ent.undefined}", "MW")
        unavailable = 0
        for q in ent.queries:
            props = self._query(q)
            if props is None:
                unavailable += 1
                continue
            if not props:
                continue
            mws = [float(p["MolecularWeight"]) for p in props]
            if (max(mws) - min(mws)) / min(mws) > MW_TOLERANCE:
                rec.update(status="ambiguous", query=q, cids=", ".join(str(p["CID"]) for p in props),
                           message="PubChem returned several compounds with different molar masses: "
                                   + ", ".join(f"CID {p['CID']}={p['MolecularWeight']}" for p in props[:6]))
                raise Ambiguous(f"PubChem match for '{ent.raw}' (query '{q}') is ambiguous: several CIDs with different masses", "MW")
            p = props[0]
            rec.update(status="PubChem", mw=float(p["MolecularWeight"]), source="PubChem", query=q,
                       cids=", ".join(str(x["CID"]) for x in props), title=p.get("Title", ""),
                       formula=p.get("MolecularFormula", ""), message=ent.note or "")
            return rec["mw"]
        if unavailable and unavailable == len(ent.queries):
            rec.update(status="unavailable", message="PubChem not reachable / offline and not cached")
            raise Ambiguous(f"molar mass of '{ent.raw}' unavailable (PubChem not reachable or --offline without cache)", "MW")
        rec.update(status="not found", message="no PubChem hit for the queries tried")
        raise Ambiguous(f"no PubChem molar mass found for '{ent.raw}' - add it to the overrides CSV", "MW")


# --------------------------------------------------------------------------- #
# Row conversion
# --------------------------------------------------------------------------- #
@dataclass
class RowResult:
    sr: str
    status: str = "OK"
    codes: list = field(default_factory=list)
    reasons: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    method: list = field(default_factory=list)
    lipid_pct: list = field(default_factory=lambda: [None, None, None])
    ratio_text: str = ""
    api_to_lipid: float | None = None
    mw_used: dict = field(default_factory=dict)

    def fail(self, e: Ambiguous):
        self.status = "MANUAL"
        self.codes.append(e.code)
        self.reasons.append(str(e))


@dataclass
class LipidState:
    slots: list            # slot indices (0..2) of present lipids
    ents: list
    qtys: list
    group: str             # REL | RELMASS | ABS | CONC
    rel_kind: str | None   # mol_ratio | mol_pct for REL
    r: list                # relative moles (same order as slots)
    total: float | None    # absolute mol (ABS) or mol/L (CONC)


COMMENT_HINT = re.compile(r"total lipid|lipid concentration|lipid:peptide|peptide:lipid|drug:total lipid|"
                          r"lipid:drug|drug:lipid|lipid:trehalose|µmol/ml|umol/ml", re.I)
MOLAR_EVIDENCE = re.compile(r"molar ratio|mol/mol|mol ?%", re.I)

GROUP_OF = {"mol_ratio": "REL", "mol_pct": "REL", "bare": "BARE", "rel_mass": "RELMASS",
            "mass": "ABS", "moles": "ABS", "conc_molar": "CONC", "conc_mass": "CONC"}


def lipid_stage(row, provider: MolarMassProvider, lenient: bool, comment: str, res: RowResult) -> LipidState:
    slots, ents, qtys, errors = [], [], [], []
    for i, (nc, qc) in enumerate(LIPID_SLOTS):
        name, qraw = clean(row.get(nc)), clean(row.get(qc))
        if is_blank(name) and is_blank(qraw):
            continue
        try:
            if is_blank(qraw):
                raise Ambiguous(
                    f"{nc} '{name}' has no quantity",
                    "FORMAT"
                )

            q = parse_qty(qraw)

            if q.kind == "nr":
                raise Ambiguous(
                    f"{nc} '{name}': amount not reported ('{qraw}')",
                    "NR"
                )

            # Reject zero lipid quantities
            if q.value == 0:
                raise Ambiguous(
                    f"{nc} '{name}': zero lipid quantity ('{qraw}') is not allowed",
                    "ZERO"
                )

            # Reject negative lipid quantities
            if q.value < 0:
                raise Ambiguous(
                    f"{nc} '{name}': negative lipid quantity ('{qraw}')",
                    "VALUE"
                )

            if is_blank(name):
                raise Ambiguous(
                    f"{qc} has a value but {nc} has no lipid name",
                    "FORMAT"
                )

            ent = resolve_lipid(name)

            if "+" in name:
                raise Ambiguous(
                    f"{nc} '{name}' lists more than one lipid",
                    "MIX"
                )
            if q.kind in ("part", "mass_per_lipid_mass"):
                raise Ambiguous(f"{nc} '{name}': quantity '{qraw}' has no usable basis for a lipid", "UNIT")
            slots.append(i); ents.append(ent); qtys.append(q)
            res.notes += [f"{nc}: {n}" for n in q.notes]
        except Ambiguous as e:
            errors.append(e)
    if errors:
        for e in errors:
            res.fail(e)
        raise errors[0]
    if not slots:
        raise Ambiguous("no lipid listed", "FORMAT")

    # ---- unit-less numbers ------------------------------------------------ #
    if any(q.kind == "bare" for q in qtys):
        explicit = {q.kind for q in qtys if q.kind in ("mol_ratio", "mol_pct")}
        others_ok = all(q.kind in ("mol_ratio", "mol_pct", "bare") for q in qtys)
        if not lenient:
            raise Ambiguous("unit-less lipid quantity (basis unclear; rerun with --lenient to infer from the "
                            "other lipids / Comments)", "UNIT")
        if len(explicit) == 1 and others_ok:
            adopt = explicit.pop()
        elif not explicit and others_ok and MOLAR_EVIDENCE.search(comment):
            adopt = "mol_ratio"
        else:
            raise Ambiguous("unit-less lipid quantity and no (mol/mol)/mol% neighbour or Comment to infer the unit from", "UNIT")
        for q in qtys:
            if q.kind == "bare":
                q.kind = adopt
        res.notes.append(f"unit-less lipid value(s) taken as {adopt.replace('_', '/')} (--lenient)")

    groups = {GROUP_OF[q.kind] for q in qtys}
    if len(groups) > 1:
        raise Ambiguous("lipid quantities mix incompatible unit types: "
                        + ", ".join(f"{clean(row.get(LIPID_SLOTS[s][0]))}='{q.raw}'" for s, q in zip(slots, qtys)), "UNIT")
    group = groups.pop()
    rel_kind, total = None, None

    if group == "REL":
        kinds = {q.kind for q in qtys}
        if len(kinds) > 1:
            raise Ambiguous("lipids mix mol/mol and mol%", "UNIT")
        rel_kind = kinds.pop()
        r = [q.value for q in qtys]
        if rel_kind == "mol_pct" and abs(sum(r) - 100) > 0.5:
            raise Ambiguous(f"lipid mol% sum to {sum(r):.2f}, not 100 (other components missing?)", "SUM")
        res.method.append("lipids: relative molar values used directly")
    elif group == "RELMASS":
        r = []
        for e, q in zip(ents, qtys):
            m = provider.mw(e); res.mw_used[e.raw] = m
            r.append(q.value / m)
        res.method.append("lipids: parts (w/w) -> mol via PubChem molar mass")
    elif group == "ABS":
        r = []
        for e, q in zip(ents, qtys):
            if q.kind == "moles":
                r.append(q.value)
            else:
                m = provider.mw(e); res.mw_used[e.raw] = m
                r.append(q.value / m)
        total = sum(r)
        res.method.append("lipids: absolute amounts -> mol (mass / PubChem molar mass)")
    else:  # CONC
        r = []
        for e, q in zip(ents, qtys):
            if q.kind == "conc_molar":
                r.append(q.value)
            else:
                m = provider.mw(e); res.mw_used[e.raw] = m
                r.append(q.value / m)
        total = sum(r)
        res.method.append("lipids: concentrations -> mol/L (mass conc / PubChem molar mass)")

    s = sum(r)

    if not math.isfinite(s) or s <= 0:
        raise Ambiguous(
            "Total lipid amount must be positive to calculate molar fractions.",
            "ZERO"
        )

    pct = [100.0 * x / s for x in r]
    for slot, p in zip(slots, pct):
        res.lipid_pct[slot] = fmt_sig(p, 5)
    smallest = min(pct)
    res.ratio_text = " : ".join(f"{fmt_sig(p / smallest, 3):g}" for p in pct)
    return LipidState(slots, ents, qtys, group, rel_kind, r, total)


def api_stage(row, lip: LipidState, provider: MolarMassProvider, lenient: bool, comment: str, res: RowResult):
    name, qraw = clean(row.get("Drug")), clean(row.get("Qty of drug"))
    if is_blank(name):
        raise Ambiguous("no API listed", "FORMAT")
    ent = resolve_api(name)
    if ent.undefined and "more than one API" in ent.undefined:
        raise Ambiguous(f"Drug '{name}': {ent.undefined}", "MIX")
    q = parse_qty(qraw)
    if q is None:
        raise Ambiguous("API quantity missing", "NR")
    if q.kind == "nr":
        raise Ambiguous(f"API amount not reported ('{qraw}')", "NR")
    res.notes += [f"API: {n}" for n in q.notes]
    hint = " Comments mention lipid amounts/ratios - check them." if COMMENT_HINT.search(comment) else ""

    def api_mw():
        m = provider.mw(ent); res.mw_used[ent.raw] = m
        return m

    # --- API given per lipid mass -------------------------------------------------
    if q.kind == "mass_per_lipid_mass":
        total_mw = 0.0
        fractions = [x / sum(lip.r) for x in lip.r]
        for e, f in zip(lip.ents, fractions):
            m = provider.mw(e); res.mw_used[e.raw] = m
            total_mw += f * m
        ratio = q.value * total_mw / api_mw()
        res.method.append("API: mass per lipid mass -> mol ratio using mole-fraction-weighted lipid molar mass")
        return ratio

    def absolute_branch(group, total):
        """Combine the API with an absolute total lipid amount (mol) or concentration (mol/L)."""
        if group == "ABS":
            if q.kind == "mass":
                n_api = q.value / api_mw()
            elif q.kind == "moles":
                n_api = q.value
            elif q.kind in ("conc_mass", "conc_molar"):
                raise Ambiguous(f"API is a concentration ('{qraw}') but the lipid total is an absolute amount: volume not given", "VOLUME")
            else:
                raise Ambiguous(_unit_msg(), "UNIT")
            res.method.append("API: absolute amount -> mol; ratio = n(API) / n(total lipid)")
            return n_api / total
        if q.kind == "conc_mass":
            c_api = q.value / api_mw()
        elif q.kind == "conc_molar":
            c_api = q.value
        elif q.kind in ("mass", "moles"):
            raise Ambiguous(f"API is an absolute amount ('{qraw}') but the lipid total is a concentration: volume not given", "VOLUME")
        else:
            raise Ambiguous(_unit_msg(), "UNIT")
        res.method.append("API: concentration -> mol/L; ratio = c(API) / c(total lipid)")
        res.notes.append("assumes API and lipid concentrations refer to the same volume")
        return c_api / total

    def _unit_msg():
        extra = " (rerun with --lenient to treat 'N part' as molar parts)" if q.kind == "part" else ""
        return f"API quantity '{qraw}' cannot be combined with the lipid amounts{extra}"

    if lip.group in ("ABS", "CONC"):
        if not is_blank(clean(row.get(TOTAL_COL))):
            res.notes.append(f"'{TOTAL_COL}' ignored: lipid amounts are already absolute")
        return absolute_branch(lip.group, lip.total)

    # ---- lipids are relative: try an API that is relative too ------------------------
    if lip.group == "REL" and lip.rel_kind == "mol_ratio":
        if q.kind == "mol_ratio":
            res.method.append("API: (mol/mol) used directly")
            return q.value / sum(lip.r)
        if q.kind == "part" and lenient:
            res.method.append("API: 'N part' taken as N molar parts alongside (mol/mol) lipids")
            res.notes.append("inferred: lipid (mol/mol) values are per N mol of API (--lenient)")
            return q.value / sum(lip.r)
    if lip.group == "RELMASS" and (q.kind == "rel_mass" or (q.kind == "part" and lenient)):
        if q.kind == "part":
            res.notes.append("inferred: 'N part' taken as w/w part like the lipids (--lenient)")
        res.method.append("API: parts (w/w) -> mol via PubChem molar mass")
        return (q.value / api_mw()) / sum(lip.r)

    # ---- otherwise an absolute total lipid amount is required ------------------------
    group, total = total_lipid(row, lip, provider, res, hint, q, qraw)
    return absolute_branch(group, total)


def total_lipid(row, lip: LipidState, provider: MolarMassProvider, res: RowResult, hint: str, q: Qty, qraw: str):
    """Read the 'Total lipid amount' column -> ('ABS', mol) or ('CONC', mol/L)."""
    raw = clean(row.get(TOTAL_COL))
    if is_blank(raw):
        raise Ambiguous("lipid amounts are only relative (mol/mol, mol% or parts w/w) and the API cannot be "
                        f"related to them directly: '{TOTAL_COL}' is empty." + hint, "NO_ABS_LIPID")
    try:
        t = parse_qty(raw)
        if t.kind == "nr":
            raise Ambiguous(f"'{TOTAL_COL}' not reported ('{raw}')", "NR")
        if t.kind not in ("moles", "conc_molar", "mass", "conc_mass"):
            raise Ambiguous(f"'{TOTAL_COL}' value '{raw}' is not an amount or concentration", "UNIT")
        if t.value <= 0:
            raise Ambiguous(
                f"'{TOTAL_COL}' value '{raw}' must be greater than zero",
                "ZERO"
            )
    except Ambiguous as e:
        raise Ambiguous(f"{TOTAL_COL}: {e}", e.code)
    # amount vs concentration must match the API *before* any molar mass is looked up
    t_is_amount = t.kind in ("moles", "mass")
    if t_is_amount and q.kind in ("conc_mass", "conc_molar"):
        raise Ambiguous(f"API is a concentration ('{qraw}') but {TOTAL_COL} is an absolute amount ('{raw}'): volume not given", "VOLUME")
    if not t_is_amount and q.kind in ("mass", "moles"):
        raise Ambiguous(f"API is an absolute amount ('{qraw}') but {TOTAL_COL} is a concentration ('{raw}'): volume not given", "VOLUME")
    res.notes += [f"{TOTAL_COL}: {n}" for n in t.notes]
    res.method.append(f"lipids: absolute total taken from '{TOTAL_COL}' column, split by the relative lipid ratios")
    if t.kind == "moles":
        return "ABS", t.value
    if t.kind == "conc_molar":
        return "CONC", t.value
    # mass or mass concentration -> mol needs the average lipid molar mass
    s = sum(lip.r)
    avg_mw = 0.0
    for e, r in zip(lip.ents, lip.r):
        m = provider.mw(e)
        res.mw_used[e.raw] = m
        avg_mw += (r / s) * m
    res.notes.append(f"average lipid molar mass {avg_mw:.1f} g/mol (mole-fraction weighted) used for the total lipid amount")
    return ("ABS" if t.kind == "mass" else "CONC"), t.value / avg_mw




def convert_row(row, provider: MolarMassProvider, lenient: bool) -> RowResult:
    sr = clean(row.get("Sr. no."))
    if re.fullmatch(r"\d+\.0", sr):
        sr = sr[:-2]
    res = RowResult(sr)
    comment = clean(row.get("Comments"))
    try:
        lip = lipid_stage(row, provider, lenient, comment, res)
    except Ambiguous as e:
        if not res.reasons:
            res.fail(e)
        return res
    try:
        res.api_to_lipid = api_stage(row, lip, provider, lenient, comment, res)
        if res.api_to_lipid is not None:
            res.api_to_lipid = fmt_sig(res.api_to_lipid, 4)
    except Ambiguous as e:
        res.fail(e)
    return res


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def load_sheet(path, sheet) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=sheet, header=None, dtype=object)
    hdr = None
    for i in range(min(20, len(raw))):
        if any(clean(c) == "Sr. no." for c in raw.iloc[i]):
            hdr = i
            break
    if hdr is None:
        sys.exit(f"Could not find the header row ('Sr. no.') in sheet '{sheet}'.")
    df = raw.iloc[hdr + 1:].copy()
    df.columns = [clean(c) for c in raw.iloc[hdr]]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        sys.exit(f"Missing required columns: {missing}")
    df = df[df["Sr. no."].notna()].reset_index(drop=True)
    return df


OUT_FONT = Font(name="Arial", size=10)
HDR_FONT = Font(name="Arial", size=10, bold=True)
HDR_FILL = PatternFill("solid", fgColor="D9E1F2")
MANUAL_FILL = PatternFill("solid", fgColor="FFF2CC")
OK_FILL = PatternFill("solid", fgColor="E2EFDA")


def write_workbook(df, results, provider, out_path, lenient):
    wb = Workbook()
    ws = wb.active
    ws.title = "Molar ratios"
    headers = (["Sr. no.", "Status", "Reason code", "Manual-conversion reason"]
               + [c for pair in LIPID_SLOTS for c in pair] + [TOTAL_COL, "Drug", "Qty of drug"]
               + ["L-1 mol% of lipid", "L-2 mol% of lipid", "L-3 mol% of lipid",
                  "Lipid molar ratio (smallest = 1)", "API:lipid (mol/mol)", "Lipid:API (mol/mol)",
                  "Method", "Assumptions / notes", "Molar masses used (g/mol)", "Comments (original)"])
    ws.append(headers)
    for (_, row), res in zip(df.iterrows(), results):
        ratio = res.api_to_lipid
        ws.append([
            res.sr, res.status, ", ".join(uniq(res.codes)), " | ".join(res.reasons),
            *[clean(row.get(c)) for pair in LIPID_SLOTS for c in pair],
            clean(row.get(TOTAL_COL)), clean(row.get("Drug")), clean(row.get("Qty of drug")),
            *res.lipid_pct, res.ratio_text,
            ratio, fmt_sig(1 / ratio, 4) if ratio else None,
            " | ".join(uniq(res.method)), " | ".join(uniq(res.notes)),
            "; ".join(f"{k}: {v:.2f}" for k, v in res.mw_used.items()),
            clean(row.get("Comments")),
        ])
    widths = [8, 10, 14, 60, 22, 16, 22, 16, 18, 14, 16, 26, 20, 12, 12, 12, 18, 14, 14, 50, 45, 40, 60]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    for c in ws[1]:
        c.font, c.fill = HDR_FONT, HDR_FILL
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for r_idx, res in enumerate(results, start=2):
        fill = MANUAL_FILL if res.status == "MANUAL" else OK_FILL
        for c in ws[r_idx]:
            c.font = OUT_FONT
            c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.cell(r_idx, 2).fill = fill
        if res.status == "MANUAL":
            ws.cell(r_idx, 4).fill = MANUAL_FILL
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions

    ws2 = wb.create_sheet("Molar masses")
    ws2.append(["Name (as in sheet)", "Role", "Status", "Molar mass (g/mol)", "Source", "Query used",
                "PubChem CID(s)", "PubChem title", "Formula", "Queries tried", "Message"])
    for name, a in sorted(provider.audit.items(), key=lambda kv: (kv[1]["role"], kv[0].lower())):
        ws2.append([name, a["role"], a["status"], a["mw"], a["source"], a["query"], a["cids"],
                    a["title"], a["formula"], a["tried"], a["message"]])
    for i, w in enumerate([38, 8, 12, 16, 16, 40, 22, 40, 16, 60, 70], start=1):
        ws2.column_dimensions[get_column_letter(i)].width = w
    for row in ws2.iter_rows():
        for c in row:
            c.font = HDR_FONT if c.row == 1 else OUT_FONT
            if c.row == 1:
                c.fill = HDR_FILL
    ws2.freeze_panes = "A2"

    ws3 = wb.create_sheet("Legend")
    lines = [
        ("Status OK", "Both the lipid molar ratio and the API:lipid ratio were computed without guessing."),
        ("Status MANUAL", "At least one value was ambiguous; see 'Manual-conversion reason'. Lipid mol% columns are still "
                          "filled when the lipid part alone was unambiguous."),
        ("API:lipid (mol/mol)", "mol API / mol total lipid (all lipids summed)."),
        ("Lipid molar ratio", "Lipid mol fractions scaled so the smallest component = 1."),
        ("Reason codes", "NO_ABS_LIPID = only relative lipid amounts; UNIT = unit missing / incompatible; "
                 "VOLUME = mass vs concentration; NR = not reported; MW = molar mass unavailable/ambiguous; "
                 "FORMAT = unrecognised text; MIX = several compounds in one cell; SUM = mol% do not sum to 100; "
                 "ZERO = zero lipid quantity or non-positive total lipid amount; "
                 "VALUE = negative lipid quantity."),
        ("--lenient used", "Yes" if lenient else "No"),
        ("Total lipid amount", "Used only when lipid amounts are relative; see the script docstring."),
        ("Concentration assumption", "When lipids and API are both concentrations, both are assumed to refer to the same volume."),
    ]
    for k, v in lines:
        ws3.append([k, v])
    ws3.column_dimensions["A"].width = 26
    ws3.column_dimensions["B"].width = 120
    for row in ws3.iter_rows():
        for c in row:
            c.font = HDR_FONT if c.column == 1 else OUT_FONT
            c.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(out_path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="Peptide_APIs_list.xlsx")
    ap.add_argument("-o", "--output", default="Standardized_dataset_molar_ratios.xlsx")
    ap.add_argument("--sheet", default=SHEET_DEFAULT)
    ap.add_argument("--overrides", help="CSV: name,molar_mass[,source] (g/mol)")
    ap.add_argument("--cache", default="pubchem_cache.json")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--lenient", action="store_true", help="accept the inferences described in the module docstring")
    args = ap.parse_args(argv)

    df = load_sheet(args.input, args.sheet)
    provider = MolarMassProvider(args.overrides, args.cache, args.offline)
    results = [convert_row(row, provider, args.lenient) for _, row in df.iterrows()]
    write_workbook(df, results, provider, args.output, args.lenient)

    n_ok = sum(r.status == "OK" for r in results)
    print(f"{len(results)} rows: {n_ok} converted, {len(results) - n_ok} flagged MANUAL -> {args.output}")
    codes = Counter(c for r in results for c in uniq(r.codes))
    for code, n in codes.most_common():
        print(f"  {code:<13} {n} rows")
    bad = sorted({n for n, a in provider.audit.items() if a["mw"] is None})
    if bad:
        print("\nMolar masses that could not be resolved (add to an --overrides CSV to include them):")
        for n in bad:
            print(f"  - {n}: {provider.audit[n]['message'] or provider.audit[n]['status']}")


if __name__ == "__main__":
    main()