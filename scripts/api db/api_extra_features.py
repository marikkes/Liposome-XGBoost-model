"""
Extra API descriptors computed from SMILES (RDKit).

Idea: the APIs that are fitted badly are not described well by size and
polarity alone. These features add information about charge, macrocycle
structure, amide density, lipidation and sulfur-containing motifs.
All columns are prefixed with "apx_" so they form one feature group.

Charges are estimates from functional-group counts (not true pKa-based
values). If you have amino acid sequences, Bio.SeqUtils.ProtParam
(ProteinAnalysis.charge_at_pH, isoelectric_point, gravy) is more accurate
for the linear peptides and can be added as extra columns.
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

_SMARTS = {
    # basic groups (amide/aniline-type nitrogens excluded)
    "prim_amine": "[NX3;H2;!$(NC=[O,S,N]);!$(N-a)][CX4]",
    "sec_amine": "[NX3;H1;!$(NC=[O,S,N]);!$(N-a)]([CX4])[CX4]",
    "tert_amine": "[NX3;H0;!$(NC=[O,S,N]);!$(N-a)]([CX4])([CX4])[CX4]",
    "guanidine": "[NX3;!$(NC=O)]C(=[NX2;!$(N-C=O)])[NX3;!$(NC=O)]",
    # acidic groups
    "carboxylic_acid": "[CX3](=O)[OX2H1,OX1-]",
    "sulfonate_phosphate": "[$([SX4](=O)(=O)[OX2H1,OX1-]),$([PX4](=O)[OX2H1,OX1-])]",
    # structure motifs
    "amide": "[CX3](=O)[NX3]",
    "disulfide": "[SX2][SX2]",
    "thiazole": "c1cscn1",
    "long_alkyl_chain": "[CH2][CH2][CH2][CH2][CH2][CH2][CH2][CH2]",
}
_PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in _SMARTS.items()}


def _count(mol, name):
    return len(mol.GetSubstructMatches(_PATTERNS[name]))


def extra_features_from_smiles(smiles):
    """Return a dict of apx_* features, or None for an invalid SMILES."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None

    heavy = mol.GetNumHeavyAtoms()
    mw = Descriptors.MolWt(mol)

    n_basic = (_count(mol, "prim_amine") + _count(mol, "sec_amine")
               + _count(mol, "tert_amine") + _count(mol, "guanidine"))
    n_acidic = _count(mol, "carboxylic_acid") + _count(mol, "sulfonate_phosphate")
    n_amide = _count(mol, "amide")

    ring_sizes = [len(r) for r in mol.GetRingInfo().AtomRings()]
    largest_ring = max(ring_sizes) if ring_sizes else 0

    return {
        "apx_n_basic": n_basic,
        "apx_n_acidic": n_acidic,
        "apx_net_charge_est": n_basic - n_acidic,
        "apx_abs_charge_est": abs(n_basic - n_acidic),
        "apx_charge_per_kda": (n_basic - n_acidic) / mw * 1000.0,
        "apx_n_amide": n_amide,
        "apx_amide_density": n_amide / heavy if heavy else 0.0,
        "apx_largest_ring": largest_ring,
        "apx_is_macrocycle": int(largest_ring >= 12),
        "apx_has_disulfide": int(_count(mol, "disulfide") > 0),
        "apx_has_lipid_chain": int(_count(mol, "long_alkyl_chain") > 0),
        "apx_n_thiazole": _count(mol, "thiazole"),
        "apx_logp_per_heavy": Crippen.MolLogP(mol) / heavy if heavy else 0.0,
        "apx_tpsa_per_heavy": rdMolDescriptors.CalcTPSA(mol) / heavy if heavy else 0.0,
        "apx_fsp3": rdMolDescriptors.CalcFractionCSP3(mol),
    }


def build_extra_api_features(api_smiles):
    """
    api_smiles: dict {api_name: smiles} or a Series indexed by API name.
    Returns a DataFrame indexed by API name. APIs with invalid SMILES are
    reported and left out (merge with how="left" and decide what to do).
    """
    items = api_smiles.items() if hasattr(api_smiles, "items") else api_smiles
    rows, bad = {}, []
    for api, smi in items:
        feats = extra_features_from_smiles(smi)
        if feats is None:
            bad.append(api)
        else:
            rows[api] = feats
    if bad:
        print(f"WARNING: no valid SMILES for: {bad}")
    return pd.DataFrame.from_dict(rows, orient="index")


# How to merge into the model matrix (adapt the column name):
#   extra = build_extra_api_features(dict(zip(apis_df["api"], apis_df["smiles"])))
#   X = X.join(extra, on=api_name_series)       # one row of apx_* per sample
#   or: X = pd.concat([X, extra.loc[groups].reset_index(drop=True)], axis=1)