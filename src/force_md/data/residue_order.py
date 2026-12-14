"""Residue identity follows first appearance in the source atom topology.

Residue numbers are labels, not sequence positions (e.g. 72, 860, 73).
Chain and PDB insertion code are part of the identity; stable grouping also supports interleaved atoms.
"""
import numpy as np


def residue_order(resid, chain, insertion_code=None):
    """Return original residue labels, first atom indices and atom-to-residue IDs."""
    resid, chain = np.asarray(resid), np.asarray(chain)
    if resid.ndim != 1 or chain.shape != resid.shape:
        raise ValueError("resid and chain must be matching 1-D arrays")
    if insertion_code is None:
        insertion_code = np.full(len(resid), "")
    insertion_code = np.asarray(insertion_code)
    if insertion_code.shape != resid.shape:
        raise ValueError("insertion_code must match the 1-D resid array")
    lookup, first = {}, []
    inverse = np.empty(len(resid), dtype=np.int64)
    for atom, (ch, label, code) in enumerate(
        zip(chain.tolist(), resid.tolist(), insertion_code.tolist())
    ):
        code = code.decode() if isinstance(code, bytes) else str(code)
        key = (ch, label, code.strip())
        if key not in lookup:
            lookup[key] = len(first)
            first.append(atom)
        inverse[atom] = lookup[key]
    first = np.asarray(first, dtype=np.int64)
    return resid[first], first, inverse


def pdb_insertion_codes(pdb_text, num_atoms):
    """Read column 27 in protein ATOM order; never silently omit identity data."""
    if isinstance(pdb_text, bytes):
        pdb_text = pdb_text.decode()
    records = [line for line in pdb_text.splitlines() if line.startswith("ATOM")]
    if len(records) != num_atoms or any(len(line) < 27 for line in records):
        raise ValueError("PDB ATOM records must match the atom arrays and include column 27")
    return np.asarray([line[26].strip() for line in records])
