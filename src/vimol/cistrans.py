"""Cis/trans classification of peptide and peptoid backbone bonds.

A peptide bond's rotation is described by the omega dihedral,
``Cα(i)-C(i)-N(i+1)-Cα(i+1)``: near 0° it is cis, near 180° trans. This is
the same walk :func:`vimol.select.peptide_motifs` already builds for the
ribbon/RMSD backbone presets, and it does not depend on where a residue's
side chain attaches -- a peptoid's N-substituted backbone (no amide H) is
the same N-Cα-C path a peptide's is, so no separate peptoid handling is
needed here.
"""
from __future__ import annotations

import math
import re
from typing import List, Optional, Sequence, Tuple

from .editor import measure_value
from .molecule import Molecule
# The private variant: classification needs the bond graph alongside the
# runs to notice a cyclic backbone's ring-closing peptide bond, which the
# public runs-only view cannot express.
from .select import _peptide_motifs

# |omega| below this is cis, at or above it is trans -- the standard
# literature convention, and a strict binary split with no third bucket.
_CIS_MAX_ABS_OMEGA = 90.0

# Boltzmann population of each classification across a multi-frame file,
# weighted by the energy in each frame's XYZ comment line. Energies are
# always read as Hartree (the convention CREST/xtb/ORCA write when the
# comment is a bare or labeled electronic energy) -- there is deliberately
# no unit auto-detection: a silently wrong unit produces a distribution that
# still looks plausible (collapsed onto one conformer, or smeared flat),
# so getting it wrong is worse than not offering the feature at all.
TEMPERATURE_K = 298.15
_KB_HARTREE_PER_K = 3.166811563e-6
_KT_HARTREE = _KB_HARTREE_PER_K * TEMPERATURE_K

# A bare float is CREST's own convention (the whole comment IS the energy).
_BARE_FLOAT_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
# "energy", "energy:", "energy=", "E", "E=" ... followed by the number --
# the xtb/ORCA-style labeled convention.
_LABELED_ENERGY_RE = re.compile(
    r"(?:^|\s)(?:energy|e)\s*[:=]?\s*([+-]?\d+\.\d+(?:[eE][+-]?\d+)?)",
    re.IGNORECASE)
# Fallback: a decimal-point number anywhere in the comment (excludes bare
# integers like a model/frame index, which a comment often also carries).
_DECIMAL_RE = re.compile(r"[+-]?\d+\.\d+(?:[eE][+-]?\d+)?")


def parse_energy(comment: str) -> Optional[float]:
    """Pull one energy value out of an XYZ comment line, or ``None``.

    Three conventions, tried in order of confidence: the whole comment is
    the number (CREST); a label ("energy"/"E", "=" or ":" optional)
    precedes it (xtb, ORCA); or exactly one decimal number appears
    anywhere in the comment. Two or more equally plausible numbers with no
    label to disambiguate them is not a confident read -- ``None``, same
    as a comment with no number at all.
    """
    text = comment.strip()
    if not text:
        return None
    if _BARE_FLOAT_RE.match(text):
        return float(text)
    labeled = _LABELED_ENERGY_RE.search(text)
    if labeled:
        return float(labeled.group(1))
    decimals = _DECIMAL_RE.findall(text)
    if len(decimals) == 1:
        return float(decimals[0])
    return None


def boltzmann_breakdown(classifications: Sequence[str],
                        energies_hartree: Sequence[float],
                        min_pct: float = 1.0) -> List[Tuple[str, float]]:
    """Boltzmann-weighted population of each distinct classification string.

    ``classifications`` and ``energies_hartree`` are parallel, one pair per
    frame -- every frame must already have a real (non-``None``)
    classification and energy; filtering that is the caller's job, not
    this function's. Weights are relative to the group's own minimum
    energy (numerically stable, and the group's reference point is the
    only one that matters for population *within* the group). Returns
    ``(classification, percentage)`` pairs, rounded to nothing here (the
    caller rounds for display), sorted by descending population, with
    anything under ``min_pct`` dropped -- population that round to 100%
    across the survivors is not guaranteed, by design.
    """
    if not classifications or len(classifications) != len(energies_hartree):
        return []
    e_min = min(energies_hartree)
    weights = [math.exp(-(e - e_min) / _KT_HARTREE) for e in energies_hartree]
    total = sum(weights)
    populations: dict = {}
    for cls, w in zip(classifications, weights):
        populations[cls] = populations.get(cls, 0.0) + w
    breakdown = [(cls, 100.0 * w / total) for cls, w in populations.items()]
    breakdown = [item for item in breakdown if item[1] >= min_pct]
    breakdown.sort(key=lambda item: item[1], reverse=True)
    return breakdown


def classify_cis_trans(molecule: Molecule) -> Optional[str]:
    """One ``c``/``t`` character per peptide bond, chain by chain.

    A linear chain of N residues yields N-1 characters, one per
    Cα(i)-C(i)-N(i+1) junction; a *cyclic* chain yields N, the extra one
    for the ring-closing bond back from the last residue's carbonyl to the
    first residue's nitrogen -- omitting it would silently merge cyclic
    conformers that differ only in that omega. Multiple chains (a real
    chain break, not just a gap in the file) join with ``/``, in the order
    the motif walk returns them. A chain of a single residue has no
    peptide bond to classify and is dropped; ``None`` means nothing in the
    molecule survived that filter.
    """
    runs, neighbors, _symbols = _peptide_motifs(molecule)
    chains = []

    def omega_char(ca_i: int, c_i: int, n_j: int, ca_j: int) -> str:
        omega = measure_value(molecule, (ca_i, c_i, n_j, ca_j))
        return ("c" if omega is not None and abs(omega) < _CIS_MAX_ABS_OMEGA
                else "t")

    for run in runs:
        if len(run) < 2:
            continue
        chars = [omega_char(ca_i, c_i, n_j, ca_j)
                 for (_n_i, ca_i, c_i, _o_i), (n_j, ca_j, _c_j, _o_j)
                 in zip(run, run[1:])]
        first_n, first_ca = run[0][0], run[0][1]
        last_ca, last_c = run[-1][1], run[-1][2]
        if first_n in neighbors[last_c]:
            chars.append(omega_char(last_ca, last_c, first_n, first_ca))
        chains.append("".join(chars))
    if not chains:
        return None
    return "/".join(chains)


__all__ = ["classify_cis_trans", "parse_energy", "boltzmann_breakdown", "TEMPERATURE_K"]
