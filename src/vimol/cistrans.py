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
from .select import _peptide_motifs, ring_systems

# |omega| below this is cis, at or above it is trans -- the standard
# literature convention, and a strict binary split with no third bucket.
_CIS_MAX_ABS_OMEGA = 90.0

# A ring system at least this big, carrying amides, makes the molecule a
# macrocycle: a cyclic peptide/peptoid, where the ring's own amides are the
# conformational question and the exocyclic tail is noise. Twelve is the
# usual line between an ordinary ring and a macrocycle, and it sits well
# clear of proline's pyrrolidine (5) and of the 6-membered diketopiperazine
# that a cyclic dipeptide forms -- both of which stay on the linear path,
# where the head-to-tail closure already handles them.
_MACROCYCLE_MIN_ATOMS = 12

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


def _amide_ring_systems(molecule: Molecule, neighbors, symbols, carbonyls):
    """Macrocyclic ring systems, each with the amide C-N bonds inside it.

    Returns ``[(ring_atoms, [(carbonyl_C, amide_N), ...]), ...]``, only for
    systems of at least :data:`_MACROCYCLE_MIN_ATOMS` atoms that actually
    carry an amide. The size test alone is not enough: a steroid or a
    porphyrin is a big ring system with no amide in it, and restricting a
    peptide's classification to one of those would report nothing at all.

    Built from the ``neighbors`` the motif walk already returned, so a
    frame is never bond-perceived twice -- this runs over every frame of a
    multi-thousand-frame ensemble on one keypress.
    """
    systems = []
    for ring in ring_systems(neighbors):
        if len(ring) < _MACROCYCLE_MIN_ATOMS:
            continue
        inside = set(ring)
        amides = []
        for carbon in ring:
            # The motif walk's own carbonyl verdict, not a second opinion:
            # a rule of "terminal oxygen" would also accept a hydroxyl and
            # read hydrogen-free threonine's C-OH as an amide.
            if carbon not in carbonyls:
                continue
            amides.extend((carbon, n) for n in neighbors[carbon]
                          if symbols[n] == "N" and n in inside)
        if amides:
            systems.append((inside, amides))
    return systems


def _ring_omega_atoms(carbon: int, nitrogen: int, ring, neighbors):
    """The two Cα-side atoms of a ring amide no motif pair describes.

    Each is the bond partner's *other* neighbour inside the ring. Ambiguity
    is refused rather than guessed: in a proline fused into a macrocycle the
    nitrogen has two ring neighbours (Cα and Cδ), and picking Cδ would flip
    c and t on exactly the residue whose cis state people care about. Those
    bonds are motif pairs anyway, and are classified as such before this is
    ever reached.

    KNOWN GAP: refusing drops that amide from the string entirely, which is
    the same silent class-merge that including the lactam exists to
    prevent. Reaching it needs a non-motif amide sitting at a ring fusion
    point, which nothing seen so far does -- but a third state would be
    honester than omission if something ever gets there.
    """
    carbon_side = [x for x in neighbors[carbon] if x in ring and x != nitrogen]
    nitrogen_side = [x for x in neighbors[nitrogen] if x in ring and x != carbon]
    if len(carbon_side) != 1 or len(nitrogen_side) != 1:
        return None
    return carbon_side[0], nitrogen_side[0]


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

    A MACROCYCLE is classified on its ring alone (see
    :data:`_MACROCYCLE_MIN_ATOMS`). In a cyclic peptide it is the ring's
    amides that are the conformational question; a pendant tail's omegas
    are a separate, largely independent story, and letting them into the
    same string makes every Boltzmann class a product of the two. The ring
    string covers every amide in the ring, including a side-chain lactam
    that no backbone walk passes through -- that bond closes the ring, and
    dropping it would merge conformers differing only there.
    """
    runs, neighbors, symbols, carbonyls = _peptide_motifs(molecule)

    def omega_char(ca_i: int, c_i: int, n_j: int, ca_j: int) -> str:
        omega = measure_value(molecule, (ca_i, c_i, n_j, ca_j))
        return ("c" if omega is not None and abs(omega) < _CIS_MAX_ABS_OMEGA
                else "t")

    macrocycles = _amide_ring_systems(molecule, neighbors, symbols, carbonyls)
    if macrocycles:
        chains = []
        for ring, amides in macrocycles:
            # Motif pairs first, in backbone order -- they carry real Cα
            # atoms, and their order is the one a chemist reads the ring
            # in. Whatever is left (a lactam) follows by atom index. The
            # order must come from topology alone: rotating the string to
            # some "canonical" start chosen by its own c/t values would
            # collapse cttt and tctt into one Boltzmann class.
            chars, done = [], set()
            for run in runs:
                for (_n_i, ca_i, c_i, _o_i), (n_j, ca_j, _c_j, _o_j) in zip(run, run[1:]):
                    if (c_i, n_j) in amides and (c_i, n_j) not in done:
                        done.add((c_i, n_j))
                        chars.append(omega_char(ca_i, c_i, n_j, ca_j))
                if len(run) < 2:
                    continue
                first_n, first_ca = run[0][0], run[0][1]
                last_ca, last_c = run[-1][1], run[-1][2]
                if (last_c, first_n) in amides and (last_c, first_n) not in done:
                    done.add((last_c, first_n))
                    chars.append(omega_char(last_ca, last_c, first_n, first_ca))
            for carbon, nitrogen in sorted(set(amides) - done):
                ends = _ring_omega_atoms(carbon, nitrogen, ring, neighbors)
                if ends is not None:
                    chars.append(omega_char(ends[0], carbon, nitrogen, ends[1]))
            if chars:
                chains.append("".join(chars))
        if chains:
            return "/".join(chains)

    chains = []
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


def macrocycle_size(molecule: Molecule) -> Optional[int]:
    """Atom count of the macrocycle a classification is restricted to, if
    any -- what the viewer tells the user so a string that got shorter does
    not read as a regression.

    This counts the fused ring SYSTEM, not a single cycle: a proline in the
    ring shares its N-Cα bond with the pyrrolidine, so the two fuse and the
    count runs three past the macrocycle's own size. Hence the viewer says
    "N ring atoms" and not "N-membered", which would be a claim about a
    cycle and would be wrong exactly there.
    """
    runs, neighbors, symbols, carbonyls = _peptide_motifs(molecule)
    if not runs:
        return None
    systems = _amide_ring_systems(molecule, neighbors, symbols, carbonyls)
    return max((len(ring) for ring, _amides in systems), default=None)


__all__ = ["classify_cis_trans", "macrocycle_size", "parse_energy",
           "boltzmann_breakdown", "TEMPERATURE_K"]
