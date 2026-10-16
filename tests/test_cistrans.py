import os

import numpy as np
import pytest

from vimol.cistrans import (boltzmann_breakdown, classify_cis_trans,
                            macrocycle_size, parse_energy)
from vimol.molecule import Molecule
from vimol.parsers import xyz

_DATA = os.path.join(os.path.dirname(__file__), "..", "docs", "media", "demo")
_EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")


def _mol(symbols, positions, bonds):
    molecule = Molecule(symbols=list(symbols),
                        positions=np.asarray(positions, dtype=float), name="")
    molecule.bonds = bonds
    return molecule


def _dipeptide(ca5_pos, offset=0.0):
    """N0 CA1 C2 O3 - N4 CA5 C6 O7, one peptide bond (residue 0 -> 1).

    Only CA1/C2/N4/CA5 (the omega dihedral's four atoms) have geometry that
    matters; everything else just needs to satisfy the motif detector.
    """
    positions = np.array([
        [-1.5, -1.0, 0.0], [-0.5, 1.2, 0.0], [0.0, 0.0, 0.0], [-0.5, -1.5, 1.0],
        [1.33, 0.0, 0.0], list(ca5_pos), [2.5, -1.0, 0.0], [3.0, -2.0, 0.0],
    ])
    positions[:, 0] += offset
    bonds = [
        (0, 1, 1), (1, 2, 1), (2, 3, 2), (2, 4, 1),
        (4, 5, 1), (5, 6, 1), (6, 7, 2),
    ]
    return _mol(["N", "C", "C", "O", "N", "C", "C", "O"], positions, bonds)


def _lactam_macrocycle(flip_lactam=False, with_tail=False):
    """A polymyxin-shaped macrocycle: a 12-membered ring of three residues
    head-to-tail, closed by a side-chain lactam rather than by a peptide
    bond, optionally carrying an exocyclic two-residue tail.

    Ring atoms 0-11 are CA1 C2 N3 CA4 C5 N6 CA7 C8 N12 X11 X10 X9. Two of
    its three amides (C2-N3, C5-N6) are ordinary motif pairs; the third
    (C8-N12) is the lactam, which no backbone walk passes through.
    ``flip_lactam`` reflects atom 9 across the C8-N12 axis, which turns
    that one omega from 0 to 180 and NOTHING else -- the other two omegas
    do not involve atom 9 -- so the lactam's character is identifiable in
    the result.
    """
    import math

    symbols, positions, bonds = [], [], []

    def add(symbol, point):
        symbols.append(symbol)
        positions.append(list(point))
        return len(symbols) - 1

    radius = 3.4
    sequence = ["C", "C", "N", "C", "C", "N", "C", "C", "N", "C", "C", "C"]
    ring = [add(s, [radius * math.cos(2 * math.pi * k / 12),
                    radius * math.sin(2 * math.pi * k / 12), 0.0])
            for k, s in enumerate(sequence)]
    if flip_lactam:
        anchor = np.array(positions[ring[7]])
        axis = np.array(positions[ring[8]]) - anchor
        axis = axis / np.linalg.norm(axis)
        point = np.array(positions[ring[9]])
        positions[ring[9]] = list(
            2 * (anchor + axis * float(np.dot(point - anchor, axis))) - point)
    for k in range(12):
        bonds.append((ring[k], ring[(k + 1) % 12], 1))
    for carbonyl in (1, 4, 7):
        bonds.append((ring[carbonyl],
                      add("O", np.array(positions[ring[carbonyl]]) * 1.40), 2))
    n_term = add("N", np.array(positions[ring[0]]) * 1.42)
    bonds.append((ring[0], n_term, 1))
    if with_tail:
        previous = n_term
        for t in range(2):
            carbon = add("C", [6.0 + 1.5 * t, 1.2 + 1.5 * t, 0.9])
            oxygen = add("O", [6.0 + 1.5 * t, 1.2 + 1.5 * t, 2.1])
            alpha = add("C", [7.2 + 1.5 * t, 1.9 + 1.5 * t, 0.2])
            nitrogen = add("N", [8.4 + 1.5 * t, 2.6 + 1.5 * t, 0.9])
            bonds += [(previous, carbon, 1), (carbon, oxygen, 2),
                      (carbon, alpha, 1), (alpha, nitrogen, 1)]
            previous = nitrogen
    return _mol(symbols, positions, bonds)


def test_macrocycle_is_classified_on_its_ring_alone():
    """A cyclic peptide's conformational question is its ring; a pendant
    tail's omegas are a separate story, and letting them into the same
    string makes every Boltzmann class a product of the two. Adding a whole
    two-residue tail must not change the answer by a single character."""
    bare = classify_cis_trans(_lactam_macrocycle())
    tailed = classify_cis_trans(_lactam_macrocycle(with_tail=True))
    assert bare == tailed == "ccc"
    assert macrocycle_size(_lactam_macrocycle(with_tail=True)) == 12


def test_macrocycle_counts_the_side_chain_lactam_too():
    """The lactam closes the ring but no motif pair describes it, so a
    motif-only walk would report two amides for a three-amide ring and
    merge conformers that differ only there. Flipping that one omega has
    to move exactly the last character."""
    assert classify_cis_trans(_lactam_macrocycle(flip_lactam=True)) == "cct"
    assert classify_cis_trans(_lactam_macrocycle(flip_lactam=True,
                                                 with_tail=True)) == "cct"


def test_a_linear_peptide_reports_no_macrocycle():
    assert macrocycle_size(_dipeptide([1.33, -1.2, 0.0])) is None
    text = open(os.path.join(_DATA, "trpcage.xyz")).read()
    assert macrocycle_size(xyz.parse(text)[0]) is None


def test_trpcage_demo_is_essentially_all_trans():
    text = open(os.path.join(_DATA, "trpcage.xyz")).read()
    molecule = xyz.parse(text)[0]
    result = classify_cis_trans(molecule)
    assert result is not None
    assert "/" not in result           # one continuous chain
    assert set(result) == {"t"}
    # The length matters as much as the letters: a misfire that restricted
    # this to some small ring (a proline, a Trp indole) would still be
    # all-trans with no slash, and would still pass the assertions above.
    assert len(result) == 22           # 23 backbone motifs, 22 peptide bonds


def test_single_amino_acid_has_no_peptide_bond_to_classify():
    text = open(os.path.join(_EXAMPLES, "threonine.xyz")).read()
    molecule = xyz.parse(text)[0]
    assert classify_cis_trans(molecule) is None


def test_non_peptide_molecule_returns_none():
    text = open(os.path.join(_EXAMPLES, "benzene.xyz")).read()
    molecule = xyz.parse(text)[0]
    assert classify_cis_trans(molecule) is None


def test_omega_180_is_trans():
    molecule = _dipeptide([1.33, -1.2, 0.0])
    assert classify_cis_trans(molecule) == "t"


def test_omega_0_is_cis():
    molecule = _dipeptide([1.33, 1.2, 0.0])
    assert classify_cis_trans(molecule) == "c"


def test_multiple_chains_join_with_slash_in_file_order():
    trans = _dipeptide([1.33, -1.2, 0.0], offset=0.0)
    cis = _dipeptide([1.33, 1.2, 0.0], offset=100.0)
    n = trans.n_atoms
    symbols = list(trans.symbols) + list(cis.symbols)
    positions = np.vstack([trans.positions, cis.positions])
    bonds = list(trans.bonds) + [(i + n, j + n, order) for i, j, order in cis.bonds]
    molecule = _mol(symbols, positions, bonds)
    assert classify_cis_trans(molecule) == "t/c"


def test_cyclic_peptide_classifies_the_ring_closing_bond_too():
    """A cyclic chain of N residues has N peptide bonds, not N-1 -- dropping
    the ring-closing one would silently merge cyclic conformers that differ
    only in that omega. Diketopiperazine: a planar cyclic dipeptide whose
    two amides are both cis (in-plane dihedral of consecutive hexagon
    vertices is 0°), so the answer is 'cc' -- two characters for two
    residues, where a linear dipeptide gives one."""
    import math

    r = 1.45
    ring = [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a)), 0.0)
            for a in range(0, 360, 60)]
    # ring order: N1 CA1 C1 N2 CA2 C2; carbonyl O's radially outward.
    scale = (r + 1.23) / r
    o1 = tuple(c * scale for c in ring[2])
    o2 = tuple(c * scale for c in ring[5])
    molecule = _mol(
        ["N", "C", "C", "N", "C", "C", "O", "O"],
        list(ring) + [o1, o2],
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1), (5, 0, 1),
         (2, 6, 2), (5, 7, 2)])
    assert classify_cis_trans(molecule) == "cc"


# -- energy parsing (Boltzmann distribution) -----------------------------

@pytest.mark.parametrize("comment,expected", [
    ("-40.712345670", -40.71234567),               # CREST: bare energy
    ("  -40.712345670  ", -40.71234567),            # incidental whitespace
    ("energy: -40.712345670 gnorm: 0.000123 xtb: 6.5.1", -40.71234567),
    ("Coordinates from ORCA-job trp E -1057.123456789", -1057.123456789),
    ("E=-1057.123456789", -1057.123456789),
    ("1 -40.712345670", -40.71234567),               # one decimal amid ints
])
def test_parse_energy_recognizes_common_conventions(comment, expected):
    assert parse_energy(comment) == pytest.approx(expected)


@pytest.mark.parametrize("comment", [
    "",
    "Trp-cage miniprotein (PDB 1RIJ, model 1)",     # no number at all
    "model 1 -40.71 -39.98",                        # two decimals, no label
])
def test_parse_energy_returns_none_when_not_confident(comment):
    assert parse_energy(comment) is None


def test_boltzmann_breakdown_weights_by_energy_not_frame_count():
    """Two 't' frames close in energy to a single, lower-energy 'c' frame
    -- population follows the Boltzmann factor, not a majority vote."""
    breakdown = boltzmann_breakdown(
        ["t", "t", "c"], [-100.0000000, -100.0007000, -100.0012000])
    assert breakdown[0][0] == "c"
    assert breakdown == [("c", pytest.approx(53.49212511584613)),
                         ("t", pytest.approx(46.50787488415387))]


def test_boltzmann_breakdown_drops_populations_under_one_percent():
    # A conformer ~0.02 Hartree (~12.5 kcal/mol) above the minimum is
    # negligible at 298.15 K -- its whole population rounds under 1%.
    breakdown = boltzmann_breakdown(["t", "c"], [-100.0, -99.98])
    assert breakdown == [("t", pytest.approx(100.0, abs=1e-6))]


def test_boltzmann_breakdown_empty_input_returns_empty():
    assert boltzmann_breakdown([], []) == []


def _chain(n_res, disulfide=None):
    """Extended chain of *n_res* residues, optionally with an explicit S-S
    between the Cys side chains of two of them."""
    symbols, positions, bonds = [], [], []

    def add(symbol, point):
        symbols.append(symbol)
        positions.append(list(point))
        return len(symbols) - 1

    previous_c, thiols = None, {}
    for r in range(n_res):
        x = 3.6 * r
        nitrogen = add("N", [x, 0.0, 0.0])
        alpha = add("C", [x + 1.45, 0.0, 0.0])
        carbon = add("C", [x + 2.2, 1.2, 0.0])
        oxygen = add("O", [x + 1.8, 2.3, 0.0])
        bonds += [(carbon, oxygen, 2), (nitrogen, alpha, 1), (alpha, carbon, 1)]
        if previous_c is not None:
            bonds.append((previous_c, nitrogen, 1))
        previous_c = carbon
        if disulfide and r in disulfide:
            beta = add("C", [x + 1.9, -1.3, 0.3])
            sulfur = add("S", [x + 1.4, -2.6, 1.4])
            bonds += [(alpha, beta, 1), (beta, sulfur, 1)]
            thiols[r] = sulfur
    if disulfide:
        bonds.append((thiols[disulfide[0]], thiols[disulfide[1]], 1))
    return _mol(symbols, positions, bonds)


def test_a_disulfide_loop_currently_counts_as_a_macrocycle():
    """OPEN QUESTION, pinned here because no demo file has a cysteine.

    A disulfide closes a ring like any other bond, so a Cys-Cys loop of 12+
    atoms puts the molecule on the macrocycle path and the amides OUTSIDE
    the loop stop being reported. For oxytocin or octreotide that is right.
    For anything protein-sized it is not -- a chemist calls a disulfide-
    bonded protein linear. Whichever way this should go, it must be a
    decision rather than a side effect, so the current behaviour is
    asserted rather than left invisible."""
    assert classify_cis_trans(_chain(6)) == "ttttt"
    assert macrocycle_size(_chain(6)) is None

    looped = _chain(6, disulfide=(1, 4))
    assert macrocycle_size(looped) == 14
    assert classify_cis_trans(looped) == "ttt"     # the outer two are dropped
