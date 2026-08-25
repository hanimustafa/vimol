import os

import numpy as np
import pytest

from vimol.cistrans import boltzmann_breakdown, classify_cis_trans, parse_energy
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


def test_trpcage_demo_is_essentially_all_trans():
    text = open(os.path.join(_DATA, "trpcage.xyz")).read()
    molecule = xyz.parse(text)[0]
    result = classify_cis_trans(molecule)
    assert result is not None
    assert "/" not in result           # one continuous chain
    assert set(result) == {"t"}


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
