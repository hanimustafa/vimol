"""Fast, stateless atom-selection helpers."""
from __future__ import annotations

import numpy as np

from typing import List, Optional, Tuple

from .molecule import Molecule
from .bonds import perceive_bonds


_PEPTIDE_BACKBONE = frozenset(("N", "CA", "C"))
# Long enough to tolerate ordinary carboxylate C--O distances, but shorter
# than a C--OH single bond (about 1.43 A). This matters for hydrogen-free
# threonine/serine: their terminal O must not make Cbeta look carbonyl-like.
_CARBONYL_CO_MAX2 = 1.36 ** 2


def heavy_atoms(molecule: Molecule) -> np.ndarray:
    """Return every non-hydrogen atom in file order."""
    return np.fromiter(
        (i for i, symbol in enumerate(molecule.symbols)
         if symbol.strip().upper() != "H"),
        dtype=np.int64,
    )


def bridge_edges(adjacency) -> set:
    """Every edge whose removal would disconnect the graph (Tarjan lowlink).

    ``adjacency[i]`` is any iterable of *i*'s neighbours. Edges come back
    normalized to ``(low, high)``. The bridge set is a property of the graph
    alone, so it does not depend on the file's atom order -- which is what
    makes the ring systems built from it well-defined.

    Iterative on purpose: the recursive form is shorter but blows the
    interpreter's stack on a few-thousand-atom protein, and the selection
    presets run on proteins.
    """
    n = len(adjacency)
    discovered = [-1] * n
    low = [0] * n
    bridges = set()
    clock = 0
    for root in range(n):
        if discovered[root] != -1:
            continue
        discovered[root] = low[root] = clock
        clock += 1
        stack = [(root, -1, iter(adjacency[root]))]
        while stack:
            atom, parent, pending = stack[-1]
            for other in pending:
                if other == parent:
                    continue        # the edge we arrived by, not a back edge
                if discovered[other] == -1:
                    discovered[other] = low[other] = clock
                    clock += 1
                    stack.append((other, atom, iter(adjacency[other])))
                    break           # descend; this iterator resumes later
                low[atom] = min(low[atom], discovered[other])
            else:
                stack.pop()
                if stack:
                    up = stack[-1][0]
                    low[up] = min(low[up], low[atom])
                    # Nothing under `atom` reaches `up` or higher, so the
                    # only way back out is the edge itself.
                    if low[atom] > discovered[up]:
                        bridges.add((min(up, atom), max(up, atom)))
    return bridges


def ring_systems(adjacency) -> List[Tuple[int, ...]]:
    """Fused ring systems in ``adjacency``, each a sorted tuple of atoms.

    An edge lies on a cycle exactly when it is NOT a bridge, so deleting
    the bridges leaves the cyclic part and nothing else; each surviving
    connected component is one fused ring system. Anything smaller than a
    three-membered cycle is dropped, which also discards the isolated atoms
    that bridge deletion leaves behind (every hydrogen among them).

    This replaced a 2-core peel, which was wrong for a reason worth
    recording: an atom survives the 2-core when it merely has two
    neighbours, not when it lies on a cycle. A plain chain joining two
    rings is degree-2 all the way along, so peeling kept it, and the
    "largest ring system" of a macrocycle with a pendant phenyl came back
    as both rings PLUS the chain between them.
    """
    bridges = bridge_edges(adjacency)
    n = len(adjacency)
    seen = [False] * n
    systems = []
    for root in range(n):
        if seen[root]:
            continue
        seen[root] = True
        component = [root]
        stack = [root]
        while stack:
            atom = stack.pop()
            for other in adjacency[atom]:
                if seen[other] or (min(atom, other), max(atom, other)) in bridges:
                    continue
                seen[other] = True
                component.append(other)
                stack.append(other)
        if len(component) >= 3:
            systems.append(tuple(sorted(component)))
    return systems


def heavy_adjacency(molecule: Molecule) -> List[set]:
    """Neighbour sets over heavy atoms only, hydrogens dropped.

    Explicit bonds are preferred; unnamed formats fall back to the same
    spatially hashed bond perception used by the viewer.
    """
    n = molecule.n_atoms
    bonds = molecule.bonds or perceive_bonds(molecule)
    adjacency = [set() for _ in range(n)]
    symbols = molecule.symbols
    for i, j, _order in bonds:
        if not (0 <= i < n and 0 <= j < n) or i == j:
            continue
        if (symbols[i].strip().upper() == "H"
                or symbols[j].strip().upper() == "H"):
            continue
        adjacency[i].add(j)
        adjacency[j].add(i)
    return adjacency


def largest_ring_system(molecule: Molecule) -> np.ndarray:
    """Return the largest fused ring system in the heavy-atom bond graph.

    Fused systems (naphthalene, steroids, porphyrins) stay whole, because
    the bonds they share are on cycles and so are never bridges -- which is
    what a rigid-core RMSD subset wants. Systems merely joined by a chain
    or a single bond (biphenyl, a macrocycle with a pendant aryl) are
    separate, and only the larger one comes back. See :func:`ring_systems`.
    """
    if molecule.n_atoms < 3:
        return np.empty(0, dtype=np.int64)
    systems = ring_systems(heavy_adjacency(molecule))
    if not systems:
        return np.empty(0, dtype=np.int64)
    # Stable tie-break: the earliest system in atom/file order wins.
    chosen = min(systems, key=lambda system: (-len(system), system))
    return np.asarray(chosen, dtype=np.int64)


def peptide_motifs(molecule: Molecule) -> List[List[Tuple[int, int, int, Optional[int]]]]:
    """Runs of ``(N, Cα, C, O)`` motifs, in chain order, from geometry alone.

    This is what lets a format with no atom names -- an xyz file -- still be
    read as a protein: the motif is recognized from elements and connectivity,
    and the runs are linked through the real peptide bonds. ``O`` is the
    carbonyl oxygen, or None where the file has none (a chain's last residue
    written without its terminal oxygens).

    Shared by the selection presets and by ``residues.infer_residues``, which
    hangs side chains off the Cα of each motif. Returned as runs rather than a
    flat list because both callers need to know where one chain stops: a
    ribbon must not leap a chain break, and neither must residue numbering.
    """
    return _peptide_motifs(molecule)[0]


def _topology_backbone(molecule: Molecule, include_beta_carbon: bool) -> np.ndarray:
    """Infer N-Cα-C(-O) motifs from elements and connectivity in O(N+E)."""
    runs, neighbors, symbols, _carbonyls = _peptide_motifs(molecule)
    selected = set()
    for run in runs:
        for nitrogen, alpha, carbonyl, _oxygen in run:
            # Backbone here deliberately means the peptide path. Carbonyl O is
            # a branch off that path and must not participate in an RMSD
            # subset.
            selected.update((nitrogen, alpha, carbonyl))
            if include_beta_carbon:
                sidechain = [j for j in neighbors[alpha]
                             if symbols[j] == "C" and j != carbonyl]
                if sidechain:
                    beta = min(
                        sidechain,
                        key=lambda j: float(np.dot(
                            molecule.positions[j] - molecule.positions[alpha],
                            molecule.positions[j] - molecule.positions[alpha])))
                    selected.add(beta)
    return np.asarray(sorted(selected), dtype=np.int64)


def _peptide_motifs(molecule: Molecule):
    """(runs, neighbors, symbols) -- the shared half of both callers' work."""
    n = molecule.n_atoms
    if n < 4:
        return [], [], molecule.symbols, {}
    bonds = molecule.bonds or perceive_bonds(molecule)
    neighbors = [[] for _ in range(n)]
    bond_orders = {}
    for i, j, order in bonds:
        neighbors[i].append(j)
        neighbors[j].append(i)
        bond_orders[(min(i, j), max(i, j))] = order
    symbols = molecule.symbols

    def heavy_degree(i: int) -> int:
        return sum(symbols[j] != "H" for j in neighbors[i])

    def carbonyl_oxygens(carbon: int):
        out = []
        for oxygen in neighbors[carbon]:
            if symbols[oxygen] != "O" or heavy_degree(oxygen) != 1:
                continue
            order = bond_orders.get((min(carbon, oxygen), max(carbon, oxygen)), 1)
            delta = molecule.positions[oxygen] - molecule.positions[carbon]
            if order >= 2 or float(np.dot(delta, delta)) <= _CARBONYL_CO_MAX2:
                out.append(oxygen)
        return out

    motifs = []
    # Every carbonyl carbon in the molecule, collected on the way past at no
    # extra cost. Callers that need to recognize an amide (cistrans, for a
    # ring's side-chain lactam) must use THIS rule rather than rolling their
    # own: "terminal oxygen" alone also matches a hydroxyl, which is the
    # hydrogen-free threonine trap carbonyl_oxygens exists to avoid.
    carbonyls = {}
    for carbonyl, symbol in enumerate(symbols):
        if symbol != "C":
            continue
        oxygens = carbonyl_oxygens(carbonyl)
        if not oxygens:
            continue
        carbonyls[carbonyl] = oxygens
        # The Cα is the carbonyl carbon's carbon neighbor that itself touches
        # nitrogen. This tiny condition rejects common side-chain amides:
        # their adjacent CB/CD carbon is not N-bound.
        alpha_candidates = [j for j in neighbors[carbonyl]
                            if symbols[j] == "C"
                            and any(symbols[k] == "N" for k in neighbors[j])]
        if not alpha_candidates:
            continue
        # Bond perception can occasionally add a longer C(carbonyl)-Cβ edge.
        # The true Cα is the closest legal candidate; selecting every legal
        # candidate is what made the Backbone preset leak into Cβ.
        alpha = min(
            alpha_candidates,
            key=lambda j: float(np.dot(molecule.positions[j] - molecule.positions[carbonyl],
                                      molecule.positions[j] - molecule.positions[carbonyl])))
        nitrogens = [j for j in neighbors[alpha] if symbols[j] == "N"]
        if nitrogens:
            nitrogen = min(
                nitrogens,
                key=lambda j: float(np.dot(molecule.positions[j] - molecule.positions[alpha],
                                          molecule.positions[j] - molecule.positions[alpha])))
            motifs.append((nitrogen, alpha, carbonyl))

    # A real peptide is a continuous ...C(=O)-N-CA-C(=O)-N... walk. Local
    # N-CA-C=O lookalikes can occur in caps and side chains; when a chain is
    # present, retain only motifs participating in at least one peptide bond.
    # A lone motif is still useful for a single amino-acid file.
    linked = set()
    motif_by_nitrogen = {}
    for i, (nitrogen, _alpha, _carbonyl) in enumerate(motifs):
        motif_by_nitrogen.setdefault(nitrogen, []).append(i)
    for i, (_nitrogen, _alpha, carbonyl) in enumerate(motifs):
        for neighbor in neighbors[carbonyl]:
            for j in motif_by_nitrogen.get(neighbor, ()):
                if i != j:
                    linked.update((i, j))
    kept = linked if linked else ({0} if len(motifs) == 1 else set())

    # Walk the peptide bonds into ordered runs: the successor of a motif is the
    # one whose N its carbonyl is bonded to. A motif nobody points at starts a
    # run, which is also how the N-terminus is found.
    successor, predecessor = {}, {}
    for i in kept:
        for neighbor in neighbors[motifs[i][2]]:
            for j in motif_by_nitrogen.get(neighbor, ()):
                if j in kept and j != i:
                    successor[i] = j
                    predecessor[j] = i
    runs, seen = [], set()
    starts = [i for i in sorted(kept) if i not in predecessor]
    for start in starts + [i for i in sorted(kept) if i not in seen]:
        if start in seen:
            continue
        run, at = [], start
        while at is not None and at not in seen:
            seen.add(at)
            nitrogen, alpha, carbonyl = motifs[at]
            oxygens = carbonyl_oxygens(carbonyl)
            run.append((nitrogen, alpha, carbonyl, oxygens[0] if oxygens else None))
            at = successor.get(at)
        if run:
            runs.append(run)
    return runs, neighbors, symbols, carbonyls


def peptide_backbone(molecule: Molecule, include_beta_carbon: bool = False) -> np.ndarray:
    """Return peptide-path ``N``, ``CA``, ``C`` indices, optionally ``CB``.

    PDB ``ATOM`` names are exact and preferred. For unnamed formats, a single
    bond-graph pass recognizes the local ``N-Cα-C(-O)`` motif. An empty result
    means no credible peptide-backbone motif was found.
    """
    names = molecule.atom_names
    if len(names) == molecule.n_atoms:
        allowed = _PEPTIDE_BACKBONE | ({"CB"} if include_beta_carbon else set())
        hetatm = (molecule.atom_is_hetatm
                  if len(molecule.atom_is_hetatm) == molecule.n_atoms
                  else [False] * molecule.n_atoms)
        named = np.fromiter(
            (i for i, (name, is_het) in enumerate(zip(names, hetatm))
             if not is_het and name.strip().upper() in allowed),
            dtype=np.int64,
        )
        if len(named):
            return named
    return _topology_backbone(molecule, include_beta_carbon)


__all__ = ["heavy_atoms", "largest_ring_system", "peptide_backbone",
           "ring_systems", "bridge_edges", "heavy_adjacency",
           "peptide_motifs"]
