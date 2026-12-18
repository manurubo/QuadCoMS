"""Molecule featurization: SMILES -> attributed graph (31 atom / 18 bond / 21 molecule features) + Morgan FP.

The graph keeps explicit hydrogens as nodes. Numerical details (node order, cycle
handling, 2D-distance normalization) follow the code used to train the published model.
"""

from __future__ import annotations

import sys
from typing import Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from torch_geometric.data import Batch, Data

RDLogger.DisableLog("rdApp.*")

ELEMENTS = ["B", "N", "C", "O", "F", "P", "S", "Cl", "Br", "I", "Ca", "K", "Na", "Mg", "H"]
CYCLE_MAX = 14
MAX_ATOMS = 150  # max graph nodes (hydrogens included); also the grid used to normalize 2D distances
MIN_ATOMS = 5
NODE_DIM = 31
EDGE_DIM = 18
GRAPH_DIM = 21
FP_BITS = 2048
FP_RADIUS = 3


def mol_to_graph(mol: Chem.Mol) -> Optional[nx.MultiGraph]:
    """Kekulized molecule -> MultiGraph; implicit H become nodes; bond order = edge multiplicity."""
    Chem.rdmolops.Kekulize(mol)
    if any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        return None
    G = nx.MultiGraph(directed=False)
    atom_count = {"H": 0}
    mol2graph = {}
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        atom_count[symbol] = atom_count.get(symbol, 0) + 1
        label = "%s_%d" % (symbol, atom_count[symbol])
        mol2graph[atom.GetIdx()] = label
        G.add_node(label, label=symbol, atomic_num=atom.GetAtomicNum(), formal_charge=atom.GetFormalCharge())
        for _ in range(atom.GetNumImplicitHs()):
            atom_count["H"] += 1
            label_h = "H_%d" % atom_count["H"]
            G.add_node(label_h, label="H", atomic_num=1, formal_charge=atom.GetFormalCharge())
            G.add_edge(label, label_h)
    orders = {"SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3}
    for bond in mol.GetBonds():
        nbond = orders.get(str(bond.GetBondType()))
        if nbond is None:
            print(bond.GetBondType(), file=sys.stderr)
            raise ValueError(f"Unsupported bond type {bond.GetBondType()}")
        for _ in range(nbond):
            G.add_edge(mol2graph[bond.GetBeginAtomIdx()], mol2graph[bond.GetEndAtomIdx()])
    return G


def smiles_to_graph(smiles: str) -> Optional[nx.MultiGraph]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.RemoveAllHs(mol)
    if mol is None:
        return None
    return mol_to_graph(mol)


def graph_to_mol(graph: nx.MultiGraph, keep_hydrogens: bool = False) -> Chem.Mol:
    """Inverse of ``mol_to_graph`` (unsanitized; hydrogens removed unless ``keep_hydrogens``)."""
    mw = Chem.RWMol(Chem.MolFromSmiles(""))
    index = {}
    for n, d in graph.nodes(data=True):
        atom = Chem.Atom(d["label"])
        atom.SetFormalCharge(d["formal_charge"])
        index[n] = mw.AddAtom(atom)
    for a, b, _ in graph.edges(data=True):
        try:
            mw.AddBond(index[a], index[b], Chem.BondType.SINGLE)
        except RuntimeError:  # bond exists: raise its order
            bond = mw.GetBondBetweenAtoms(index[a], index[b])
            if bond.GetBondType() == Chem.BondType.SINGLE:
                bond.SetBondType(Chem.BondType.DOUBLE)
            elif bond.GetBondType() == Chem.BondType.DOUBLE:
                bond.SetBondType(Chem.BondType.TRIPLE)
            else:
                raise ValueError("Quadruple bonds not allowed")
    mol = mw.GetMol()
    if keep_hydrogens:
        return mol
    try:
        return Chem.RemoveHs(mol)
    except Exception as e:
        print(f"Error in graph_to_mol: {e}")
        return mol


def is_valid_graph(graph: Optional[nx.MultiGraph], min_atoms: int = MIN_ATOMS, max_atoms: int = MAX_ATOMS) -> bool:
    """Training/evaluation filter: connected molecules with min_atoms..max_atoms nodes (H included)."""
    return (
        graph is not None
        and min_atoms <= graph.number_of_nodes() <= max_atoms
        and nx.number_connected_components(graph) == 1
    )


def molecule_and_atom_features(graph: nx.MultiGraph) -> Tuple[torch.Tensor, torch.Tensor]:
    """21-d whole-molecule feature and [num_nodes, 31] atom features."""
    gsingle = nx.Graph(graph)
    cycles = [c for c in nx.cycle_basis(gsingle) if len(c) > 2]

    # Molecule: ring-size distribution (13), planar, connected, bridge fractions (2), bond multiplicities (4)
    features = [0] * (CYCLE_MAX - 1)
    for cycle in cycles:
        try:
            features[len(cycle) - 2] += 1
        except IndexError:
            features[0] += 1
    total = sum(features)
    if total > 0:
        features = [c / total for c in features]
    features.append(int(nx.is_planar(graph)))
    features.append(1 if nx.number_connected_components(graph) == 1 else 0)
    features.append(len(list(nx.bridges(graph))) / graph.number_of_edges())
    features.append(len(list(nx.bridges(gsingle))) / gsingle.number_of_edges())
    multiedges = [0] * 4
    norm = 2 * graph.number_of_edges()
    for n1 in graph.nodes():
        for n2 in graph.nodes():
            num = min(graph.number_of_edges(n1, n2), 4)
            if num > 0:
                multiedges[num - 1] += num / norm
    features += multiedges
    graph_features = torch.Tensor(features)

    # Atoms: element one-hot (15), ring-size membership (13), heavy/H neighbour fractions (2), bridge fraction (1)
    bridge_count = {node: 0 for node in graph.nodes()}
    for u, v in nx.bridges(graph):
        bridge_count[u] += 1
        bridge_count[v] += 1
    rows = []
    for node in graph.nodes():
        emb = [0] * len(ELEMENTS)
        element = node.split("_")[0]
        if element in ELEMENTS:
            emb[ELEMENTS.index(element)] = 1
        in_cycle = [0] * (CYCLE_MAX - 1)
        for cycle in cycles:
            if node in cycle:
                size = len(cycle)
                if 2 < size <= CYCLE_MAX:
                    in_cycle[size - 3] += 1
                else:
                    in_cycle[CYCLE_MAX - 2] += 1
        total = sum(in_cycle)
        if total > 0:
            in_cycle = [c / total for c in in_cycle]
        emb += in_cycle
        degree = len(list(gsingle.neighbors(node)))
        neighbours = [0, 0]
        for ne in gsingle.neighbors(node):
            neighbours[1 if ne.startswith("H_") else 0] += 1 / degree
        emb += neighbours
        emb.append(bridge_count[node] / degree if degree > 0 else 0)
        rows.append(emb)
    return graph_features, torch.Tensor(np.array(rows))


def _edge_cycle_sizes(graph: nx.MultiGraph) -> dict:
    """Map each directed edge to the sizes of the basis cycles it belongs to (sizes capped at CYCLE_MAX)."""
    edge_to_sizes = {}
    for cycle in nx.cycle_basis(nx.Graph(graph)):
        size = len(cycle)
        if size > 2:
            size = min(size, CYCLE_MAX)
            for j in range(size):
                edge = (cycle[j], cycle[(j + 1) % size])
                for e in (edge, (edge[1], edge[0])):
                    edge_to_sizes.setdefault(e, []).append(size)
    return edge_to_sizes


def bond_features(graph: nx.MultiGraph) -> Tuple[torch.Tensor, torch.Tensor]:
    """Directed edge index [2, 2E] and 16-d bond features: order one-hot (3), ring sizes 3..14 (12), bridge (1)."""
    nodes = list(graph.nodes())
    node_index = {n: i for i, n in enumerate(nodes)}
    edge_to_sizes = _edge_cycle_sizes(graph)
    bridges = set(nx.bridges(graph))
    edges, attrs = [], []
    for n1, n2 in graph.edges():
        i, j = node_index[n1], node_index[n2]
        if (i, j) in edges or (j, i) in edges:
            continue
        order = graph.number_of_edges(n1, n2) - 1
        sizes = edge_to_sizes.get((n1, n2), []) + edge_to_sizes.get((n2, n1), [])
        ring = [sizes.count(k) / 2 if k in sizes else 0 for k in range(3, CYCLE_MAX + 1)]
        total = sum(ring)
        if total > 0:
            ring = [c / total for c in ring]
        is_bridge = 1 if (n1, n2) in bridges or (n2, n1) in bridges else 0
        attr = [1 if k == order else 0 for k in range(3)] + ring + [is_bridge]
        edges += [(i, j), (j, i)]
        attrs += [attr, attr]
    return torch.LongTensor(edges).transpose(1, 0), torch.Tensor(attrs)


def normalized_2d_distances(graph: nx.MultiGraph) -> np.ndarray:
    """Pairwise 2D-depiction distances, z-scored over a MAX_ATOMS x MAX_ATOMS zero-padded grid."""
    mol = graph_to_mol(graph, keep_hydrogens=True)
    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    n = graph.number_of_nodes()
    pos = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(n)])
    grid = np.zeros((MAX_ATOMS, MAX_ATOMS))
    grid[:n, :n] = np.sqrt(((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1))
    std = np.std(grid)
    return (grid - np.mean(grid)) / std if std != 0 else grid


def morgan_fingerprint(graph: nx.MultiGraph) -> torch.Tensor:
    mol = graph_to_mol(graph, keep_hydrogens=False)
    return torch.Tensor(list(AllChem.GetMorganFingerprintAsBitVect(mol, radius=FP_RADIUS, nBits=FP_BITS)))


def featurize_graph_only(graph: nx.MultiGraph) -> Data:
    """One molecule -> PyG ``Data`` with x / edge_index / edge_attr / xA (without Morgan fingerprint)."""
    xA, x = molecule_and_atom_features(graph)
    edge_index, edge_attr = bond_features(graph)
    dist = torch.Tensor(normalized_2d_distances(graph))
    bond_length = dist[edge_index[0], edge_index[1]].unsqueeze(1)
    pad = torch.zeros(edge_attr.shape[0], EDGE_DIM - edge_attr.shape[1] - 1)  # 16 + length + 1 zero column
    edge_attr = torch.cat([edge_attr, bond_length, pad], dim=1)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, xA=xA)


def featurize_graph(graph: nx.MultiGraph) -> Tuple[Data, torch.Tensor]:
    """One molecule -> (PyG ``Data`` with x / edge_index / edge_attr / xA, Morgan fingerprint)."""
    return featurize_graph_only(graph), morgan_fingerprint(graph)


def featurize_smiles_graph_arrays(smiles: str):
    """SMILES -> (x, edge_index, edge_attr, xA) NumPy arrays, or None if invalid / > MAX_ATOMS.

    Returns plain NumPy arrays so multiprocessing workers do not open per-tensor shared-memory mmaps.
    """
    try:
        graph = smiles_to_graph(smiles)
        if graph is None or graph.number_of_nodes() > MAX_ATOMS or graph.number_of_edges() == 0:
            return None
        data = featurize_graph_only(graph)
        return (
            data.x.numpy(),
            data.edge_index.numpy(),
            data.edge_attr.numpy(),
            data.xA.numpy(),
        )
    except Exception:
        return None


def featurize_batch(graphs: Sequence[nx.MultiGraph]) -> Tuple[Batch, torch.Tensor]:
    data, fps = zip(*(featurize_graph(g) for g in graphs))
    return Batch.from_data_list(list(data)), torch.stack(fps, dim=0)
