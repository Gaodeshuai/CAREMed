from collections import defaultdict
from itertools import combinations

import numpy as np
import torch
from rdkit import Chem
from sklearn.metrics import average_precision_score
from torch.nn import functional as F


def build_molecule_inputs(molecules, medication_codes):
    """Build padded atom features and sparse, bidirectional molecular edges."""
    atom_ids = defaultdict(lambda: len(atom_ids))
    groups = []
    for code in medication_codes:
        atoms, bonds = [], []
        molecule_count = 0
        for smiles in sorted(set(molecules.get(code, ()))):
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None or molecule.GetNumAtoms() == 0:
                continue
            molecule = Chem.AddHs(molecule)
            offset = len(atoms)
            for atom in molecule.GetAtoms():
                symbol = atom.GetSymbol()
                key = (symbol, "aromatic") if atom.GetIsAromatic() else symbol
                atoms.append(atom_ids[key])
            for bond in molecule.GetBonds():
                left = offset + bond.GetBeginAtomIdx()
                right = offset + bond.GetEndAtomIdx()
                bonds.extend(((left, right), (right, left)))
            molecule_count += 1
        if not molecule_count:
            raise ValueError(f"No valid SMILES found for ATC code {code}. Check the molecule mapping.")
        groups.append((atoms, bonds, molecule_count))

    atom_count = len(atom_ids)
    width = max(len(atoms) for atoms, _, _ in groups)
    fingerprints = torch.full((len(groups), width), atom_count, dtype=torch.long)
    edges, scales = [], []
    for index, (atoms, bonds, molecule_count) in enumerate(groups):
        fingerprints[index, : len(atoms)] = torch.tensor(atoms, dtype=torch.long)
        offset = index * width
        edges.extend((left + offset, right + offset) for left, right in sorted(bonds))
        scales.append(1 / molecule_count)
    edge_index = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous()
    projection = torch.diag(torch.tensor(scales, dtype=torch.float32))
    return atom_count, fingerprints, edge_index, projection


def medication_context(patients, sizes):
    n_diag, n_proc, n_med = sizes
    med_to_diag = np.zeros((n_med, n_diag))
    med_to_proc = np.zeros((n_med, n_proc))
    counts = np.zeros(n_med)
    for patient in patients:
        for diagnoses, procedures, medications in patient:
            for medication in medications:
                med_to_diag[medication, diagnoses] += 1
                med_to_proc[medication, procedures] += 1
                counts[medication] += 1
    counts = np.maximum(counts[:, None], 1)
    diag = F.normalize(torch.tensor(med_to_diag / counts), p=1, dim=1).float()
    proc = F.normalize(torch.tensor(med_to_proc / counts), p=1, dim=1).float()
    proc = proc / proc.sum(dim=1, keepdim=True).clamp_min(1)
    return diag, proc


def load_adjacency(path):
    with np.load(path) as data:
        adjacency = np.zeros(data["shape"], dtype=np.float32)
        adjacency[tuple(data["idx"])] = data["values"]
    return torch.from_numpy(adjacency)


class RoleArray:
    """Load the sparse visit roles and materialize one batch at a time."""

    def __init__(self, path):
        with np.load(path) as data:
            self.shape = tuple(data["shape"])
            self.indices = data["idx"]

    def batch(self, start, stop, visit_count):
        rows = self.indices[0]
        first, last = rows.searchsorted((start, stop))
        rows, visits, codes, roles = self.indices[:, first:last]
        result = np.zeros((stop - start, visit_count, *self.shape[2:]), dtype=bool)
        result[rows - start, visits, codes, roles] = True
        return torch.from_numpy(result)


class VisitBatches:
    def __init__(self, patients, role_dir, medication_count):
        self.medication_count = medication_count
        self.lengths = [length for patient in patients for length in range(1, len(patient) + 1)]
        self.medications = [visit[2] for patient in patients for visit in patient]
        self.roles = [RoleArray(role_dir / f"divided_{view}.npz") for view in ("d", "p", "m")]

    def batches(self, batch_size, device):
        for start in range(0, len(self.lengths), batch_size):
            stop = min(start + batch_size, len(self.lengths))
            lengths = self.lengths[start:stop]
            roles = [view.batch(start, stop, max(lengths)).to(device) for view in self.roles]
            target = torch.zeros(stop - start, self.medication_count)
            margins = torch.full((stop - start, self.medication_count), -1, dtype=torch.long)
            for row, codes in enumerate(self.medications[start:stop]):
                target[row, codes] = 1
                margins[row, : len(codes)] = torch.tensor(codes, dtype=torch.long)
            yield roles, lengths, target.to(device), margins.to(device)


def ddi_rate_score(choices, adjacency):
    pair_count, interactions = 0, 0
    for row in choices:
        for left, right in combinations(np.flatnonzero(row), 2):
            pair_count += 1
            interactions += adjacency[left, right] == 1 or adjacency[right, left] == 1
    return interactions / pair_count if pair_count else 0.0


def recommendation_metrics(target, prediction, probability):
    intersection = (target & prediction).sum(axis=1)
    union = (target | prediction).sum(axis=1)
    target_count = target.sum(axis=1)
    predicted_count = prediction.sum(axis=1)
    average_precision = np.mean([
        average_precision_score(labels, scores)
        for labels, scores in zip(target, probability)
    ])
    return {
        "ja": (intersection / np.maximum(union, 1)).mean(),
        "prauc": average_precision,
        "avg_p": (intersection / np.maximum(predicted_count, 1)).mean(),
        "avg_r": (intersection / np.maximum(target_count, 1)).mean(),
        "avg_f1": (2 * intersection / np.maximum(target_count + predicted_count, 1)).mean(),
        "med": predicted_count.mean(),
    }
