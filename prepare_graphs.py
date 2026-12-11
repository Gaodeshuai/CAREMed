"""Build CAREMed co-occurrence graphs and visit-prefix role inputs."""

from itertools import combinations
from pathlib import Path

import numpy as np


def split_patients(records):
    """Keep patient order and the original training, test, validation split."""
    train_end = len(records) * 2 // 3
    test_end = train_end + (len(records) - train_end) // 2
    return records[:train_end], records[train_end:test_end], records[test_end:]


def normalize_adjacency(adjacency):
    row_counts = adjacency.sum(axis=1, keepdims=True)
    return adjacency / np.maximum(row_counts, 1)


def build_adjacency(patients, code_index, vocabulary_size):
    adjacency = np.zeros((vocabulary_size, vocabulary_size), dtype=np.int64)
    for patient in patients:
        for visit in patient:
            for left, right in combinations(visit[code_index], 2):
                adjacency[left, right] += 1
                adjacency[right, left] += 1

    threshold = 0.01
    weak_edge = normalize_adjacency(adjacency) < threshold
    frequent_row = adjacency.sum(axis=1, keepdims=True) > 1 / threshold
    adjacency[weak_edge & frequent_row] = 0
    return adjacency


def visit_features(patient, code_index, adjacency, first_medication_role):
    codes = np.zeros((len(patient), len(adjacency)), dtype=bool)
    medications = code_index == 2
    for visit_index, visit in enumerate(patient[:-1] if medications else patient):
        codes[visit_index + medications, visit[code_index]] = True

    neighbors = np.zeros_like(codes)
    for visit_index, present in enumerate(codes):
        neighbors[visit_index] = np.any(adjacency[present], axis=0) & ~present

    previous_codes = np.zeros_like(codes)
    previous_neighbors = np.zeros_like(neighbors)
    previous_codes[1:] = codes[:-1]
    previous_neighbors[1:] = neighbors[:-1]
    roles = np.stack(
        (codes & previous_codes, codes & previous_neighbors,
         codes & ~(previous_codes | previous_neighbors)),
        axis=-1,
    )
    if medications and first_medication_role == 0 and len(patient) >= 2:
        roles[1, :, 0] = codes[1]
        roles[1, :, 2] = False
    return codes, neighbors, roles


def save_sparse(path, shape, flat_indices, values):
    indices = np.unravel_index(flat_indices, shape)
    np.savez_compressed(path, idx=indices, values=values, shape=shape)


def save_split_roles(path, patients, code_name, code_index, adjacency, first_medication_role):
    """Write sparse arrays in visit-prefix order without padding them in memory."""
    visit_count = sum(map(len, patients))
    max_visits = max(map(len, patients))
    vocabulary_size = len(adjacency)
    neighbor_indices, role_indices = [], []
    row_width = max_visits * vocabulary_size
    sample = 0

    for patient in patients:
        codes, neighbors, roles = visit_features(patient, code_index, adjacency, first_medication_role)
        for prefix_length in range(1, len(patient) + 1):
            row_start = sample * row_width
            neighbor_indices.append(row_start + np.flatnonzero(neighbors[:prefix_length]))
            if code_index == 2 and first_medication_role == 0 and prefix_length == 2:
                # MIMIC-III switches the first historical medications to role 0 only for longer prefixes.
                active_roles = (vocabulary_size + np.flatnonzero(codes[1])) * 3 + 2
            else:
                active_roles = np.flatnonzero(roles[:prefix_length])
            role_indices.append(row_start * 3 + active_roles)
            sample += 1

    shape = (visit_count, max_visits, vocabulary_size)
    neighbor_indices = np.concatenate(neighbor_indices)
    role_indices = np.concatenate(role_indices)
    save_sparse(path / f"neighbors_{code_name}.npz", shape, neighbor_indices,
                np.ones(len(neighbor_indices), dtype=bool))
    save_sparse(path / f"divided_{code_name}.npz", (*shape, 3), role_indices,
                np.ones(len(role_indices), dtype=bool))


def prepare_graphs(records, vocab, output_dir, *, mimic=3):
    """Generate both graph adjacencies and the three patient split role inputs."""
    train, test, valid = split_patients(records)
    if not (train and test and valid) or any(not patient for patient in records):
        raise ValueError("CAREMed requires nonempty patient visits in all three splits.")
    first_medication_role = {3: 0, 4: 2}[mimic]

    output_dir = Path(output_dir)
    splits = (("train", train), ("test", test), ("valid", valid))
    for name, _ in splits:
        (output_dir / name).mkdir(parents=True, exist_ok=True)

    for code_index, (code_name, vocab_name) in enumerate(
        (("d", "diag_voc"), ("p", "pro_voc"), ("m", "med_voc"))
    ):
        vocabulary_size = len(vocab[vocab_name].idx2word)
        adjacency = build_adjacency(train, code_index, vocabulary_size)
        normalized = normalize_adjacency(adjacency)
        flat_indices = np.flatnonzero(normalized)
        save_sparse(output_dir / f"code_{code_name}-{code_name}_adj.npz",
                    normalized.shape, flat_indices, normalized.ravel()[flat_indices])
        for name, patients in splits:
            save_split_roles(output_dir / name, patients, code_name, code_index, adjacency,
                             first_medication_role)
