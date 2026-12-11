"""Train and evaluate the main CAREMed model."""

import argparse
import csv
import math
from pathlib import Path
from time import perf_counter

import dill
import numpy as np
import torch
from torch.nn import functional as F
from torch.optim import Adam

from model import CAREMed, MolecularGraphNeuralNetwork_record
from preprocessing.prepare_graphs import prepare_graphs, split_patients
from util import (
    VisitBatches,
    build_molecule_inputs,
    ddi_rate_score,
    load_adjacency,
    medication_context,
    recommendation_metrics,
)


def load_pickle(path):
    with path.open("rb") as file:
        return dill.load(file)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mimic", "--MIMIC", type=int, choices=(3, 4), default=3)
    parser.add_argument("--data-dir", "--datadir", type=Path, help="Processed data directory")
    parser.add_argument("--output-dir", type=Path, help="Directory for metrics and checkpoints")
    parser.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device such as cuda:0")
    parser.add_argument("--epochs", "--epoch", type=int, default=50)
    parser.add_argument("--early-stop", type=int, default=30)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--ffn-multiple", type=int, default=4)
    parser.add_argument("--target-ddi", type=float, default=0.07)
    parser.add_argument("--kp", type=float, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=1029)
    parser.add_argument("--test", "--Test", action="store_true", help="Evaluate a trained checkpoint")
    parser.add_argument("--checkpoint", "--resume_path", type=Path, help="Checkpoint to test or resume")
    args = parser.parse_args()
    if args.epochs < 1 or args.dim < 1 or args.ffn_multiple < 1 or args.target_ddi <= 0:
        parser.error("--epochs, --dim, --ffn-multiple, and --target-ddi must be positive")
    if args.data_dir is None:
        args.data_dir = Path("data") / "processed" / f"mimic{args.mimic}"
    if args.output_dir is None:
        args.output_dir = Path("outputs") / f"mimic{args.mimic}"
    return args


@torch.no_grad()
def evaluate(model, data, ddi, device):
    model.eval()
    targets, scores = [], []
    for roles, lengths, target, _ in data.batches(64, device):
        logits, _ = model(roles, lengths)
        targets.append(target.cpu().numpy().astype(bool))
        scores.append(logits.sigmoid().cpu().numpy())
    target = np.concatenate(targets)
    scores = np.concatenate(scores)
    predicted = scores >= 0.5
    metrics = recommendation_metrics(target, predicted, scores)
    return dict(ddi_rate=ddi_rate_score(predicted, ddi), **metrics)


def train_epoch(model, data, ddi, optimizer, args, device):
    model.train()
    for roles, lengths, target, margins in data.batches(16, device):
        logits, ddi_loss = model(roles, lengths)
        probabilities = logits.sigmoid()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        margin = F.multilabel_margin_loss(probabilities, margins)
        loss = 0.95 * bce + 0.05 * margin
        current_ddi = ddi_rate_score(probabilities.detach().cpu().numpy() >= 0.5, ddi)
        if current_ddi > args.target_ddi:
            beta = math.exp(min(0.0, args.kp * (1 - current_ddi / args.target_ddi)))
            loss = beta * loss + (1 - beta) * ddi_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def main():
    args = parse_args()
    if args.device == "auto":
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Install a CUDA-enabled PyTorch build or use --device cpu.")

    best_checkpoint = args.output_dir / "best.model"
    checkpoint_path = args.checkpoint or (best_checkpoint if args.test else None)
    if checkpoint_path is not None and not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")
    filenames = ("records_final.pkl", "voc_final.pkl", "ddi_A_final.pkl", "ndc2SMILES.pkl")
    paths = [args.data_dir / filename for filename in filenames]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise SystemExit("Run preprocessing/prepare_records.py first. Missing files:\n  " + "\n  ".join(missing))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    records, vocab, ddi, molecules = map(load_pickle, paths)
    train_patients, test_patients, valid_patients = split_patients(records)
    sizes = tuple(len(vocab[f"{view}_voc"].idx2word) for view in ("diag", "pro", "med"))
    medication_count = sizes[2]
    ddi = np.asarray(ddi, dtype=np.float32)
    if ddi.shape != (medication_count, medication_count):
        raise SystemExit("The DDI matrix shape does not match the medication vocabulary.")

    print(f"MIMIC-{args.mimic} | device={device} | vocabularies={sizes}", flush=True)
    role_dir = args.output_dir / "roles"
    print(f"Building co-occurrence graphs and visit roles in {role_dir}", flush=True)
    prepare_graphs(records, vocab, role_dir, mimic=args.mimic)
    codes = [vocab["med_voc"].idx2word[index] for index in range(medication_count)]
    atom_count, fingerprints, edges, projection = build_molecule_inputs(molecules, codes)
    encoder = MolecularGraphNeuralNetwork_record(atom_count, args.dim * 3, fingerprints, edges, projection)
    med_to_diag, med_to_proc = medication_context(train_patients, sizes)
    model = CAREMed(
        encoder, sizes, args.dim, torch.from_numpy(ddi),
        load_adjacency(role_dir / "code_m-m_adj.npz"), med_to_diag, med_to_proc, args.ffn_multiple,
    ).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    begin_epoch, best_epoch, best_ja = 0, -1, float("-inf")
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        begin_epoch = checkpoint["epoch"] + 1
        best_epoch = checkpoint["epoch"]
        best_ja = checkpoint.get("best_ja", best_ja)
        if not args.test:
            optimizer.load_state_dict(checkpoint["optimizer"])

    if args.test:
        test = VisitBatches(test_patients, role_dir / "test", medication_count)
        metrics = evaluate(model, test, ddi, device)
        print("Test | " + " | ".join(f"{name}={value:.4f}" for name, value in metrics.items()))
        return

    training = VisitBatches(train_patients, role_dir / "train", medication_count)
    validation = VisitBatches(valid_patients, role_dir / "valid", medication_count)
    metrics_path = args.output_dir / "metrics.csv"
    append = checkpoint_path is not None and metrics_path.is_file()
    with metrics_path.open("a" if append else "w", encoding="utf-8", newline="") as file:
        columns = ("epoch", "ddi_rate", "ja", "prauc", "avg_p", "avg_r", "avg_f1", "med", "train_time", "validation_time")
        writer = csv.DictWriter(file, fieldnames=columns)
        if not append:
            writer.writeheader()
        for epoch in range(begin_epoch, args.epochs):
            start = perf_counter()
            train_epoch(model, training, ddi, optimizer, args, device)
            validation_start = perf_counter()
            metrics = evaluate(model, validation, ddi, device)
            writer.writerow(dict(epoch=epoch + 1, **metrics, train_time=validation_start - start,
                                 validation_time=perf_counter() - validation_start))
            file.flush()
            print(f"Epoch {epoch + 1} | " + " | ".join(f"{name}={value:.4f}" for name, value in metrics.items()), flush=True)
            if metrics["ja"] > best_ja:
                best_epoch, best_ja = epoch, float(metrics["ja"])
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "epoch": epoch, "best_ja": best_ja}, best_checkpoint)
            if epoch >= 49 and epoch - best_epoch > args.early_stop:
                break


if __name__ == "__main__":
    main()
