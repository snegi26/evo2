"""Train a lightweight property-prediction head on top of frozen Evo 2 embeddings.

Mirrors the approach in notebooks/exon_classifier/exon_classifier.ipynb: Evo 2
weights stay frozen, embeddings are mean-pooled per sequence, and a small
downstream model is trained on top. This is a much cheaper first step than
continued pretraining and a reasonable baseline before deciding whether
domain-adapting the base model (see configs/) is actually needed.

Usage:
    python train_property_head.py --model-name evo2_7b \\
        --layer-name blocks.28.mlp.l3 \\
        --train-csv splits/train.csv --val-csv splits/val.csv
"""
import argparse
import csv

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from evo2 import Evo2


def load_split(path):
    sequences, labels = [], []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            sequences.append(row["sequence"])
            labels.append(float(row["label"]))
    return sequences, np.array(labels)


def embed_sequences(model, sequences, layer_name, device):
    embeddings = []
    for seq in sequences:
        input_ids = torch.tensor(
            model.tokenizer.tokenize(seq), dtype=torch.int
        ).unsqueeze(0).to(device)
        _, layer_embeddings = model(input_ids, return_embeddings=True, layer_names=[layer_name])
        pooled = layer_embeddings[layer_name].float().mean(dim=1).squeeze(0).cpu().numpy()
        embeddings.append(pooled)
    return np.stack(embeddings)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-name", default="evo2_7b")
    parser.add_argument("--layer-name", default="blocks.28.mlp.l3", help="See evo2_model.model.state_dict().keys() for options")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--alpha", type=float, default=1.0, help="Ridge regularization strength")
    args = parser.parse_args()

    print(f"Loading {args.model_name}...")
    model = Evo2(args.model_name)

    train_seqs, train_labels = load_split(args.train_csv)
    val_seqs, val_labels = load_split(args.val_csv)

    print(f"Embedding {len(train_seqs)} train / {len(val_seqs)} val sequences at layer {args.layer_name}...")
    train_embeddings = embed_sequences(model, train_seqs, args.layer_name, args.device)
    val_embeddings = embed_sequences(model, val_seqs, args.layer_name, args.device)

    head = Ridge(alpha=args.alpha)
    head.fit(train_embeddings, train_labels)
    val_pred = head.predict(val_embeddings)

    print(f"Validation R^2: {r2_score(val_labels, val_pred):.3f}")


if __name__ == "__main__":
    main()
