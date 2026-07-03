"""Format a labeled UTR/mRNA property dataset for training a downstream head.

Takes a CSV of (sequence, numeric label) pairs -- e.g. the Sample et al. 2019
5'UTR mean-ribosome-load MPRA data, a 3'UTR stability dataset, or an mRNA
degradation dataset such as the OpenVaccine set -- and emits train/val/test
splits with Evo 2-style region tags applied, ready for
../train_property_head.py.

Usage:
    python prepare_utr_labels.py --input mrl_utr5_data.csv \\
        --sequence-col utr --label-col mean_ribosome_load \\
        --region 5UTR --out-dir splits/
"""
import argparse
import csv
import random
from pathlib import Path

REGION_TAG = {"5UTR": "|5UTR|", "3UTR": "|3UTR|", "CDS": "|CDS|"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--sequence-col", default="sequence")
    parser.add_argument("--label-col", required=True)
    parser.add_argument("--region", choices=REGION_TAG, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--test-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.input, newline="") as fh:
        rows = list(csv.DictReader(fh))

    random.Random(args.seed).shuffle(rows)
    n_val = int(len(rows) * args.val_frac)
    n_test = int(len(rows) * args.test_frac)
    splits = {
        "val": rows[:n_val],
        "test": rows[n_val:n_val + n_test],
        "train": rows[n_val + n_test:],
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = REGION_TAG[args.region]
    for split_name, split_rows in splits.items():
        out_path = out_dir / f"{split_name}.csv"
        with open(out_path, "w", newline="") as out_fh:
            writer = csv.writer(out_fh)
            writer.writerow(["sequence", "label"])
            for row in split_rows:
                # RNA sequences are commonly stored with U; Evo 2's tokenizer only knows ACGT.
                seq = f"{tag}{row[args.sequence_col].strip().upper().replace('U', 'T')}"
                writer.writerow([seq, row[args.label_col]])
        print(f"{split_name}: {len(split_rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
