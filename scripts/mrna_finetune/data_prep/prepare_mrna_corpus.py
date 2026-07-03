"""Build a region-tagged mRNA training corpus (JSONL) for Evo 2 continued pretraining.

Reads a GENCODE-style GTF annotation plus its genome FASTA, reconstructs the
spliced mRNA sequence for each transcript (5'UTR / CDS / 3'UTR, joined across
exons and reverse-complemented on the minus strand), and emits region-tagged
sequences. The tags mirror the phylogenetic-tag convention Evo 2 already uses
at pretraining time (see notebooks/generation/generation_notebook.ipynb), so
the model can learn region-aware statistics instead of treating UTRs and CDS
as undifferentiated sequence.

Output is one JSON object per line: {"text": ..., "transcript_id": ...}.
Tokenize the result with Savanna's tools/preprocess_data.py
(--tokenizer-type CharLevelTokenizer) before training.

Usage:
    python prepare_mrna_corpus.py \\
        --gtf gencode.v44.annotation.gtf \\
        --genome-fasta GRCh38.primary_assembly.genome.fa \\
        --species-tag human \\
        --out mrna_corpus.jsonl
"""
import argparse
import json
from collections import defaultdict

from Bio import SeqIO

REGION_TAGS = {
    "five_prime_utr": "|5UTR|",
    "CDS": "|CDS|",
    "three_prime_utr": "|3UTR|",
}


def parse_gtf(gtf_path):
    """Group UTR/CDS features by transcript_id from a GENCODE/Ensembl-style GTF."""
    transcripts = defaultdict(list)
    with open(gtf_path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            seqid, _, feature, start, end, _, strand, _, attrs = fields
            if feature not in REGION_TAGS:
                continue
            transcript_id = None
            for attr in attrs.split(";"):
                attr = attr.strip()
                if attr.startswith("transcript_id"):
                    transcript_id = attr.split(" ", 1)[1].strip('"')
                    break
            if transcript_id is None:
                continue
            transcripts[transcript_id].append({
                "seqid": seqid,
                "feature": feature,
                "start": int(start),
                "end": int(end),
                "strand": strand,
            })
    return transcripts


def build_sequence(features, genome):
    """Concatenate a transcript's UTR/CDS features in transcript order, tagging each region."""
    strand = features[0]["strand"]
    ordered = sorted(features, key=lambda f: f["start"], reverse=(strand == "-"))

    parts = []
    for feat in ordered:
        chrom_seq = genome[feat["seqid"]].seq
        segment = chrom_seq[feat["start"] - 1:feat["end"]]
        if strand == "-":
            segment = segment.reverse_complement()
        parts.append(f'{REGION_TAGS[feat["feature"]]}{str(segment).upper()}')
    return "".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gtf", required=True, help="GENCODE/Ensembl-style GTF with five_prime_utr/CDS/three_prime_utr features")
    parser.add_argument("--genome-fasta", required=True, help="Reference genome FASTA the GTF coordinates are relative to")
    parser.add_argument("--species-tag", default=None, help='Prepended as "|species|", mirrors Evo 2 phylogenetic tags')
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-length", type=int, default=50, help="Skip transcripts shorter than this after tagging")
    args = parser.parse_args()

    print(f"Indexing genome FASTA: {args.genome_fasta}")
    genome = SeqIO.index(args.genome_fasta, "fasta")

    print(f"Parsing GTF: {args.gtf}")
    transcripts = parse_gtf(args.gtf)

    written = 0
    with open(args.out, "w") as out_fh:
        for transcript_id, features in transcripts.items():
            if not any(f["feature"] == "CDS" for f in features):
                continue  # skip transcripts with no annotated coding sequence
            sequence = build_sequence(features, genome)
            if len(sequence) < args.min_length:
                continue
            if args.species_tag:
                sequence = f"|{args.species_tag}|{sequence}"
            out_fh.write(json.dumps({"text": sequence, "transcript_id": transcript_id}) + "\n")
            written += 1

    print(f"Wrote {written} tagged transcripts to {args.out}")
    print("Next: tokenize with Savanna's tools/preprocess_data.py "
          "(--tokenizer-type CharLevelTokenizer) to produce .bin/.idx shards.")


if __name__ == "__main__":
    main()
