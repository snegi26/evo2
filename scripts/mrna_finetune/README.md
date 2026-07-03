# Fine-tuning Evo 2 for mRNA use cases

Templates and pipeline scripts for adapting Evo 2 to mRNA-specific tasks:
translation efficiency, mRNA stability/degradation, and UTR-aware sequence
design. This directory sketches the approach rather than providing a
turnkey pipeline -- dataset paths, Savanna/BioNemo installs, and GPU
resources are left to the user.

## Approach

1. **Continued pretraining, not from scratch.** Evo 2's tokenizer
   (`CharLevelTokenizer` in `evo2/models.py`) is character-level over ACGT.
   RNA sequences map directly onto it: replace U with T at the token level.
   Start from `evo2_7b_base` and continue autoregressive training on mRNA
   sequence, using [Savanna](https://github.com/Zymrael/savanna) (the
   framework Evo 2 was pretrained with) or NVIDIA BioNemo's
   [Evo 2 fine-tuning tutorial](https://github.com/NVIDIA/bionemo-framework/blob/main/docs/docs/user-guide/examples/bionemo-evo2/fine-tuning-tutorial.ipynb).

2. **Prefer parameter-efficient tuning over full fine-tuning.** mRNA
   corpora are orders of magnitude smaller than the 8.8T-token OpenGenome2
   pretraining set, so full fine-tuning risks catastrophic forgetting of
   general genomic competence. Default to freezing early StripedHyena
   blocks (`configs/evo2-7b-mrna-continued-pretrain.yml`) or LoRA
   (`configs/lora_mrna.yaml`); reserve full fine-tuning for large-scale mRNA
   corpora.

3. **Tag region structure explicitly.** Evo 2 was pretrained with
   phylogenetic tags prepended to sequences (see
   `notebooks/generation/generation_notebook.ipynb`). For mRNA,
   `data_prep/prepare_mrna_corpus.py` applies the same idea: each transcript
   is tagged by region (`|5UTR|`, `|CDS|`, `|3UTR|`) so the model learns
   region-aware statistics instead of undifferentiated sequence.

4. **Add task heads on frozen embeddings before considering full
   fine-tuning.** For non-generative tasks (predicting translation
   efficiency, stability, ribosome load), `train_property_head.py` extracts
   embeddings the same way as `notebooks/exon_classifier/exon_classifier.ipynb`
   and trains a small regressor on top -- much cheaper than end-to-end
   training, and a useful baseline to compare a domain-adapted model
   against.

## Datasets

| Purpose | Example source |
|---|---|
| Base mRNA sequence corpus | GENCODE / RefSeq mRNA annotations (5'UTR, CDS, 3'UTR) |
| UTR regulatory grammar | UTRdb/UTRsite; Sample et al. 2019 5'UTR MPRA; Cao et al. 3'UTR MPRA |
| Translation efficiency | Ribo-seq / ribosome profiling (e.g. GWIPS-viz) |
| mRNA stability/degradation | SLAM-seq stability atlases; OpenVaccine mRNA degradation dataset |
| Splicing signal (pre-mRNA) | GTEx splice junctions, SpliceAI training data |
| Therapeutic/synthetic mRNA | Published codon-optimized / vaccine mRNA sequence sets |
| ncRNA structure (if in scope) | Rfam |

## Pipeline

```bash
# 1. Build a region-tagged mRNA corpus from a GENCODE GTF + genome FASTA
python data_prep/prepare_mrna_corpus.py \
    --gtf gencode.v44.annotation.gtf \
    --genome-fasta GRCh38.primary_assembly.genome.fa \
    --species-tag human \
    --out mrna_corpus.jsonl

# 2. Tokenize with Savanna (outside this repo)
#    python /path/to/savanna/tools/preprocess_data.py \
#        --input mrna_corpus.jsonl --tokenizer-type CharLevelTokenizer \
#        --output-prefix mrna_corpus_tokenized

# 3a. Continued pretraining (full or partial-freeze) with Savanna
#    savanna-train --config configs/evo2-7b-mrna-continued-pretrain.yml

# 3b. Or LoRA fine-tuning with BioNemo
#    bionemo-train --config configs/lora_mrna.yaml

# 4. For task-specific prediction (e.g. translation efficiency), skip
#    continued pretraining and instead train a head on frozen embeddings:
python data_prep/prepare_utr_labels.py --input mrl_utr5_data.csv \
    --sequence-col utr --label-col mean_ribosome_load \
    --region 5UTR --out-dir splits/

python train_property_head.py --model-name evo2_7b \
    --layer-name blocks.28.mlp.l3 \
    --train-csv splits/train.csv --val-csv splits/val.csv
```

## Files

```
scripts/mrna_finetune/
├── README.md
├── data_prep/
│   ├── prepare_mrna_corpus.py   # GTF + genome FASTA -> region-tagged JSONL corpus
│   └── prepare_utr_labels.py    # labeled UTR/MPRA CSV -> train/val/test splits
├── configs/
│   ├── evo2-7b-mrna-continued-pretrain.yml   # Savanna continued-pretraining template
│   └── lora_mrna.yaml                         # BioNemo LoRA template
└── train_property_head.py       # frozen-embedding + regression head baseline
```

## Related documentation

See the main repository [README](../../README.md) for installation and the
[Training and Finetuning](../../README.md#training-and-finetuning) section
for Savanna/BioNemo setup.
