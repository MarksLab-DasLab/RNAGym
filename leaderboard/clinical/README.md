# Clinical leaderboard

Zero-shot AUROC for telling pathogenic from benign human variants, from model
likelihoods alone. ClinVar variants with two or more review stars are read on
the pre-mRNA (10,101 nt of the gene's strand) and on the spliced mRNA, SNVs and
indels apart. AUROC is computed within each consequence class with at least 10
pathogenic and 10 benign variants, so telling classes apart, such as nonsense
from synonymous, earns nothing. A unit's macro averages its classes, and the
ClinVar score averages the four units. Mitochondrial variants from MITOMAP are
read on the processed RNA, and the mito score averages the tRNA and mRNA
missense AUROC. Every model is compared on the variants all models scored.
Higher is better; 0.5 is chance. Four PhyloP conservation tracks are ranked
with the models as a reference. [How the scores are made][3].

<!-- BEGIN GENERATED TABLES -->
### ClinVar

Macro AUROC within consequence classes, then the mean of the four units. [95% intervals][1], [every class][2].

| Rank | Model | ClinVar | Pre-mRNA SNV (11 classes, 336,535 variants) | Mature mRNA SNV (8 classes, 245,431 variants) | Pre-mRNA indel (7 classes, 40,956 variants) | Mature mRNA indel (4 classes, 33,987 variants) |
|---:|:--|--:|--:|--:|--:|--:|
| 1 | Evo 2 (7B) | 0.78 | 0.82 | 0.70 | 0.82 | 0.76 |
| 2 | Evo 2 (40B) | 0.77 | 0.81 | 0.70 | 0.83 | 0.72 |
| 3 | Evo 2 (20B) | 0.77 | 0.81 | 0.70 | 0.83 | 0.72 |
| 4 | Evo 2 (1B base) | 0.76 | 0.80 | 0.69 | 0.79 | 0.75 |
| 5 | PhyloP (100-way) | 0.75 | 0.79 | 0.75 | 0.73 | 0.72 |
| 6 | PhyloP (470-way) | 0.74 | 0.79 | 0.75 | 0.72 | 0.71 |
| 7 | PhyloP (447-way) | 0.73 | 0.80 | 0.76 | 0.70 | 0.68 |
| 8 | PhyloP (241-way) | 0.72 | 0.79 | 0.76 | 0.69 | 0.66 |
| 9 | Nucleotide Transformer v3 (650M) | 0.66 | 0.70 | 0.64 | 0.67 | 0.61 |
| 10 | AIDO.RNA (300M) | 0.59 | 0.58 | 0.62 | 0.59 | 0.56 |
| 11 | Nucleotide Transformer v3 (100M) | 0.59 | 0.60 | 0.57 | 0.64 | 0.54 |
| 12 | Nucleotide Transformer v3 (8M) | 0.58 | 0.56 | 0.55 | 0.63 | 0.57 |
| 13 | RiNALMo | 0.57 | 0.56 | 0.64 | 0.54 | 0.52 |
| 14 | _Dinucleotide substitution matrix_\* | 0.56 | 0.57 | 0.55 | - | - |
| 15 | AIDO.RNA (25M) | 0.53 | 0.50 | 0.58 | 0.51 | 0.54 |
| 16 | AIDO.RNA (1.6B) | 0.53 | 0.51 | 0.60 | 0.49 | 0.50 |
| 17 | _2D ensemble KLD_\* | 0.52 | 0.53 | 0.52 | - | - |
| 18 | AIDO.RNA (1M) | 0.52 | 0.47 | 0.53 | 0.52 | 0.55 |
| 19 | AIDO.RNA (650M) | 0.52 | 0.50 | 0.59 | 0.49 | 0.49 |
| 20 | RNAGenesis | 0.51 | 0.50 | 0.58 | 0.48 | 0.47 |
| 21 | Orthrus | 0.50 | 0.48 | 0.52 | 0.50 | 0.52 |
| 22 | RNA-FM | 0.49 | 0.48 | 0.58 | 0.47 | 0.44 |

\* Simple baselines without pretraining, scored on SNVs only; their ClinVar score averages the two SNV units.

### Mitochondrial (MITOMAP)

Mean of the tRNA and mRNA missense AUROC, on the processed RNA. Strata with fewer than 10 pathogenic or 10 benign variants are left out of the mito score: loss of function (9 P, 2 B), rRNA (2 P, 36 B), other coding (1 P, 3 B), synonymous (0 P, 178 B). PhyloP (241-way) has no mito score: its track has no mitochondrial genome.

| Rank | Model | Mito | tRNA + CCA (44 P, 18 B) | mRNA missense (39 P, 73 B) |
|---:|:--|--:|--:|--:|
| 1 | PhyloP (100-way) | 0.90 | 0.92 | 0.87 |
| 2 | Evo 2 (7B) | 0.83 | 0.71 | 0.95 |
| 3 | Evo 2 (40B) | 0.83 | 0.78 | 0.87 |
| 4 | Evo 2 (20B) | 0.83 | 0.78 | 0.87 |
| 5 | Evo 2 (1B base) | 0.82 | 0.73 | 0.90 |
| 6 | AIDO.RNA (300M) | 0.72 | 0.66 | 0.78 |
| 7 | AIDO.RNA (1.6B) | 0.71 | 0.91 | 0.52 |
| 8 | PhyloP (470-way) | 0.71 | 0.73 | 0.70 |
| 9 | AIDO.RNA (650M) | 0.70 | 0.92 | 0.47 |
| 10 | RiNALMo | 0.64 | 0.85 | 0.43 |
| 11 | PhyloP (447-way) | 0.61 | 0.67 | 0.56 |
| 12 | Nucleotide Transformer v3 (650M) | 0.61 | 0.40 | 0.82 |
| 13 | RNA-FM | 0.59 | 0.80 | 0.38 |
| 14 | RNAGenesis | 0.58 | 0.74 | 0.42 |
| 15 | _Dinucleotide substitution matrix_ | 0.56 | 0.64 | 0.47 |
| 16 | AIDO.RNA (25M) | 0.51 | 0.52 | 0.49 |
| 17 | Orthrus | 0.47 | 0.56 | 0.39 |
| 18 | _2D ensemble KLD_ | 0.47 | 0.50 | 0.44 |
| 19 | Nucleotide Transformer v3 (100M) | 0.46 | 0.48 | 0.44 |
| 20 | Nucleotide Transformer v3 (8M) | 0.45 | 0.48 | 0.42 |
| 21 | AIDO.RNA (1M) | 0.44 | 0.42 | 0.46 |
<!-- END GENERATED TABLES -->

Notes:

* PhyloP reads alignments of many species (100 vertebrates; 241, 447 and 470
  mammals) where the models read one sequence, and it scores positions, not
  alleles. A variant's score is the mean PhyloP over the reference bases it
  changes. These are the four tracks the Evo 2 paper compared against.
* Evo 2 scores are the change in mean log-likelihood per token over the window
  (`reduce_method='mean'`, matching the released Evo 2 scoring code). In the
  mature mRNA and mitochondrial RNA views the window is the whole transcript
  when it fits, so per-token mean scores depend on transcript length; summing
  log-likelihoods over SNVs provides a sensitivity check that removes explicit
  per-token length normalization.
* The tRNA class is read on the tRNA with its CCA tail, which the mature tRNA
  carries and mitochondrial DNA does not encode.
* ClinVar substitutions of two or more bases that keep the length are not in
  this release.
* The ClinVar and mito scores have no interval.
* The evaluation tables also hold pooled AUROCs and a consequence-only baseline
  (the out-of-fold pathogenic rate of each variant's consequence), which are not
  on the leaderboard.
* The published scores were made before this code was packaged. Rescored with
  it in the fitness environments, 1,261 variants (775 from ClinVar and all 486
  mitochondrial ones) get exactly the scores of the same code in the
  environments that made the published scores. Against the published scores,
  every Evo 2 and every mitochondrial score is identical, and so are the mito
  AUROCs; masked models' ClinVar scores differ through batch composition, by at
  most 0.094 (RNAGenesis, in bf16), with Spearman at least 0.99996. [By model
  and file][4], [mito AUROCs][5].

[1]: units.csv
[2]: classes.csv
[3]: ../../rnagym/clinical/README.md
[4]: rescoring.csv
[5]: rescoring_mito.csv
