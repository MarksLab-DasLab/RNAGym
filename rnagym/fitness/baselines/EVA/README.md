# EVA

[EVA][1] is a decoder-only mixture-of-experts RNA language model. All five released
checkpoints of [GENTEL-Lab/EVA][2] at revision `514db67` are scored, with the
authors' code at commit `a9fe9a2`. The `eva` environment compiles MegaBlocks and
grouped-gemm with its `moe` task before scoring.

| Checkpoint | Name here | Training |
|:--|:--|:--|
| `EVA_21M` | `eva_21m` | next token and span infilling |
| `EVA_145M` | `eva_145m` | next token and span infilling |
| `EVA_437M` | `eva_437m` | next token and span infilling |
| `EVA_1.4B_GLM` | `eva_1.4b_glm` | next token and span infilling |
| `EVA_1.4B_CLM` | `eva_1.4b_clm` | next token only |

The authors' pinned [Milena reproduction][3] uses `EVA_1.4B_CLM`, the checkpoint
checked against their code below.

## Score

As in the authors' protocol for their 1.4B zero-shot benchmark, every checkpoint
reads each sequence without RNA type or lineage tags as `<bos>5{sequence}3<eos>`,
and the score is the summed next-token log likelihood of the nucleotides, without
the `5`, `3` and `<eos>` targets. The model runs in BF16 on H100, one sequence per
forward pass. Every assay holds one sequence length, so the sum ranks variants as
the mean would.

## Batches

In BF16 a sequence's score depends on the other sequences in its batch, because the
matrix products and the grouping of tokens by expert change with the batch. With
32,768 tokens per batch, scores moved by up to 1 nat on the 425 nt Soo construct,
and reordering the rows changed them. One sequence per pass removes that dependence
and reproduces the authors' scoring function and their 1.4B runner exactly on the
same GPU.

## Precision

Neither BF16 batch policy is uniformly closer to an FP32 reference; batch of one
was chosen to match the authors' protocol and remove the batch dependence. For
`EVA_1.4B_CLM` in FP32, through EVA's eager expert block with the released weights
promoted to FP32, 64 rows per pass in row order and TF32 off, the macro is 0.127
instead of 0.124 and no assay moves by more than 0.036. FP32 cannot restore
precision the saved BF16 expert weights lack, and is itself only nearly batch
invariant. The table gives each assay's fitness Spearman.

| Assay | Variants | BF16 | FP32 |
|:--|--:|--:|--:|
| Andreasson_2020_ribozyme | 7,342 | -0.148 | -0.150 |
| Domingo_2018_tRNA | 4,175 | 0.253 | 0.255 |
| Guy_2014_tRNA | 25,491 | 0.282 | 0.280 |
| Janzen_2022_fam1a1_ribozyme | 1,953 | 0.071 | 0.081 |
| Janzen_2022_fam1b1_ribozyme | 1,953 | -0.147 | -0.144 |
| Janzen_2022_fam21_ribozyme | 1,953 | -0.350 | -0.358 |
| Janzen_2022_fam22_ribozyme | 1,953 | -0.099 | -0.088 |
| Janzen_2022_fam31_ribozyme | 1,953 | -0.377 | -0.376 |
| Kobori_2015_ribozyme_j12 | 255 | -0.232 | -0.224 |
| Kobori_2015_ribozyme_p4 | 255 | -0.093 | -0.057 |
| Kobori_2015_ribozyme_tw | 1,023 | -0.036 | -0.042 |
| Kobori_2018_ribozyme | 16,383 | -0.036 | -0.038 |
| Li_2016_tRNA | 65,536 | 0.467 | 0.468 |
| Peri_2022_ribozyme | 16,383 | 0.022 | 0.012 |
| Pitt_2010_ribozyme | 186 | 0.034 | 0.041 |
| Roberts_2023_cepeb3_ribozyme | 21,321 | -0.052 | -0.049 |
| Roberts_2023_HDV_ribozyme | 33,930 | 0.063 | 0.055 |
| Roberts_2023_hh_ribozyme | 9,045 | 0.023 | 0.022 |
| Roberts_2023_hp_ribozyme | 22,578 | 0.015 | 0.015 |
| Roberts_2023_tw_ribozyme | 10,296 | -0.044 | -0.037 |
| Soo_2021_ribozyme | 63,430 | -0.006 | -0.009 |
| Tome_2014_GFP_aptamer | 417 | 0.161 | 0.171 |
| Tome_2014_NELFE_aptamer | 2,652 | 0.043 | 0.045 |
| Zhang_2020_cpeb3_ribozyme | 111,417 | -0.010 | -0.011 |
| Zhang_2024_line1_mini_ribozyme | 149,710 | -0.040 | -0.037 |
| Zhang_2024_line1_full_ribozyme | 69,583 | -0.009 | -0.006 |
| Zhang_2024_OR4K15_ribozyme | 61,393 | 0.086 | 0.088 |
| McRae_2024_5tu_ribozyme | 74,942 | 0.083 | 0.080 |
| McRae_2024_t1_ribozyme | 47,503 | 0.095 | 0.096 |

## The authors' numbers

On the authors' Milena assay the Spearman is 0.846 here, 0.839 in their fresh A100
run and 0.836 in their archive. Their 13-dataset table cannot be checked in full:
six released cohorts have one more label than sequences, and one has a record that
is not RNA. On Janzen fam2.1 and fam3.1, where the table reports positive values,
EVA correlates negatively with the authors' released labels at both pairings
tested, so those values are not reproduced here.

[1]: https://www.nature.com/articles/s42256-026-01321-w
[2]: https://huggingface.co/GENTEL-Lab/EVA/tree/514db6705637c1ec963b728768fc9b34728699ee
[3]: https://github.com/GENTEL-lab/EVA/blob/a9fe9a2e84a5eed78bdea4b7dbc4e299e3fc2ea1/examples/reproduction/milena_14b/manifest.json
