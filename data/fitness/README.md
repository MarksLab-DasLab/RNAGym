# RNAGym fitness data

| File or directory | Contents |
| --- | --- |
| `assays/` | Processed DMS assay tables |
| `merged/` | Assays joined to model predictions |
| `model_predictions/` | One prediction directory per model |
| `msa/riboseek/` | Riboseek alignments for unique ncRNA fitness sequences |
| `msa/mmseqs/` | Conventional nucleotide MMseqs2 comparison alignments |
| `msa/riboseek/by_assay/`, `msa/mmseqs/by_assay/` | Alignment symlinks named by the paper's `DMS_ID` assay key |
| `reference_sheet_final.csv` | Assay metadata, wild-type constructs, alignment queries and the molecule each assay measures |
| `reports/` | Supplemental fitness analysis tables |

## Keeping the directory in step with the reference sheet

`assays/` holds one CSV per row of `reference_sheet_final.csv`, and
`merge_scoring_files` rejects any processed assay the sheet does not list. When
an assay is retired from the sheet, delete its `assays/` table and its
`model_predictions/*/` files before the next merge. Two assays were retired
after v0.2, `Beck_2022_ribozyme` and `Kobori_2016_osa_ribozyme`, both duplicates
of assays that remain.

## Molecules

`MOLECULE_ID` names the RNA molecule an assay measures. Assays of one molecule
are averaged before any category mean, as ProteinGym averages the assays of one
UniProt ID. `Li_2016_tRNA` and `Domingo_2018_tRNA` assay the same yeast
tRNA-Arg(CCU), and `Zhang_2024_line1_mini_ribozyme` is a 46 nt segment of
`Zhang_2024_line1_full_ribozyme`. The two CPEB3 assays stay separate, because
Roberts 2023 uses the ancestral mammalian sequence and Zhang 2020 the human one,
and ProteinGym keeps orthologs apart. Coding assays use their UniProt entry
name. A data directory set up before this column existed needs the current
`reference_sheet_final.csv`, or `performance_fitness` stops with a missing
column error.

## Binarization

AUC and MCC need functional and dead labels. A variant is functional when its
`DMS_score` is at least `DMS_binarization_cutoff`, so ties at the cutoff are
functional. As in ProteinGym, `DMS_binarization_method` is `manual` or `median`,
and `DMS_binarization_basis` says where each cutoff comes from.

* **`manual`:** the source paper's detection limit or functional criterion,
  where it states one (Guy 2014, Kobori 2015 J1/2 and P4, Kobori 2018, Li 2016,
  Tome 2014 GFP, Zhang 2020, Janzen 2022, Pitt 2010). Otherwise, the background
  measured on variants that must be inactive: catalytic-site mutants for four
  Roberts 2023 assays and McRae 2024 5TU, and the shared background of
  high-order mutants for Kobori 2015 twister. The 37 coding assays use ProteinGym's manual cutoff
  where ProteinGym has one.
* **`median`:** the median of the scored variants, for assays with no
  validated cutoff. It splits higher from lower scores and makes no claim that
  the lower half is inactive. Ties can put more than half of an assay above it.

The cutoff applies to the whole assay, so single- and multiple-mutant subsets
keep the same labels, and a subset holding one class has no AUC or MCC. MCC
calls a model's top k variants functional, where k is the number of functional
variants, and averages over every order of scores tied at that boundary.

`DMS_binarization_flag` marks a caution on an assay's labels and is copied into
the assay-level results. An empty flag means no specific caution was
identified, not that the labels were shown to replicate. One assay is flagged:

* `median_in_noisy_range`, `Peri_2022_ribozyme`: its median (0.0096) lies in the
  low-activity range where the source reports rising measurement error
  (fitness < 0.15, 95% of variants). The released data has no replicates to
  check how well its labels reproduce, so read its AUC and MCC with caution.

A data directory set up before these columns existed needs the current
`reference_sheet_final.csv`, or `performance_fitness` stops with a missing
column error.

## Alignment queries

`ALIGNMENT_QUERY_SEQ` is `RAW_CONSTRUCT_SEQ` with every position that must not
recruit homologs replaced by `N`: T7 leaders, PCR primer constants, Illumina
adapters and cloning sites. Left in, they recruit hits from other SELEX
libraries and adapter-contaminated database entries.

Positions any variant mutates are never masked, and neither are tracts of 6 nt
or fewer, which are too short to recruit hits.

The column masks rather than trims, so it is the same length as the construct
and variant positions still map directly.

The 29 scored ncRNA assays carry a query; 9 of them are masked and 20 are
fully biological and carry the unmasked construct. Rows without an assessment
are empty. Riboseek searches each masked query without its `N` ends, and
`msa/riboseek/by_assay/{DMS_ID}_masked.a3m` links the result.

## Assay lookup

Use the `DMS_ID` from
[`reference_sheet_final.csv`](reference_sheet_final.csv)
directly, for example `msa/riboseek/by_assay/Kobori_2018_ribozyme.a3m`. The canonical
`sequence_<id>` files are shared by exact sequence, so assays with identical
wild-type sequences resolve to the same alignment.
