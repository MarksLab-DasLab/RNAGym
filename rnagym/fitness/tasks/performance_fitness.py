#!/usr/bin/env python3
"""Evaluate fitness prediction models across RNA assays."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl
from scipy import stats
from sklearn.metrics import roc_auc_score

from rnagym.config import ConfigFitness
from rnagym.fitness.data import read_reference, require_columns
from rnagym.fitness.tasks.model_registry import ALL_MODELS, ASSAY_GROUPS

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

DEPTHS = ("single", "multiple")
METRICS = ("Spearman", "AUC", "MCC")
# Spearman within one mutation count leaves out counts with fewer variants, too few to rank
MIN_COUNT_VARIANTS = 30
# Reference sheet column naming the RNA molecule each assay measures
MOLECULE = "MOLECULE_ID"
# Reference sheet columns setting the functional/dead split for AUC and MCC, as in
# ProteinGym: variants scoring at least the cutoff are functional
CUTOFF = "DMS_binarization_cutoff"
FLAG = "DMS_binarization_flag"
# One row per assay, model and mutation count
COUNT_SCHEMA = {
    "DMS_ID": pl.String,
    "RNA_TYPE": pl.String,
    MOLECULE: pl.String,
    "Model": pl.String,
    "Mutations": pl.Int64,
    "Spearman": pl.Float64,
    "Variants": pl.Int64,
}
RNA_TYPES = ("mRNA-splicing", "mRNA-coding", "tRNA", "Aptamer", "Ribozyme")


def _add_depth(data: pl.DataFrame) -> pl.DataFrame:
    """Classify mutations without changing the source mutation column."""
    return data.with_columns(
        pl.when(pl.col("mutant").is_null())
        .then(None)
        .when(pl.col("mutant").str.contains(","))
        .then(pl.lit("multiple"))
        .otherwise(pl.lit("single"))
        .alias("Depth")
    )


def _metric_rows(
    dms_id: str,
    rna_type: str,
    molecule: str,
    results: dict[str, dict[str, float]],
    depth: str | None = None,
) -> list[dict[str, object]]:
    """Convert one assay's metric dictionaries to rows."""
    rows: list[dict[str, object]] = []
    for model, metrics in results.items():
        row: dict[str, object] = {
            "DMS_ID": dms_id,
            "RNA_TYPE": rna_type,
            MOLECULE: molecule,
            "Model": model,
        }
        if depth is not None:
            row["Depth"] = depth
        row.update(metrics)
        rows.append(row)
    return rows


def aggregate_by_depth(depth_metrics: pl.DataFrame, models: list[str]) -> pl.DataFrame:
    """Average molecule metrics within each mutation depth."""
    molecules = average_molecules(depth_metrics, ("Model", "Depth"))
    means: dict[str, dict[str, dict[str, float | None]]] = {}
    for model in models:
        means[model] = {}
        for depth in DEPTHS:
            cells = molecules.filter(
                (pl.col("Model") == model) & (pl.col("Depth") == depth)
            )
            means[model][depth] = {
                # A filtered column can be split into thread-dependent chunks, which
                # changes the floating point sum, so make it one chunk first
                metric: cast(float | None, cells[metric].rechunk().mean())
                for metric in METRICS
            }
        means[model]["All"] = {
            metric: cast(
                float | None,
                pl.Series(
                    [means[model][depth][metric] for depth in DEPTHS], dtype=pl.Float64
                ).mean(),
            )
            for metric in METRICS
        }

    rows: list[dict[str, object]] = []
    for depth in ("All", "multiple", "single"):
        for model in models:
            row: dict[str, object] = {"Depth": depth, "Model": model}
            row.update(
                {f"{metric}_Mean": means[model][depth][metric] for metric in METRICS}
            )
            rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def aggregate_by_mutation_count(count_metrics: pl.DataFrame) -> pl.DataFrame:
    """Average Spearman within each mutation count over the molecules of each RNA type.

    Assays of one molecule are averaged first. Counts are never averaged together.
    """
    keys = ("Model", "RNA_TYPE", "Mutations")
    # A fixed group order fixes the order of the sums, so the table is bitwise stable
    return (
        count_metrics.group_by(*keys, MOLECULE, maintain_order=True)
        .agg(pl.col("Spearman").mean())
        .group_by(*keys, maintain_order=True)
        .agg(
            pl.col("Spearman").mean().alias("Spearman_Mean"),
            pl.len().alias("Molecules"),
        )
        .sort(keys)
    )


def aggregate_by_rna_type(
    assay_metrics: pl.DataFrame,
    models: list[str],
    rna_types: list[str],
) -> pl.DataFrame:
    """Average molecule metrics by RNA type and equally across RNA types."""
    grouped = {
        (row["Model"], row["RNA_TYPE"]): row
        for row in average_molecules(assay_metrics, ("Model", "RNA_TYPE"))
        .group_by("Model", "RNA_TYPE")
        .agg(pl.col(*METRICS).mean())
        .iter_rows(named=True)
    }

    rows: list[dict[str, object]] = []
    for model in models:
        row: dict[str, object] = {"Model": model}
        for metric in METRICS:
            type_means = []
            for rna_type in rna_types:
                mean = grouped.get((model, rna_type), {}).get(metric)
                row[f"{metric}_{rna_type}_Mean"] = mean
                type_means.append(mean)
            row[f"{metric}_All_Mean"] = (
                float(np.mean(np.asarray(type_means, dtype=float)))
                if all(value is not None for value in type_means)
                else None
            )
        rows.append(row)

    columns = ["Model"]
    for metric in METRICS:
        for rna_type in [*rna_types, "All"]:
            columns.append(f"{metric}_{rna_type}_Mean")
    return pl.DataFrame(rows, infer_schema_length=None).select(columns)


def aggregate_by_type_and_depth(
    depth_metrics: pl.DataFrame, models: list[str], rna_types: list[str]
) -> pl.DataFrame:
    """Average molecule metrics by RNA type and mutation depth."""
    grouped = {
        (row["Model"], row["Depth"], row["RNA_TYPE"]): row
        for row in average_molecules(depth_metrics, ("Model", "Depth", "RNA_TYPE"))
        .group_by("Model", "Depth", "RNA_TYPE")
        .agg(pl.col(*METRICS).mean())
        .iter_rows(named=True)
    }
    rows: list[dict[str, object]] = []

    for model in models:
        for depth in (*DEPTHS, "overall"):
            type_values = []
            for rna_type in rna_types:
                values = grouped.get((model, depth, rna_type), dict.fromkeys(METRICS))
                row: dict[str, object] = {
                    "Model": model,
                    "Depth": depth,
                    "RNA_TYPE": rna_type,
                }
                row.update({f"{metric}_Mean": values[metric] for metric in METRICS})
                rows.append(row)
                type_values.append(values)

            all_values = (
                pl.DataFrame(type_values, infer_schema_length=None)
                .select(pl.col(*METRICS).mean())
                .row(0, named=True)
            )
            row: dict[str, object] = {"Model": model, "Depth": depth, "RNA_TYPE": "All"}
            row.update({f"{metric}_Mean": all_values[metric] for metric in METRICS})
            rows.append(row)

    return pl.DataFrame(rows, infer_schema_length=None)


def average_molecules(metrics: pl.DataFrame, keys: Sequence[str]) -> pl.DataFrame:
    """Average the assays of each molecule, so a molecule assayed twice counts once.

    This is the RNA counterpart of ProteinGym averaging the assays of one UniProt
    ID before any other aggregate. Every later mean weights molecules, not assays.
    """
    # A fixed group order fixes the order of later sums, so tables are bitwise stable
    return metrics.group_by(*keys, MOLECULE, maintain_order=True).agg(
        pl.col(*METRICS).mean()
    )


def calculate_metrics(
    assay_scores: np.ndarray, model_scores: np.ndarray, cutoff: float
) -> dict[str, float]:
    """Calculate directed Spearman, AUC, and MCC.

    Variants scoring at least the assay's binarization cutoff are functional. AUC
    and MCC are undefined when every variant falls in one class, as can happen in
    a mutation depth subset; Spearman is still reported.
    """
    functional = assay_scores >= cutoff
    metrics = {
        "Spearman": spearman(assay_scores, model_scores),
        "AUC": np.nan,
        "MCC": np.nan,
    }
    if 0 < functional.sum() < functional.size:
        metrics["AUC"] = float(roc_auc_score(functional, model_scores))
        metrics["MCC"] = mcc_at_prevalence(functional, model_scores)
    return metrics


def check_binarization(reference: pl.DataFrame) -> None:
    """Require a finite binarization cutoff for every assay."""
    path = ConfigFitness.REFERENCE_FILE
    require_columns(reference, (CUTOFF, FLAG), path)
    cutoffs = reference[CUTOFF].cast(pl.Float64, strict=False)
    if not cutoffs.is_finite().fill_null(False).all():
        raise ValueError(f"{path} has missing or nonfinite {CUTOFF} values")


def check_molecules(reference: pl.DataFrame) -> None:
    """Require one molecule ID per assay, each confined to a single RNA type."""
    path = ConfigFitness.REFERENCE_FILE
    require_columns(reference, (MOLECULE,), path)
    if (
        reference[MOLECULE].is_null().any()
        or reference[MOLECULE].str.strip_chars().eq("").any()
    ):
        raise ValueError(f"{path} has missing {MOLECULE} values")
    mixed = (
        reference.group_by(MOLECULE)
        .agg(pl.col("RNA_TYPE").n_unique())
        .filter(pl.col("RNA_TYPE") > 1)[MOLECULE]
    )
    if mixed.len():
        raise ValueError(
            f"{path} gives molecules more than one RNA type: {mixed.to_list()}"
        )


def cli(argv: Sequence[str] | None = None) -> None:
    """Run the fitness performance command."""
    args = parse_args(argv)
    summary = main(args)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4):
        print(summary)
    print(f"Saved metrics to {args.output}")


def mutation_count_rows(
    dms_id: str,
    rna_type: str,
    molecule: str,
    data: pl.DataFrame,
    score_columns: list[str],
) -> list[dict[str, object]]:
    """Spearman within each mutation count of ``MIN_COUNT_VARIANTS`` or more variants.

    Only variants with the same number of mutations are ranked against each other,
    so ranking by the number of mutations alone scores zero. Counts whose measured
    fitness never varies are skipped.
    """
    data = data.drop_nulls("mutant")
    counts = data["mutant"].str.count_matches(",").to_numpy() + 1
    measured = data["DMS_score"].cast(pl.Float64).to_numpy()
    rows: list[dict[str, object]] = []
    for count in np.unique(counts):
        group = counts == count
        if group.sum() < MIN_COUNT_VARIANTS or np.ptp(measured[group]) == 0:
            continue
        for column in score_columns:
            scores = data[column].cast(pl.Float64).to_numpy()
            rows.append(
                {
                    "DMS_ID": dms_id,
                    "RNA_TYPE": rna_type,
                    MOLECULE: molecule,
                    "Model": column,
                    "Mutations": int(count),
                    "Spearman": spearman(measured[group], scores[group]),
                    "Variants": int(group.sum()),
                }
            )
    return rows


def get_performance_dataset(
    data: pl.DataFrame, assay_column: str, score_columns: list[str], cutoff: float
) -> dict[str, dict[str, float]]:
    """Calculate each model's metrics from complete finite values."""
    data = data.drop_nulls("mutant")
    missing_metrics = dict.fromkeys(METRICS, np.nan)
    results = {}

    for score_column in score_columns:
        for column in (assay_column, score_column):
            if column not in data:
                raise KeyError(column)
        pairs = data.select(
            pl.col(assay_column, score_column).cast(pl.Float64, strict=False)
        )
        invalid = {
            column: pairs.height - pairs[column].is_finite().fill_null(False).sum()
            for column in pairs.columns
        }
        invalid = {column: count for column, count in invalid.items() if count}
        if invalid:
            raise ValueError(f"Missing or nonfinite metric values: {invalid}")
        if pairs.is_empty():
            results[score_column] = missing_metrics.copy()
            continue

        try:
            results[score_column] = calculate_metrics(
                pairs[assay_column].to_numpy(), pairs[score_column].to_numpy(), cutoff
            )
        except (TypeError, ValueError) as error:
            logger.warning("Could not calculate %s: %s", score_column, error)
            results[score_column] = missing_metrics.copy()

    return results


def load_assay_metrics(
    reference: pl.DataFrame,
    combined_dir: str | Path,
    score_columns: list[str],
    msa_only: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Calculate assay metrics and record the evaluated variant counts."""
    assay_rows = []
    depth_rows = []
    count_rows = []
    combined_dir = Path(combined_dir)
    coverage = []

    for assay_info in reference.iter_rows(named=True):
        assay_path = combined_dir / f"{assay_info['DMS_ID']}.csv"
        if not assay_path.is_file():
            raise FileNotFoundError(f"Selected assay is missing: {assay_path}")
        assay = pl.read_csv(assay_path).drop_nulls("mutant")
        missing_columns = [column for column in score_columns if column not in assay]
        if missing_columns:
            raise KeyError(f"{assay_path} is missing score columns: {missing_columns}")

        if "Depth" not in assay:
            assay = _add_depth(assay)

        filtered = assay
        if msa_only:
            baseline = assay["EVmutation_score"].cast(pl.Float64)
            if baseline.is_nan().any() or baseline.is_infinite().any():
                raise ValueError(f"{assay_path} has nonfinite EVmutation scores")
            filtered = assay.filter(baseline.is_not_null())
        evaluable = filtered.height >= 2 and filtered["DMS_score"].n_unique() >= 2
        coverage.append(
            {
                "DMS_ID": assay_info["DMS_ID"],
                "RNA_TYPE": assay_info["RNA_TYPE"],
                MOLECULE: assay_info[MOLECULE],
                "variants": assay.height,
                "scored_variants": filtered.height,
                "evaluated_variants": filtered.height if evaluable else 0,
            }
        )
        if msa_only and not evaluable:
            continue

        cutoff = float(assay_info[CUTOFF])
        filtered_results = get_performance_dataset(
            filtered, "DMS_score", score_columns, cutoff
        )
        undefined = [
            model
            for model, metrics in filtered_results.items()
            if not np.isfinite(metrics["Spearman"])
        ]
        if undefined:
            raise ValueError(
                f"{assay_path} has undefined Spearman correlation for {undefined}. "
                "Each selected assay requires varying measurements."
            )
        keys = (assay_info["DMS_ID"], assay_info["RNA_TYPE"], assay_info[MOLECULE])
        assay_rows.extend(_metric_rows(*keys, filtered_results))
        depth_rows.extend(_metric_rows(*keys, filtered_results, "overall"))
        count_rows.extend(mutation_count_rows(*keys, filtered, score_columns))
        for depth in DEPTHS:
            depth_results = get_performance_dataset(
                filtered.filter(pl.col("Depth") == depth),
                "DMS_score",
                score_columns,
                cutoff,
            )
            depth_rows.extend(_metric_rows(*keys, depth_results, depth))

    if not assay_rows:
        raise ValueError("No assays have enough scored variants with varying fitness")
    # Carry the reference sheet's caution on an assay's labels into its AUC and MCC
    flags = reference.select("DMS_ID", pl.col(FLAG).cast(pl.String))
    return (
        pl.DataFrame(assay_rows)
        .with_columns(pl.col(*METRICS).fill_nan(None))
        .join(flags, on="DMS_ID", how="left", validate="m:1", maintain_order="left"),
        pl.DataFrame(depth_rows).with_columns(pl.col(*METRICS).fill_nan(None)),
        pl.DataFrame(coverage),
        pl.DataFrame(count_rows, schema=COUNT_SCHEMA),
    )


def main(args: argparse.Namespace) -> pl.DataFrame:
    """Write the fitness metrics and return category means."""
    reference = read_reference(ConfigFitness.REFERENCE_FILE)
    check_molecules(reference)
    check_binarization(reference)
    reference = select_assays(reference, args.type)
    if reference.is_empty():
        raise ValueError(f"No assays found for type {args.type!r}")
    models = list(args.models or ALL_MODELS)
    if len(models) != len(set(models)):
        raise ValueError("Model list contains duplicates")
    score_columns = [f"{model}_score" for model in models]
    rna_types = [
        rna_type for rna_type in RNA_TYPES if (reference["RNA_TYPE"] == rna_type).any()
    ]
    complete_columns = [
        column for column in score_columns if column != "EVmutation_score"
    ]
    assays: list[pl.DataFrame] = []
    depths: list[pl.DataFrame] = []
    counts: list[pl.DataFrame] = []
    if complete_columns:
        assay_metrics, depth_metrics, _, count_metrics = load_assay_metrics(
            reference, args.input, complete_columns
        )
        assays.append(assay_metrics)
        depths.append(depth_metrics)
        counts.append(count_metrics)
    if "EVmutation" in models:
        shared_assays, shared_depths, coverage, shared_counts = load_assay_metrics(
            reference, args.input, score_columns, msa_only=True
        )
        save_results(
            args.output / "evmutation",
            shared_assays,
            shared_depths,
            score_columns,
            rna_types,
        )
        coverage.write_csv(args.output / "evmutation/coverage.csv")
        baseline = pl.col("Model") == "EVmutation_score"
        assays.append(shared_assays.filter(baseline))
        depths.append(shared_depths.filter(baseline))
        # EVmutation is ranked within each count on the variants it scores
        counts.append(shared_counts.filter(baseline))
    assay_metrics, depth_metrics = pl.concat(assays), pl.concat(depths)
    by_rna_type = save_results(
        args.output, assay_metrics, depth_metrics, score_columns, rna_types
    )
    aggregate_by_mutation_count(pl.concat(counts)).write_csv(
        args.output / "results_by_rna_type_and_mutation_count.csv"
    )
    return by_rna_type.select(
        "Model",
        *[pl.col(f"Spearman_{name}_Mean").alias(name) for name in rna_types],
        pl.col("Spearman_All_Mean").alias("Mean"),
    ).sort("Mean", descending=True)


def mcc_at_prevalence(functional: np.ndarray, model_scores: np.ndarray) -> float:
    """MCC when the model calls as many variants functional as the assay does.

    A model's scores carry no threshold of their own, so its top k scores are called
    functional, k being the number of functional variants; splitting at the model's
    median instead caps a perfect model far below 1 when few variants are functional.
    Scores tied at the boundary are averaged over every order: with k calls fixed,
    MCC is linear in the true positives, so the mean MCC is that of the mean count.
    """
    n, k = functional.size, int(functional.sum())
    boundary = np.sort(model_scores)[n - k]
    above = model_scores > boundary
    tied = model_scores == boundary
    true_positives = (
        functional[above].sum() + (k - above.sum()) * functional[tied].mean()
    )
    return float((n * true_positives - k * k) / (k * (n - k)))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate fitness predictions")
    parser.add_argument("--input", type=Path, default=ConfigFitness.COMBINED_DIR)
    parser.add_argument("--output", type=Path, default=ConfigFitness.REPORT_DIR)
    parser.add_argument("--models", nargs="+", help="Models to evaluate")
    parser.add_argument("--type", default="ncRNA", choices=["all", *ASSAY_GROUPS])
    return parser.parse_args(argv)


def save_results(
    output_dir: str | Path,
    assay_metrics: pl.DataFrame,
    depth_metrics: pl.DataFrame,
    models: list[str],
    rna_types: list[str],
) -> pl.DataFrame:
    """Write assay and aggregate metrics and return the category means."""
    by_rna_type = aggregate_by_rna_type(assay_metrics, models, rna_types)
    by_depth = aggregate_by_depth(depth_metrics, models)
    by_type_and_depth = aggregate_by_type_and_depth(depth_metrics, models, rna_types)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "assay_level_results.csv": assay_metrics,
        "results_by_mutation_depth.csv": by_depth,
        "results_by_rna_type.csv": by_rna_type,
        "results_by_rna_type_and_depth.csv": by_type_and_depth,
    }
    for filename, table in tables.items():
        table.write_csv(output_dir / filename)

    transposed = assay_metrics.select("DMS_ID", "RNA_TYPE").unique(maintain_order=True)
    for metric in METRICS:
        metric_table = assay_metrics.pivot(on="Model", index="DMS_ID", values=metric)
        metric_table = metric_table.select("DMS_ID", *models).rename(
            {model: f"{metric}_{model}" for model in models}
        )
        transposed = transposed.join(
            metric_table, on="DMS_ID", validate="1:1", maintain_order="left"
        )
    transposed.write_csv(output_dir / "assay_level_results_transposed.csv")
    return by_rna_type


def select_assays(reference: pl.DataFrame, assay_type: str) -> pl.DataFrame:
    """Select an assay group."""
    if assay_type == "all":
        return reference.clone()
    return reference.filter(pl.col("RNA_TYPE").is_in(ASSAY_GROUPS[assay_type]))


def spearman(assay_scores: np.ndarray, model_scores: np.ndarray) -> float:
    """Spearman correlation, zero for constant predictions, which rank nothing."""
    if np.ptp(model_scores) == 0:
        return 0.0
    return float(stats.spearmanr(assay_scores, model_scores).statistic)


if __name__ == "__main__":
    cli()
