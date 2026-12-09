"""Score fitness assays with ViennaRNA wild-type ensemble folding."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from collections.abc import Sequence
from functools import partial
from multiprocessing import Pool
from typing import Any

import numpy as np
import polars as pl
import RNA

from rnagym.config import ConfigFitness
from rnagym.fitness.baselines.substitution.compute_fitness import check_sequences
from rnagym.fitness.data import read_assay, read_reference, write_csv_atomically
from rnagym.fitness.tasks.model_registry import ASSAY_GROUPS, SCORE_COLS, resolve_source

N_SAMPLES = 1000
VALID_PAIRS = frozenset(("AU", "UA", "GC", "CG", "GU", "UG"))
VIENNA_INF = 100000.0


def main(argv: Sequence[str] | None = None) -> None:
    """Score selected reference-sheet assays with ViennaRNA."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="all", help="Reference rows: all, 12 or 0-8")
    parser.add_argument(
        "--type",
        dest="assay_type",
        default=None,
        choices=("all", *ASSAY_GROUPS),
        help="Assay group filter (defaults to ncRNA when --rows is all)",
    )
    parser.add_argument("--cpu", type=int, default=8)
    args = parser.parse_args(argv)
    if args.cpu < 1:
        parser.error("--cpu must be at least 1")

    reference = read_reference(ConfigFitness.REFERENCE_FILE, args.rows)
    assay_type = (
        args.assay_type
        if args.assay_type is not None
        else ("ncRNA" if args.rows == "all" else "all")
    )
    if assay_type != "all":
        reference = reference.filter(pl.col("RNA_TYPE").is_in(ASSAY_GROUPS[assay_type]))

    folder, col = resolve_source(SCORE_COLS, "ViennaRNA")
    for row in reference.iter_rows(named=True):
        name = row["DMS_ID"]
        wt = _normalize_rna(row["RAW_CONSTRUCT_SEQ"])
        assay = read_assay(ConfigFitness.ASSAY_DIR / f"{name}.csv")
        check_sequences(name, wt, assay["sequence"])
        seqs = [_normalize_rna(s) for s in assay["sequence"].to_list()]
        values = score_rna(wt, seqs, args.cpu)
        write_csv_atomically(
            assay.with_columns(pl.Series(col, values)),
            ConfigFitness.PREDICTION_DIR / folder / f"{name}.csv",
        )
        print(f"Scored {name}: {assay.height} variants", flush=True)


def score_rna(wt: str, sequences: Sequence[str], cpu: int = 1) -> np.ndarray:
    """Score variants by clipped log Boltzmann probability on the WT ensemble."""
    if cpu < 1:
        raise ValueError(f"cpu must be at least 1, got {cpu}")
    wt = _normalize_rna(wt)
    if not wt:
        raise ValueError("Wild-type sequence must be non-empty")
    normalized = [_normalize_rna(s) for s in sequences]
    if any(len(s) != len(wt) for s in normalized):
        raise ValueError(f"All variant sequences must match WT length {len(wt)}")
    if not normalized:
        return np.array([], dtype=float)

    RNA.init_rand(1)
    wt_fc = RNA.fold_compound(wt, RNA.md(uniq_ML=1, compute_bpp=0))
    wt_g = _pf_energy(wt_fc)
    samples = wt_fc.pbacktrack(N_SAMPLES)
    if len(samples) != N_SAMPLES:
        raise RuntimeError(
            f"ViennaRNA pbacktrack returned {len(samples)} of {N_SAMPLES} structures"
        )
    ensemble = [(db, _pairs(db), n) for db, n in Counter(samples).items()]

    wt_lp = _ensemble_logp(wt_fc, wt_g, wt, ensemble, N_SAMPLES)
    unique = list(dict.fromkeys(normalized))
    if cpu == 1 or len(unique) <= 1:
        lps = [thermo_logp(seq, ensemble) for seq in unique]
    else:
        with Pool(min(cpu, len(unique))) as pool:
            lps = pool.map(partial(thermo_logp, ensemble=ensemble), unique)
    thermo = {s: _clip_delta(lp, wt_lp) for s, lp in zip(unique, lps, strict=True)}
    return np.array([thermo[s] for s in normalized], dtype=float)


def thermo_logp(
    seq: str, ensemble: Sequence[tuple[str, list[tuple[int, int]], int]]
) -> float:
    """Log Boltzmann probability of ``seq``'s mean energy on the WT ensemble."""
    total = sum(n for _, _, n in ensemble)
    if total <= 0:
        raise ValueError("WT ensemble must contain at least one structure")
    seq = _normalize_rna(seq)
    fc = RNA.fold_compound(seq, RNA.md(compute_bpp=0))
    g_ens = _pf_energy(fc)
    return _ensemble_logp(fc, g_ens, seq, ensemble, total)


def _clip_delta(lp: float, wt_lp: float) -> float:
    """Clip a finite log-probability delta at zero without hiding NaNs."""
    delta = lp - wt_lp
    if not math.isfinite(delta):
        raise FloatingPointError(f"Non-finite ViennaRNA score delta: {delta!r}")
    return 0.0 if delta >= 0.0 else delta


def _ensemble_logp(
    fc: Any,
    g_ens: float,
    seq: str,
    ensemble: Sequence[tuple[str, list[tuple[int, int]], int]],
    total: int,
) -> float:
    """Evaluate mean log Boltzmann probability from an existing fold compound."""
    energy_sum = 0.0
    for db, bp, n in ensemble:
        energy = float(fc.eval_structure(_open_mismatches(seq, db, bp)))
        if not math.isfinite(energy) or energy >= VIENNA_INF:
            raise FloatingPointError(f"ViennaRNA eval_structure failed: {energy!r}")
        energy_sum += n * energy
    mean_e = energy_sum / total
    kt = float(fc.exp_params.kT) / 1000.0  # kT is in cal/mol
    lp = float((g_ens - mean_e) / kt)
    if not math.isfinite(lp):
        raise FloatingPointError(f"Non-finite ViennaRNA log probability: {lp!r}")
    return lp


def _normalize_rna(seq: str) -> str:
    """Return an uppercase RNA sequence with thymine mapped to uracil."""
    return seq.upper().replace("T", "U")


def _open_mismatches(seq: str, db: str, bp: Sequence[tuple[int, int]]) -> str:
    """Open base pairs in ``db`` that cannot pair canonically on ``seq``."""
    bad = {k for i, j in bp if seq[i] + seq[j] not in VALID_PAIRS for k in (i, j)}
    return "".join("." if k in bad else c for k, c in enumerate(db)) if bad else db


def _pairs(db: str) -> list[tuple[int, int]]:
    """Return zero-based ``(i, j)`` base pairs from dot-bracket notation."""
    stack: list[int] = []
    out: list[tuple[int, int]] = []
    for j, c in enumerate(db):
        if c == "(":
            stack.append(j)
        elif c == ")":
            out.append((stack.pop(), j))
    return out


def _pf_energy(fc: Any) -> float:
    """Compute ensemble free energy, rescaling with MFE on partition overflow."""
    _, g_ens = fc.pf()
    if not math.isfinite(g_ens) or g_ens > 0.0:
        _, mfe = fc.mfe()
        if not math.isfinite(mfe) or mfe > 0.0:
            raise FloatingPointError(f"ViennaRNA MFE failed: {mfe!r}")
        fc.exp_params_rescale(mfe)
        _, g_ens = fc.pf()
    if not math.isfinite(g_ens) or g_ens > 0.0:
        raise FloatingPointError(f"ViennaRNA partition function failed: {g_ens!r}")
    return float(g_ens)


if __name__ == "__main__":
    main()
