"""Score staged clinical variants with PhyloP, a conservation reference.

PhyloP gives one signed conservation score per hg38 base: positive where a base
changed less than neutral evolution predicts, negative where it changed more.
The four UCSC tracks of ``models.PHYLOP`` (100 vertebrates, 241, 447 and 470
mammals) are the ones the Evo 2 paper compared against. A variant reads the
reference bases it changes:

* alleles are genomic, plus strand, VCF style with a 1-based ``pos``; the shared
  leading bases are stripped, then the shared trailing bases;
* substitutions and deletions read the reference bases left; insertions, with
  none left, read the two bases either side of the insertion point;
* the score is the mean PhyloP over those bases, a base without a value counting
  as 0 (phyloP's own score for a column it cannot test);
* chrY variants in a pseudoautosomal region read the chrX copy, the same
  sequence, which tracks score more completely.

Higher PhyloP means more conserved, so more likely pathogenic. Model scores are
higher for a more likely alternate allele and the evaluation negates them, so a
PhyloP shard's ``score`` is minus the mean PhyloP. A track without a chromosome
(the 241-way track has no chrM) does not score files on it. Each (file, track)
is written as one shard with its manifest, which ``merge`` checks as it does the
models' shards. Tracks are checked against their md5 once per file identity.
"""

from __future__ import annotations

import argparse
import hashlib
import mmap
import time
import urllib.request
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyBigWig

from rnagym.clinical import common
from rnagym.clinical.models import PHYLOP
from rnagym.clinical.tasks.prepare import MITO, NUCLEAR
from rnagym.config import ConfigClinical

STACK = ("numpy", "polars", "pybigwig")
# GRCh38 RefSeq accessions of the assembled chromosomes, as the staged files name
# them, and their UCSC names and lengths
GRCH38: dict[str, tuple[str, int]] = {
    "NC_000001.11": ("chr1", 248_956_422),
    "NC_000002.12": ("chr2", 242_193_529),
    "NC_000003.12": ("chr3", 198_295_559),
    "NC_000004.12": ("chr4", 190_214_555),
    "NC_000005.10": ("chr5", 181_538_259),
    "NC_000006.12": ("chr6", 170_805_979),
    "NC_000007.14": ("chr7", 159_345_973),
    "NC_000008.11": ("chr8", 145_138_636),
    "NC_000009.12": ("chr9", 138_394_717),
    "NC_000010.11": ("chr10", 133_797_422),
    "NC_000011.10": ("chr11", 135_086_622),
    "NC_000012.12": ("chr12", 133_275_309),
    "NC_000013.11": ("chr13", 114_364_328),
    "NC_000014.9": ("chr14", 107_043_718),
    "NC_000015.10": ("chr15", 101_991_189),
    "NC_000016.10": ("chr16", 90_338_345),
    "NC_000017.11": ("chr17", 83_257_441),
    "NC_000018.10": ("chr18", 80_373_285),
    "NC_000019.10": ("chr19", 58_617_616),
    "NC_000020.11": ("chr20", 64_444_167),
    "NC_000021.9": ("chr21", 46_709_983),
    "NC_000022.11": ("chr22", 50_818_468),
    "NC_000023.11": ("chrX", 156_040_895),
    "NC_000024.10": ("chrY", 57_227_415),
    "NC_012920.1": ("chrM", 16_569),
}
# GRCh38 pseudoautosomal regions, 0-based half-open: chrY start, chrY end, chrX start
PAR = ((10_000, 2_781_479, 10_000), (56_887_902, 57_217_415, 155_701_382))
ROW_COLUMNS = ("row_id", "cohort", "chrom", "pos", "ref", "alt")


def read_span(pos: int, ref: str, alt: str) -> tuple[int, int, str]:
    """Return the 0-based half-open reference span a variant reads, and its kind.

    ``pos`` is the 1-based position of the first reference base. The shared
    leading bases are stripped first (the VCF anchor), then the shared trailing
    bases.
    """
    lead = 0
    while lead < min(len(ref), len(alt)) and ref[lead] == alt[lead]:
        lead += 1
    trail = 0
    while trail < min(len(ref), len(alt)) - lead and ref[-1 - trail] == alt[-1 - trail]:
        trail += 1
    changed = len(ref) - lead - trail
    start = pos - 1 + lead
    if changed > 0:
        return start, start + changed, "changed_bases"
    if len(alt) - lead - trail == 0:
        raise ValueError(f"reference equals alternate allele: {pos} {ref} {alt}")
    return start - 1, start + 1, "insertion_flanks"


def to_chrx(chrom: str, start: int, end: int) -> tuple[str, int, int, bool]:
    """Move a chrY span inside a pseudoautosomal region to its chrX copy."""
    if chrom != "chrY":
        return chrom, start, end, False
    for y_start, y_end, x_start in PAR:
        inside = (y_start <= start < y_end, y_start < end <= y_end)
        if all(inside):
            shift = x_start - y_start
            return "chrX", start + shift, end + shift, True
        if any(inside) or (start < y_start and end > y_end):
            raise ValueError(f"chrY:{start}-{end} crosses a pseudoautosomal boundary")
    return chrom, start, end, False


class Genome:
    """Plus-strand slices of an indexed FASTA with UCSC names (0-based half-open)."""

    def __init__(self, path: Path) -> None:
        """Read the index and map the sequence file."""
        self.index: dict[str, tuple[int, int, int, int]] = {}
        for line in Path(f"{path}.fai").read_text().splitlines():
            name, length, offset, bases, width = line.split("\t")[:5]
            self.index[name] = (int(length), int(offset), int(bases), int(width))
        with path.open("rb") as handle:
            self.data = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)

    def fetch(self, chrom: str, start: int, end: int) -> str:
        """Return the uppercased sequence of chrom:start-end."""
        length, offset, bases, width = self.index[chrom]
        if not 0 <= start < end <= length:
            raise ValueError(f"{chrom}:{start}-{end} outside 0-{length}")

        def byte(p: int) -> int:
            return offset + (p // bases) * width + p % bases

        raw = self.data[byte(start) : byte(end - 1) + 1]
        return raw.replace(b"\n", b"").replace(b"\r", b"").decode().upper()


def span_values(bw: Any, chrom: str, start: int, end: int) -> tuple[float, int]:
    """Return the mean over a span, missing bases as 0, and the bases with a value."""
    values = np.asarray(bw.values(chrom, start, end, numpy=True), dtype=float)
    known = np.isfinite(values)
    return float(np.where(known, values, 0.0).mean()), int(known.sum())


def score_rows(
    rows: pl.DataFrame, bw: Any, genome: Genome | None = None
) -> pl.DataFrame:
    """Return the PhyloP scores of staged rows from one open track.

    With a genome, every reference allele and every pseudoautosomal chrX copy is
    checked against it first.
    """
    records: list[dict[str, Any]] = []
    for row_id, cohort, accession, pos, ref, alt in rows.select(
        *ROW_COLUMNS
    ).iter_rows():
        chrom = GRCH38[accession][0]  # KeyError on anything but a GRCh38 chromosome
        pos = int(pos)
        if not (set(ref) <= set("ACGT") and set(alt) <= set("ACGT")):
            raise ValueError(f"row {row_id}: allele outside ACGT: {ref} {alt}")
        if genome and genome.fetch(chrom, pos - 1, pos - 1 + len(ref)) != ref:
            raise ValueError(f"row {row_id}: {ref} disagrees with {chrom}:{pos}")
        start, end, kind = read_span(pos, ref, alt)
        read_chrom, read_start, read_end, par = to_chrx(chrom, start, end)
        if (
            genome
            and par
            and genome.fetch(read_chrom, read_start, read_end)
            != genome.fetch(chrom, start, end)
        ):
            raise ValueError(f"row {row_id}: chrX copy differs from chrY")
        mean, covered = span_values(bw, read_chrom, read_start, read_end)
        records.append(
            {
                "row_id": row_id,
                "cohort": cohort,
                "contained": True,
                "score": -mean,
                "phylop": mean,
                "n_bases": read_end - read_start,
                "covered": covered,
                "read_chrom": read_chrom,
                "read_start": read_start,
                "read_end": read_end,
                "span_kind": kind,
                "par_to_chrx": par,
            }
        )
    return pl.DataFrame(records, infer_schema_length=None)


def chromosomes(rows: pl.DataFrame) -> set[str]:
    """Return the UCSC names of the chromosomes the rows lie on."""
    return {GRCH38[a][0] for a in rows["chrom"].unique().to_list()}


def scores_file(rows: pl.DataFrame, lacks: Iterable[str]) -> bool:
    """Whether a track scores a file: it must have all of the file's chromosomes.

    A file wholly on chromosomes the track lacks is skipped; a file partly on
    them cannot be scored consistently and is refused.
    """
    on = chromosomes(rows)
    missing = on & set(lacks)
    if missing and missing != on:
        raise ValueError(f"rows lie partly on chromosomes the track lacks: {missing}")
    return not missing


def check_track(bw: Any, track: str) -> None:
    """Raise unless the track has every GRCh38 chromosome it should, at its length."""
    lengths = bw.chroms()
    lacks = PHYLOP[track][2]
    for chrom, length in GRCH38.values():
        if chrom in lacks:
            if chrom in lengths:
                raise ValueError(f"{track} has {chrom}, listed as absent")
        elif lengths.get(chrom) != length:
            raise ValueError(f"{track}: {chrom} is {lengths.get(chrom)}, not {length}")


def track_path(track: str, tracks_dir: Path) -> Path:
    """Return where a track's bigWig is kept."""
    return tracks_dir / PHYLOP[track][0].rsplit("/", 1)[1]


def file_md5(path: Path) -> str:
    """Return the md5 of a file, read in blocks."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(path: Path, md5: str, cache: Path) -> None:
    """Check a track's md5 once per file identity; raise on a mismatch."""
    check = f"md5:{md5}"
    if common.known_good(path, check, cache):
        return
    before = common.file_identity(path)
    if file_md5(path) != md5:
        raise ValueError(f"{path} does not have md5 {md5}")
    if common.file_identity(path) != before:
        raise RuntimeError(f"{path} changed while its md5 was checked")
    common.mark_good(before, check, cache)


def fetch(tracks: Sequence[str], tracks_dir: Path) -> None:
    """Download the tracks that are not there yet."""
    tracks_dir.mkdir(parents=True, exist_ok=True)
    for track in tracks:
        target = track_path(track, tracks_dir)
        if target.exists():
            continue
        partial = target.with_name(f".{target.name}.part")
        print(f"downloading {PHYLOP[track][0]}", flush=True)
        with urllib.request.urlopen(PHYLOP[track][0]) as response:
            with partial.open("wb") as handle:
                for block in iter(lambda: response.read(1 << 24), b""):
                    handle.write(block)
        partial.replace(target)


def score_file(
    args: argparse.Namespace,
    name: str,
    track: str,
    bw: Any,
    genome: Genome | None,
    guard: common.SourceGuard,
) -> None:
    """Score one staged file with one track and write it as one shard."""
    started = time.time()
    staged_digest = common.staged_sha256(args.staged, name)  # before the rows are read
    rows = pl.read_parquet(args.staged / f"{name}.parquet", columns=list(ROW_COLUMNS))
    if not scores_file(rows, PHYLOP[track][2]):
        print(f"{track} {name}: the track lacks {sorted(chromosomes(rows))}; skipped")
        return
    result = score_rows(rows, bw, genome)
    if not np.isfinite(result["score"].to_numpy()).all():
        raise FloatingPointError(f"{track} {name}: a row has no finite score")
    url, md5, _ = PHYLOP[track]
    spec = {
        "scorer": "phylop",
        "model": track,
        "url": url,
        "md5": md5,
        "stack": common.stack_versions(STACK),
        "genome": str(args.genome) if args.genome else None,
        "name": name,
        "staged_sha256": staged_digest,
        "row_ids_file": None,
        "num_shards": 1,
        "source_sha256": guard.sha256,
    }
    guard.check()
    if common.staged_sha256(args.staged, name) != staged_digest:
        raise RuntimeError(f"staged {name} changed while this job ran; not publishing")
    manifest = {
        "spec": spec,
        "spec_hash": common.spec_hash(spec),
        "shard": 0,
        "rows": len(result),
        "uncovered_rows": int((result["covered"] == 0).sum()),
        "seconds_score": round(time.time() - started, 1),
    }
    path = common.write_shard(args.out / name / track, 0, 1, result, manifest)
    print(f"{track} {name}: {len(result)} rows -> {path}", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--names", nargs="+", default=[*NUCLEAR, *MITO])
    parser.add_argument(
        "--tracks", nargs="+", default=list(PHYLOP), choices=sorted(PHYLOP)
    )
    parser.add_argument("--tracks-dir", type=Path, default=ConfigClinical.PHYLOP_DIR)
    parser.add_argument("--staged", type=Path, default=ConfigClinical.STAGED_DIR)
    parser.add_argument("--out", type=Path, default=ConfigClinical.SCORE_DIR)
    parser.add_argument(
        "--genome",
        type=Path,
        help="Indexed GRCh38 FASTA with UCSC names: check the reference alleles",
    )
    parser.add_argument(
        "--fetch", action="store_true", help="Download missing tracks, then exit"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Fetch the tracks, or score each named file with each track."""
    args = parse_args(argv)
    if args.fetch:
        fetch(args.tracks, args.tracks_dir)
    guard = common.SourceGuard()
    genome = Genome(args.genome) if args.genome else None
    for track in args.tracks:
        path = track_path(track, args.tracks_dir)
        verified(path, PHYLOP[track][1], ConfigClinical.VERIFIED_FILE)
        if args.fetch:
            print(f"{track}: {path} has md5 {PHYLOP[track][1]}", flush=True)
            continue
        bw = pyBigWig.open(str(path))
        check_track(bw, track)
        for name in args.names:
            score_file(args, name, track, bw, genome, guard)
        bw.close()


if __name__ == "__main__":
    main()
