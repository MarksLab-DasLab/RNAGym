"""CPU checks of the clinical benchmark: end-to-end fixture workflow, scorers, staging, and metrics."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import polars as pl
import pyBigWig
import pytest
import torch
from polars.testing import assert_frame_equal
from sklearn.metrics import roc_auc_score

from rnagym.clinical import common, score_baselines, score_phylop
from rnagym.clinical.models import MODELS, PREDICTORS, predictors_for
from rnagym.clinical.score_evo2 import (
    reverse_complement,
    score_rows,
    window_log_likelihoods,
)
from rnagym.clinical.score_masked import build_buckets, finalize, run_buckets
from rnagym.clinical.tasks import evaluate, leaderboard
from rnagym.clinical.tasks import merge as merge_task
from rnagym.clinical.tasks.prepare import check_row, delete_placeholder
from rnagym.clinical.windows import crop_bounds
from rnagym.config import ConfigClinical
from rnagym.fitness.baselines.masked_lm.adapter import MaskedLMAdapter
from rnagym.fitness.baselines.substitution.compute_fitness import (
    dinucleotides,
    encode,
    load_matrix,
)
from rnagym.fitness.baselines.ViennaRNA.compute_fitness import _open_mismatches, _pairs

FIXTURE = Path(__file__).parent / "fixtures" / "clinical"
FILES = (
    "premrna_10101_snv",
    "mature_mrna_snv",
    "premrna_10101_indel",
    "mature_mrna_indel",
    "mt_rna",
    "mt_trna_cca",
)
# Fixture expected tables were built with 20 bootstrap draws
DRAWS, SEED = 20, 20261008

VOCAB = 12
PREFIX, SUFFIX, MASK, PAD, UNK = 1, 9, 2, 0, 3
BASE_IDS = {"A": 4, "C": 5, "G": 6, "T": 7}
CHR1, CHRY = "NC_000001.11", "NC_000024.10"


def _naive_crop(length: int, lo: int, hi: int, budget: int) -> int:
    """Centre a variant span inside ``budget`` bases and clamp to sequence ends."""
    if length <= budget:
        return 0
    return min(max((lo + hi) // 2 - budget // 2, 0), length - budget)


def _fixture_scores(tmp_path: Path) -> Path:
    """Unpack the real-data clinical fixture into ``merged/<file>/<model>.parquet``."""
    merged = tmp_path / "merged"
    for name in FILES:
        wide = pl.read_parquet(FIXTURE / "scores" / f"{name}.parquet")
        (merged / name).mkdir(parents=True)
        assert wide.columns == ["row_id", *predictors_for(name)]
        for model in predictors_for(name):
            wide.select("row_id", pl.col(model).alias("score")).write_parquet(
                merged / name / f"{model}.parquet"
            )
    return merged


def _read_table(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, infer_schema_length=None)


# ---------------------------------------------------------------- end-to-end fixture


def test_clinical_workflow(tmp_path: Path) -> None:
    """Reproduce the real-data fixture evaluation, leaderboard, PhyloP mito gap, and SNV baselines."""
    merged = _fixture_scores(tmp_path)
    out = tmp_path / "evaluation"
    evaluate.main(
        [
            "--staged",
            str(FIXTURE / "staged"),
            "--merged",
            str(merged),
            "--names",
            *FILES,
            "--out",
            str(out),
            "--bootstrap",
            str(DRAWS),
            "--seed",
            str(SEED),
        ]
    )
    expected = FIXTURE / "expected"
    for path in sorted(expected.glob("*_*.*.csv")):
        assert_frame_equal(
            _read_table(out / path.name), _read_table(path), rel_tol=0, abs_tol=1e-12
        )

    board_dir = tmp_path / "leaderboard"
    leaderboard.main(["--input", str(out), "--output", str(board_dir)])
    for name in ("leaderboard", "units", "classes", "mito_strata"):
        assert_frame_equal(
            _read_table(board_dir / f"{name}.csv"),
            _read_table(expected / f"{name}.csv"),
            rel_tol=0,
            abs_tol=1e-12,
        )
    assert (board_dir / "README.md").read_text() == (
        FIXTURE / "leaderboard.md"
    ).read_text()

    # Partial-mito track alone (phylop241way lacks chrM) and missing-model guard
    only_241 = tmp_path / "board_241"
    leaderboard.write_tables(out, only_241, ["phylop241way"])
    table_241 = _read_table(only_241 / "leaderboard.csv")
    assert table_241["model"].to_list() == ["phylop241way"]
    assert (
        table_241["mito"].is_null().all() and table_241["clinvar"].is_not_null().all()
    )
    assert "PhyloP (241-way) has no mito score" in (only_241 / "README.md").read_text()
    with pytest.raises(ValueError):
        leaderboard.write_tables(out, tmp_path / "board_missing", [*MODELS, "missing"])

    # SNV-only baselines leave model rows untouched and average the two SNV units on ClinVar
    for name in ("premrna_10101_snv", "mature_mrna_snv", "mt_rna", "mt_trna_cca"):
        meta = pl.read_parquet(FIXTURE / "staged" / f"{name}.parquet")
        base = pl.read_parquet(merged / name / f"{MODELS[0]}.parquet").join(
            meta.select("row_id", "cohort"), on="row_id"
        )
        for idx, baseline in enumerate(("ViennaRNA", "RNA-2Di")):
            base.select(
                "row_id",
                pl.when(pl.col("cohort") == "snv")
                .then(pl.col("score") * (1.0 + 0.1 * idx))
                .otherwise(float("nan"))
                .alias("score"),
            ).write_parquet(merged / name / f"{baseline}.parquet")

    out_b = tmp_path / "eval_baselines"
    evaluate.main(
        [
            "--staged",
            str(FIXTURE / "staged"),
            "--merged",
            str(merged),
            "--names",
            *FILES,
            "--out",
            str(out_b),
            "--bootstrap",
            str(DRAWS),
            "--seed",
            str(SEED),
        ]
    )
    for path in sorted(expected.glob("*_*.*.csv")):
        got = _read_table(out_b / path.name).filter(
            ~pl.col("predictor").is_in(["ViennaRNA", "RNA-2Di"])
        )
        assert_frame_equal(got, _read_table(path), rel_tol=0, abs_tol=1e-12)

    board_b = tmp_path / "board_baselines"
    leaderboard.main(["--input", str(out_b), "--output", str(board_b)])
    board = _read_table(board_b / "leaderboard.csv")
    for baseline in ("ViennaRNA", "RNA-2Di"):
        row = board.filter(pl.col("model") == baseline).row(0, named=True)
        assert row["premrna_indel"] is None and row["mature_indel"] is None
        assert row["clinvar"] == pytest.approx(
            0.5 * (row["premrna_snv"] + row["mature_snv"]), abs=1e-12
        )
    readme_b = (board_b / "README.md").read_text()
    v_lbl, r_lbl = leaderboard.label("ViennaRNA"), leaderboard.label("RNA-2Di")
    assert f"_{v_lbl}_\\*" in readme_b and f"_{r_lbl}_\\*" in readme_b
    assert f"| _{v_lbl}_ |" in readme_b and f"| _{r_lbl}_ |" in readme_b


# ---------------------------------------------------------------- masked LM & Evo 2 scorers


class _FakeAdapter(MaskedLMAdapter):
    """Deterministic position- and neighbor-dependent masked-LM logits."""

    name = "fake"
    bases = "ACGT"
    n_special_tokens = 2
    default_batch_size = 3
    default_max_batch_tokens = 10_000

    def __init__(self, multiple: int = 1) -> None:
        self.multiple = multiple
        if multiple > 1:
            self.context_pad_char = "N"

    def context_length_for(self, length: int) -> int:
        return -(-length // self.multiple) * self.multiple

    def load(self, args: object = None) -> None:
        self.base_ids = dict(BASE_IDS)
        self.mask_id, self.pad_id, self.unk_id = MASK, PAD, UNK
        self.prefix_ids, self.suffix_ids = [PREFIX], [SUFFIX]
        self.device = "cpu"

    def logits_at(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        rows: torch.Tensor,
        cols: torch.Tensor,
    ) -> torch.Tensor:
        left = input_ids[rows, cols - 1].double()
        right = input_ids[rows, cols + 1].double()
        v = torch.arange(VOCAB, dtype=torch.double)
        return (
            torch.cos(0.37 * cols.double()[:, None] * (v + 1))
            + 0.11 * left[:, None] * torch.sin(v)
            + 0.07 * right[:, None] * (v + 1) / VOCAB
        )


def _naive_logprob(window: str, p: int, base: str, adapter: _FakeAdapter) -> float:
    padded = window
    if adapter.multiple > 1:
        padded += "N" * (adapter.context_length_for(len(window)) - len(window))
    tokens = (
        [PREFIX]
        + [MASK if i == p else BASE_IDS.get(c, UNK) for i, c in enumerate(padded)]
        + [SUFFIX]
    )
    col = p + 1
    logits = [
        math.cos(0.37 * col * (v + 1))
        + 0.11 * tokens[col - 1] * math.sin(v)
        + 0.07 * tokens[col + 1] * (v + 1) / VOCAB
        for v in range(VOCAB)
    ]
    return logits[BASE_IDS[base]] - math.log(sum(math.exp(x) for x in logits))


@pytest.mark.parametrize(("cap", "multiple"), [(12, 1), (64, 8)])
def test_masked_scoring_matches_naive(cap: int, multiple: int) -> None:
    """Verify window cropping, masked SNV/indel scoring, and context deduplication."""
    # Crop bounds & containment edge cases
    assert crop_bounds(40, 20, 20, 12)[0] == _naive_crop(40, 20, 20, 12)
    assert common.crop_pair("ACGTACGT", "ACGTACGTGG", 8, "", "GG", 100).contained
    assert not common.crop_pair("AACCCCAA", "AAAAGGGG", 2, "CCCC", "", 3).contained

    rng = random.Random(1)
    base = "".join(rng.choice("ACGT") for _ in range(40))
    rows: list[tuple[str, int, str, str, str, str]] = [
        ("snv", vi, base[vi], alt, base, base[:vi] + alt + base[vi + 1 :])
        for vi in (0, 7, 20, 39)
        for alt in "ACGT"
        if alt != base[vi]
    ]
    rows += [
        ("nonsnv", 15, base[15:18], "", base, base[:15] + base[18:] + "GGG"),
        ("nonsnv", 15, "", "TT", base, base[:15] + "TT" + base[15:38]),
        ("nonsnv", 30, base[30:32], "", base, base[:30] + base[32:]),
        ("nonsnv", 40, "", "GA", base, base + "GA"),
    ]

    adapter = _FakeAdapter(multiple)
    adapter.load()
    k = 3
    buckets, meta = build_buckets(
        rows, adapter.bases, adapter.canonicalize_sequence, cap, k
    )
    total = run_buckets(adapter, buckets, len(rows), adapter.default_max_batch_tokens)
    result = finalize(meta, [r[0] for r in rows], total)
    for r, (cohort, vi, ref, alt, seq_ref, seq_alt) in enumerate(rows):
        if not result["contained"][r]:
            assert cohort != "snv" and math.isnan(result["score"][r])
            continue
        lo = min(vi, len(seq_ref) - 1)
        hi = max(lo, vi + len(ref) - 1)
        start = _naive_crop(len(seq_ref), lo, hi, cap)
        wref, walt = seq_ref[start : start + cap], seq_alt[start : start + cap]
        site = vi - start
        if cohort == "snv":
            expected = _naive_logprob(wref, site, alt, adapter) - _naive_logprob(
                wref, site, ref, adapter
            )
            assert result["site_llr"][r] == result["score"][r]
        else:
            means = []
            for window, allele in ((walt, alt), (wref, ref)):
                pos = range(max(0, site - k), min(len(window), site + len(allele) + k))
                means.append(
                    sum(_naive_logprob(window, p, window[p], adapter) for p in pos)
                    / len(pos)
                )
            expected = means[0] - means[1]
        assert result["score"][r] == pytest.approx(expected, abs=1e-5)

    # All three SNVs at one position share a single masked context
    seq = "ACGTACGTACGT"
    shared = [("snv", 5, "C", alt, seq, seq[:5] + alt + seq[6:]) for alt in "AGT"]
    dedup, _ = build_buckets(
        shared, adapter.bases, adapter.canonicalize_sequence, 100, 3
    )
    assert sum(len(b.contexts) for b in dedup.values()) == 1


def _fake_evo_forward(ids: torch.Tensor) -> torch.Tensor:
    prev = torch.cat([torch.zeros_like(ids[:, :1]), ids[:, :-1]], dim=1).double()
    v = torch.arange(256, dtype=torch.double)
    return torch.sin(
        0.013 * ids.double()[..., None] * (v + 1) + 0.007 * prev[..., None]
    )


def _naive_ll(seq: str) -> float:
    ids = [ord(c) for c in seq]
    total = 0.0
    for t in range(1, len(ids)):
        cur, prev = ids[t - 1], ids[t - 2] if t >= 2 else 0
        logits = [math.sin(0.013 * cur * (v + 1) + 0.007 * prev) for v in range(256)]
        total += logits[ids[t]] - math.log(sum(math.exp(x) for x in logits))
    return total


def test_evo2_scoring_matches_naive() -> None:
    """Verify Evo 2 batch invariance, forward/RC log-likelihood deltas, and uncontained skipping."""
    assert reverse_complement("AACGT") == "ACGTT"
    rng = random.Random(3)
    seqs = ["".join(rng.choice("ACGT") for _ in range(n)) for n in (5, 9, 5, 2)]
    expected_ll = np.array([_naive_ll(s) for s in seqs])
    for budget in (1, 10, 1000):
        got = window_log_likelihoods(_fake_evo_forward, seqs, budget, "cpu")
        assert np.allclose(got, expected_ll, rtol=1e-5, atol=1e-4)

    base = "".join(rng.choice("ACGT") for _ in range(30))
    rows = [
        (
            12,
            base[12],
            "A" if base[12] != "A" else "G",
            base,
            base[:12] + ("A" if base[12] != "A" else "G") + base[13:],
        ),
        (10, base[10:13], "", base, base[:10] + base[13:] + "AAA"),
        (10, "", "GG", base, base[:10] + "GG" + base[10:]),
    ]
    for cap in (11, 64):
        result, _ = score_rows(_fake_evo_forward, rows, cap, 50, "cpu", with_rc=True)
        for r, (vi, ref, alt, seq_ref, seq_alt) in enumerate(rows):
            if not result["contained"][r]:
                assert math.isnan(result["score"][r])
                continue
            start = _naive_crop(len(seq_ref), vi, max(vi, vi + len(ref) - 1), cap)
            wr, wa = seq_ref[start : start + cap], seq_alt[start : start + cap]
            fwd = _naive_ll(wa) / (len(wa) - 1) - _naive_ll(wr) / (len(wr) - 1)
            rc = _naive_ll(reverse_complement(wa)) / (len(wa) - 1) - _naive_ll(
                reverse_complement(wr)
            ) / (len(wr) - 1)
            assert result["score"][r] == result["delta_fwd"][r]
            assert result["delta_fwd"][r] == pytest.approx(fwd, abs=1e-5)
            assert result["delta_rc"][r] == pytest.approx(rc, abs=1e-5)

    # Uncontained deletion must never reach forward()
    seen_shapes: list[tuple[int, ...]] = []
    res, _ = score_rows(
        lambda ids: (seen_shapes.append(tuple(ids.shape)), _fake_evo_forward(ids))[1],
        [(1, "CGT", "", "ACGT", "A"), (1, "C", "G", "ACGT", "AGGT")],
        2,
        50,
        "cpu",
    )
    assert not res["contained"][0] and math.isnan(res["score"][0])
    assert res["contained"][1] and all(s[1] >= 2 for s in seen_shapes)


# ---------------------------------------------------------------- PhyloP & simple baselines


def test_phylop_scoring(tmp_path: Path) -> None:
    """Verify PhyloP spans, PAR chrY->chrX mapping, hand-computed scores, and chrM skip."""
    assert score_phylop.read_span(100, "G", "T") == (99, 100, "changed_bases")
    assert score_phylop.read_span(100, "GAAGTA", "G") == (100, 105, "changed_bases")
    assert score_phylop.read_span(100, "C", "CG") == (99, 101, "insertion_flanks")
    assert score_phylop.to_chrx("chrY", 10_000, 10_001) == (
        "chrX",
        10_000,
        10_001,
        True,
    )
    assert score_phylop.to_chrx("chrY", 3_000_000, 3_000_001) == (
        "chrY",
        3_000_000,
        3_000_001,
        False,
    )

    track = tmp_path / "track.bw"
    bw = pyBigWig.open(str(track), "w")
    bw.addHeader([("chr1", 1_000), ("chrX", 3_000_000), ("chrY", 3_000_000)])
    bw.addEntries(
        ["chr1"] * 4,
        [99, 100, 101, 102],
        ends=[100, 101, 102, 103],
        values=[2.0, 4.0, -1.0, 3.0],
    )
    bw.addEntries(["chrX"], [20_000], ends=[20_001], values=[5.0])
    bw.addEntries(["chrY"], [20_000], ends=[20_001], values=[-7.0])
    bw.close()

    rows = pl.DataFrame(
        {
            "row_id": list(range(6)),
            "cohort": ["snv", "nonsnv", "nonsnv", "snv", "snv", "nonsnv"],
            "group_id": list(range(6)),
            "chrom": [CHR1, CHR1, CHR1, CHR1, CHRY, CHR1],
            "pos": ["100", "100", "101", "105", "20001", "102"],
            "ref": ["G", "GCAT", "A", "T", "C", "TAGC"],
            "alt": ["T", "G", "AT", "C", "A", "T"],
        }
    )
    got = score_phylop.score_rows(rows, pyBigWig.open(str(track)))
    assert got["phylop"].to_list() == [2.0, 2.0, 1.5, 0.0, 5.0, 1.0]
    assert got["score"].to_list() == [-x for x in got["phylop"].to_list()]
    assert got["par_to_chrx"].to_list() == [False, False, False, False, True, False]

    mito_row = rows.head(1).with_columns(pl.lit("NC_012920.1").alias("chrom"))
    assert not score_phylop.scores_file(mito_row, {"chrM"})
    assert predictors_for("mt_rna") == [p for p in PREDICTORS if p != "phylop241way"]


def test_baseline_scoring_and_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify RNA-2Di, ViennaRNA ensemble KLD vs RNA.pr_energy, and CLI sharding/merge."""
    import RNA

    # RNA-2Di exact full-sequence parity + indel skip
    rng = random.Random(17)
    matrix, scale = load_matrix()
    wt_seq = "".join(rng.choice("ACGTU") for _ in range(25))
    r2di_rows = [
        ("snv", vi, wt_seq[vi], alt, wt_seq, wt_seq[:vi] + alt + wt_seq[vi + 1 :])
        for vi in (0, 1, 12, 24)
        for alt in "ACGU"
    ] + [("nonsnv", 0, wt_seq[:1], "", wt_seq, wt_seq[1:])]
    scored, n_ctx = score_baselines.score_rna_2di_rows(r2di_rows)
    assert n_ctx == len(r2di_rows) - 1
    assert not scored["contained"][-1] and math.isnan(scored["score"][-1])
    wt_enc = dinucleotides(encode([wt_seq]))[0]
    mt_enc = dinucleotides(encode([r[5] for r in r2di_rows[:-1]]))
    changed, cols = np.nonzero(mt_enc != wt_enc)
    terms = matrix[wt_enc[cols], mt_enc[changed, cols]] - matrix[wt_enc, wt_enc][cols]
    expected = scale * np.bincount(changed, weights=terms, minlength=len(r2di_rows) - 1)
    np.testing.assert_allclose(
        scored["score"].to_numpy()[:-1], expected, rtol=0, atol=1e-15
    )

    # ViennaRNA crop deduplication, multiprocessing parity, and native RNA.pr_energy parity
    short = "GGGAAACCCUUUGGGAAACCC"
    long_seq = "ACGU" * 3 + short + "UGCA" * 4
    v_rows = [
        ("snv", 1, "G", "C", short, short[:1] + "C" + short[2:]),
        ("snv", 2, "G", "A", short, short[:2] + "A" + short[3:]),
        ("snv", 15, long_seq[15], "U", long_seq, long_seq[:15] + "U" + long_seq[16:]),
        ("nonsnv", 1, "GG", "", short, short[:1] + short[3:]),
    ]
    single, n_groups = score_baselines.score_vienna_rows(v_rows, cap=21, cpu=1)
    parallel, _ = score_baselines.score_vienna_rows(v_rows, cap=21, cpu=2)
    assert (
        n_groups == 2 and not single["contained"][3] and math.isnan(single["score"][3])
    )
    np.testing.assert_allclose(
        single["score"].to_numpy()[:3], parallel["score"].to_numpy()[:3], atol=1e-12
    )
    for r in range(3):
        _, vi, ref, alt, s_ref, s_alt = v_rows[r]
        crop = common.crop_pair(s_ref, s_alt, vi, ref, alt, 21)
        RNA.init_rand(1)
        wt_fc = RNA.fold_compound(crop.ref, RNA.md(uniq_ML=1))
        wt_fc.pf()
        samples = wt_fc.pbacktrack(score_baselines.N_SAMPLES)
        wt_pr = wt_fc.pr_energy(
            sum(wt_fc.eval_structure(s) for s in samples) / len(samples)
        )
        fc = RNA.fold_compound(crop.alt)
        fc.pf()
        mean_e = sum(
            fc.eval_structure(_open_mismatches(crop.alt, s, _pairs(s))) for s in samples
        ) / len(samples)
        assert single["score"][r] == pytest.approx(
            min(0.0, float(np.log(fc.pr_energy(mean_e) / wt_pr))), abs=1e-5
        )

    # CLI sharding -> merge round-trip
    monkeypatch.setattr(
        ConfigClinical, "CHECKPOINT_HASH_FILE", tmp_path / "ckpt_sha.json"
    )
    staged = tmp_path / "staged"
    staged.mkdir()
    frame = pl.DataFrame(
        {
            "row_id": [0, 1, 2],
            "cohort": ["snv", "snv", "nonsnv"],
            "group_id": [0, 1, 1],
            "variant_index": [0, 5, 2],
            "ref_allele_tx": ["G", "A", "GA"],
            "alt_allele_tx": ["C", "U", ""],
            "seq_ref": [short, short, short],
            "seq_alt": [
                "C" + short[1:],
                short[:5] + "U" + short[6:],
                short[:2] + short[4:],
            ],
        }
    )
    frame.write_parquet(staged / "toy.parquet")
    digest = hashlib.sha256((staged / "toy.parquet").read_bytes()).hexdigest()
    (staged / "toy.summary.json").write_text(json.dumps({"staged_sha256": digest}))
    scores_dir, merged_dir = tmp_path / "scores", tmp_path / "merged"
    for model in ("RNA-2Di", "ViennaRNA"):
        for shard in (0, 1):
            score_baselines.main(
                [
                    "--model",
                    model,
                    "--names",
                    "toy",
                    "--staged",
                    str(staged),
                    "--out",
                    str(scores_dir),
                    "--shard",
                    str(shard),
                    "--num-shards",
                    "2",
                ]
            )
    merge_task.main(
        [
            "--score-dir",
            str(scores_dir),
            "--staged",
            str(staged),
            "--merged",
            str(merged_dir),
        ]
    )
    for model in ("RNA-2Di", "ViennaRNA"):
        merged = pl.read_parquet(merged_dir / "toy" / f"{model}.parquet")
        assert merged["contained"].to_list() == [True, True, False]
        assert np.isfinite(merged["score"].to_numpy()[:2]).all() and math.isnan(
            merged["score"][2]
        )


# ---------------------------------------------------------------- staging, sharding, metrics


def test_staging_sharding_and_merge(tmp_path: Path) -> None:
    """Verify staging edits, group-preserving sharding, and merge integrity checks."""
    assert delete_placeholder("ACNGTACG", "ACNGTTCG", 5, "A", "T") == (
        "ACGTACG",
        "ACGTTCG",
        4,
        True,
    )
    check_row("ACGT", "ACTT", 2, "G", "T", True, True)
    with pytest.raises(ValueError):
        check_row("ACGT", "ACTT", 2, "A", "T", True, True)

    n = 30
    groups = np.array([i // 3 for i in range(n)])
    shard = common.shard_of_groups(groups, 4)
    assert all(len(set(shard[groups == g])) == 1 for g in np.unique(groups))

    pl.DataFrame({"row_id": list(range(n)), "group_id": groups.tolist()}).write_parquet(
        tmp_path / "toy.parquet"
    )
    digest = hashlib.sha256((tmp_path / "toy.parquet").read_bytes()).hexdigest()
    (tmp_path / "toy.summary.json").write_text(json.dumps({"staged_sha256": digest}))

    ok = tmp_path / "ok"
    for k in range(4):
        ids = np.flatnonzero(shard == k)
        spec = {
            "name": "toy",
            "staged_sha256": digest,
            "row_ids_file": None,
            "num_shards": 4,
            "model": "toy",
        }
        common.write_shard(
            ok,
            k,
            4,
            pl.DataFrame(
                {
                    "row_id": ids,
                    "contained": [True] * len(ids),
                    "score": [0.5] * len(ids),
                }
            ),
            {"spec": spec, "spec_hash": common.spec_hash(spec), "shard": k},
        )
    assert merge_task.merge(ok, tmp_path, "toy", None)["row_id"].to_list() == list(
        range(n)
    )

    # Tampering with a shard manifest or missing a shard fails merge
    edited = ok / "shard_0001_of_0004.json"
    m = json.loads(edited.read_text())
    m["spec"]["model"] = "tampered"
    edited.write_text(json.dumps(m))
    with pytest.raises(ValueError):
        merge_task.merge(ok, tmp_path, "toy", None)


def test_metrics_and_consequence_baseline() -> None:
    """Verify tie-aware weighted AUROC against sklearn and out-of-fold consequence baseline."""
    rng = np.random.default_rng(0)
    score = rng.integers(0, 6, 300).astype(float)
    label = (rng.random(300) < 0.3).astype(float)
    assert evaluate.auroc(score, label) == pytest.approx(roc_auc_score(label, score))
    weight = rng.integers(0, 3, 300).astype(float)
    uniq, inverse = np.unique(score, return_inverse=True)
    rep = np.repeat(np.arange(300), weight.astype(int))
    assert evaluate.auroc_weighted(inverse, len(uniq), label, weight) == pytest.approx(
        roc_auc_score(label[rep], score[rep])
    )
    assert math.isnan(evaluate.auroc(score, np.zeros(300)))

    meta = pl.DataFrame(
        {
            "gene": [f"g{i}" for i in range(200)],
            "binary_label": [1 if i % 2 else 0 for i in range(200)],
            "consequence_tx": [
                "nonsense" if i % 2 else "synonymous_variant" for i in range(200)
            ],
        }
    )
    out = evaluate.consequence_baseline(meta)
    assert np.all(out[1::2] > 0.9) and np.all(out[::2] < 0.1)
    # Out-of-fold: flipping a singleton consequence gene cannot change its own prediction
    rare = pl.concat(
        [
            meta,
            pl.DataFrame(
                {"gene": ["g_rare"], "binary_label": [1], "consequence_tx": ["rare"]}
            ),
        ]
    )
    rare_flip = rare.with_columns(
        pl.when(pl.col("gene") == "g_rare")
        .then(0)
        .otherwise(pl.col("binary_label"))
        .alias("binary_label")
    )
    assert (
        evaluate.consequence_baseline(rare)[-1]
        == evaluate.consequence_baseline(rare_flip)[-1]
    )
