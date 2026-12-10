"""Reproduce fitness evaluation and model scoring on real assay variants."""

import math
import os
import shlex
import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from rnagym.config import ConfigFitness
from rnagym.fitness.tasks.model_registry import SCORE_COLS, resolve_source

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "fitness"
MODEL = os.environ.get("PIXI_ENVIRONMENT_NAME")


@pytest.fixture
def fitness_data(tmp_path, monkeypatch):
    """Write the fixture tables in the format used by the prediction commands."""
    for name, path in {
        "DATA_DIR": tmp_path,
        "ASSAY_DIR": tmp_path / "assays",
        "COMBINED_DIR": tmp_path / "merged",
        "LEADERBOARD_DIR": tmp_path / "leaderboard",
        "MSA_DIR": tmp_path / "msa",
        "PREDICTION_DIR": tmp_path / "predictions",
        "REFERENCE_FILE": FIXTURE_DIR / "reference.csv",
    }.items():
        monkeypatch.setattr(ConfigFitness, name, path)
    ConfigFitness.ASSAY_DIR.mkdir()
    for (name,), assay in pl.read_parquet(FIXTURE_DIR / "assays.parquet").group_by(
        "DMS_ID"
    ):
        assay.drop("DMS_ID").write_csv(ConfigFitness.ASSAY_DIR / f"{name}.csv")
    for (model, name), predictions in pl.read_parquet(
        FIXTURE_DIR / "predictions.parquet"
    ).group_by("model", "DMS_ID"):
        folder, column = resolve_source(SCORE_COLS, model)
        destination = ConfigFitness.PREDICTION_DIR / folder / f"{name}.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)
        predictions.select("mutant", pl.col("score").alias(column)).write_csv(
            destination
        )
    return tmp_path


def test_evmutation_scoring(fitness_data, monkeypatch) -> None:
    """Compare real MSA predictions with the native model's sequence energies."""
    if MODEL != "evmutation":
        pytest.skip("Run through the EVmutation environment")
    from rnagym.fitness.baselines.EVmutation import compute_fitness as scorer

    name = "Domingo_2018_tRNA"
    alignment = ConfigFitness.MSA_DIR / "by_assay" / f"{name}.a3m"
    alignment.parent.mkdir(parents=True)
    alignment.symlink_to((FIXTURE_DIR / alignment.name).resolve())
    alignment.with_suffix(".fa").write_text(
        "\n".join(alignment.read_text().splitlines()[:2]) + "\n"
    )
    models = []
    infer = scorer.infer_model

    def capture_model(config):
        model = infer(config)
        models.append(model)
        return model

    monkeypatch.setattr(scorer, "infer_model", capture_model)
    output = fitness_data / "scored"
    monkeypatch.setattr(
        sys, "argv", shlex.split(f"evmutation --output {output} --cpu 2")
    )
    scorer.main()
    model = models[0]
    assay = pl.read_csv(ConfigFitness.ASSAY_DIR / f"{name}.csv")
    result = pl.read_csv(output / f"{name}.csv")
    assert_frame_equal(result.select(assay.columns), assay)
    reference = pl.read_csv(ConfigFitness.REFERENCE_FILE)
    wt = reference.filter(pl.col("DMS_ID") == name)["RAW_CONSTRUCT_SEQ"][0]
    positions = model.index_list - 1
    covered = np.array(
        [
            all(i in positions for i, (a, b) in enumerate(zip(wt, sequence)) if a != b)
            for sequence in assay["sequence"]
        ]
    )
    np.testing.assert_array_equal(result[scorer.SCORE_COLUMN].is_not_null(), covered)
    sequences = [wt, *assay.filter(pl.Series(covered))["sequence"]]
    energies = model.hamiltonians(
        ["".join(s[i] for i in positions).replace("U", "T") for s in sequences]
    )[:, 0]
    np.testing.assert_allclose(
        result.filter(pl.Series(covered))[scorer.SCORE_COLUMN],
        energies[1:] - energies[0],
        atol=1e-6,
        rtol=1e-6,
    )


def test_fitness_workflow(fitness_data) -> None:
    """Reproduce both leaderboards from released predictions for every model."""
    if MODEL not in {None, "default"}:
        pytest.skip("Run the shared workflow in the default environment")
    from rnagym.fitness.tasks import (
        leaderboard,
        merge_scoring_files,
        performance_fitness,
    )

    merge_scoring_files.main([])
    leaderboard.main([])
    # The caution on an assay's binary labels reaches both assay-level reports
    reports = fitness_data / "reports"
    performance_fitness.main(performance_fitness.parse_args(["--output", str(reports)]))
    for path in (
        reports / "assay_level_results.csv",
        reports / "evmutation" / "assay_level_results.csv",
    ):
        flagged = pl.read_csv(path).filter(
            pl.col("DMS_binarization_flag").is_not_null()
        )
        assert set(flagged["DMS_ID"]) == {"Peri_2022_ribozyme"}
    for actual, expected in (
        ("leaderboard_signed_3ncRNA.csv", "leaderboard.csv"),
        ("leaderboard_evmutation.csv", "comparison.csv"),
        ("evmutation_coverage.csv", "coverage.csv"),
        ("leaderboard_by_mutation_count.csv", "by_mutation_count.csv"),
    ):
        assert_frame_equal(
            pl.read_csv(ConfigFitness.LEADERBOARD_DIR / actual),
            pl.read_csv(FIXTURE_DIR / expected),
            check_exact=False,
            rel_tol=0,
            abs_tol=1e-12,
        )
    assert (ConfigFitness.LEADERBOARD_DIR / "README.md").read_text() == (
        FIXTURE_DIR / "leaderboard.md"
    ).read_text()
    for source in ConfigFitness.ASSAY_DIR.glob("*.csv"):
        assay = pl.read_csv(source).drop_nulls("mutant")
        merged = pl.read_csv(ConfigFitness.COMBINED_DIR / source.name)
        assert_frame_equal(merged.select(assay.columns), assay)


def test_binarized_metrics() -> None:
    """Label at the assay cutoff and call as many variants functional as it does."""
    from itertools import permutations

    from sklearn.metrics import matthews_corrcoef, roc_auc_score

    from rnagym.fitness.tasks.performance_fitness import (
        calculate_metrics,
        mcc_at_prevalence,
    )

    # Two of ten variants reach the cutoff; a score equal to it is functional
    assay = np.array([0.01, 0.02, 0.0, 0.025, 0.01, 0.02, 0.5, 0.0, 0.026, 0.01])
    functional = assay >= 0.026
    perfect = calculate_metrics(assay, assay, 0.026)
    assert perfect["AUC"] == 1.0
    # A median split would cap this perfect ranking far below 1
    assert perfect["MCC"] == 1.0
    assert matthews_corrcoef(functional, assay > np.median(assay)) < 0.6
    noisy = assay + np.array([0.4, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert calculate_metrics(assay, noisy, 0.026)["AUC"] == roc_auc_score(
        functional, noisy
    )
    # A constant score ranks nothing
    assert calculate_metrics(assay, np.zeros(10), 0.026)["MCC"] == pytest.approx(0)

    # Scores tied at the boundary average over every order of the tied variants
    labels = np.array([1, 1, 0, 1, 0, 0, 0], dtype=bool)
    scores = np.array([3.0, 2.0, 2.0, 2.0, 2.0, 1.0, 0.0])
    tied = np.flatnonzero(scores == 2.0)
    orders = []
    for order in permutations(tied):
        calls = scores > 2.0
        calls[list(order[: labels.sum() - calls.sum()])] = True
        orders.append(matthews_corrcoef(labels, calls))
    np.testing.assert_allclose(mcc_at_prevalence(labels, scores), np.mean(orders))

    # One class only, as in a mutation depth subset: AUC and MCC are undefined
    dead = assay[assay < 0.026]
    one_class = calculate_metrics(dead, dead, 0.026)
    assert np.isnan(one_class["AUC"]) and np.isnan(one_class["MCC"])
    assert np.isfinite(one_class["Spearman"])

    reference = pl.read_csv(
        Path(__file__).parents[1] / "data" / "fitness" / "reference_sheet_final.csv"
    )
    assert (
        reference["DMS_binarization_cutoff"]
        .cast(pl.Float64)
        .is_finite()
        .fill_null(False)
        .all()
    )
    assert set(reference["DMS_binarization_method"]) == {"manual", "median"}
    assert reference["DMS_binarization_basis"].is_not_null().all()


def test_mutation_count_spearman() -> None:
    """Rank within each mutation count, skip small or flat counts, never pool them."""
    from rnagym.fitness.tasks.performance_fitness import (
        aggregate_by_mutation_count,
        mutation_count_rows,
    )

    singles = [f"A{i}G" for i in range(1, 31)]
    doubles = [f"A{i}G,C{i + 40}U" for i in range(1, 31)]
    triples = [f"A{i}G,C{i + 40}U,G{i + 80}A" for i in range(1, 30)]
    flat = [f"A{i}G,C{i + 40}U,G{i + 80}A,U{i + 120}C" for i in range(1, 31)]
    data = pl.DataFrame(
        {
            # The wild type has no mutation and is never ranked
            "mutant": [None, *singles, *doubles, *triples, *flat],
            "DMS_score": [99, *range(30), *range(30), *range(29), *[1.0] * 30],
            # Ordered within singles, reversed within doubles
            "ordered_score": [
                99,
                *range(30),
                *range(30, 0, -1),
                *range(29),
                *range(30),
            ],
            "count_score": [0] + [-1] * 30 + [-2] * 30 + [-3] * 29 + [-4] * 30,
        },
        schema_overrides={"DMS_score": pl.Float64},
    )
    rows = pl.DataFrame(
        mutation_count_rows(
            "assay", "Ribozyme", "molecule", data, ["ordered_score", "count_score"]
        )
    )
    # 29 triples are too few, and the quadruples never vary in fitness
    assert sorted(rows["Mutations"].unique()) == [1, 2]
    assert rows.filter(pl.col("Mutations") == 1)["Variants"].unique().to_list() == [30]
    spearman = {
        (r["Model"], r["Mutations"]): r["Spearman"] for r in rows.iter_rows(named=True)
    }
    assert spearman == {
        ("ordered_score", 1): 1.0,
        ("ordered_score", 2): -1.0,
        ("count_score", 1): 0.0,
        ("count_score", 2): 0.0,
    }

    # Assays of one molecule are averaged before molecules are
    assays = pl.DataFrame(
        {
            "DMS_ID": ["a", "b", "c"],
            "RNA_TYPE": ["Ribozyme"] * 3,
            "MOLECULE_ID": ["x", "x", "y"],
            "Model": ["m"] * 3,
            "Mutations": [1] * 3,
            "Spearman": [0.2, 0.4, 0.9],
            "Variants": [30] * 3,
        }
    )
    table = aggregate_by_mutation_count(assays)
    assert table["Molecules"].to_list() == [2]
    np.testing.assert_allclose(table["Spearman_Mean"], [0.6])

    # An assay with no eligible count adds no rows, and no rows aggregate to none
    assert (
        mutation_count_rows("assay", "Ribozyme", "molecule", data[:20], ["count_score"])
        == []
    )
    assert aggregate_by_mutation_count(assays.clear()).is_empty()


def test_genslm_scoring(fitness_data) -> None:
    """Compare checkpoint predictions and padded batches with native causal losses."""
    if MODEL != "genslm":
        pytest.skip("Run through the GenSLM environment")
    import genslm
    import torch

    from rnagym.fitness.baselines.GenSLM import compute_fitness as scorer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = genslm.GenSLM(
        "genslm_2.5B_patric",
        model_cache_dir=str(ConfigFitness.CHECKPOINT_DIR / "genslm/2.5B"),
    )
    output = fitness_data / "scored"
    scorer.main(
        scorer.parse_args(shlex.split(f"--output {output}")),
        lambda *args, **kwargs: model,
    )
    sequences, expected, observed = [], [], []
    for source in sorted(ConfigFitness.ASSAY_DIR.glob("*.csv")):
        assay = pl.read_csv(source).drop_nulls("mutant")
        result = pl.read_csv(output / source.name)
        assert_frame_equal(result.select(assay.columns), assay)
        sequence = assay["sequence"][0].replace("U", "T")
        encoded = genslm.SequenceDataset(
            [sequence], (len(sequence) + 2) // 3, model.tokenizer, verbose=False
        )[0]
        with torch.inference_mode():
            loss = model(
                encoded["input_ids"][None].to(device),
                encoded["attention_mask"].to(device),
            ).loss.item()
        sequences.append(sequence)
        expected.append(-loss)
        observed.append(result["logit_scores"][0])
    np.testing.assert_allclose(observed, expected, atol=1e-5, rtol=1e-6)
    np.testing.assert_allclose(
        scorer.sequence_log_likelihoods(model, sequences, device),
        expected,
        atol=1e-5,
        rtol=1e-6,
    )


def test_substitution_scoring(fitness_data) -> None:
    """Reproduce released baseline scores and recompute them one variant at a time."""
    if MODEL not in {None, "default"}:
        pytest.skip("Run the substitution baselines in the default environment")
    from rnagym.fitness.baselines.substitution import compute_fitness as scorer

    for bad in (["ACG", "UACGU"], ["ACGN"], [""]):
        with pytest.raises(ValueError, match="assay rows"):
            scorer.check_sequences("assay", "ACGU", pl.Series(bad, dtype=pl.String))
    scorer.main([])
    matrix, scale = scorer.load_matrix()
    pairs = [a + b for a in "ACGU" for b in "ACGU"] + [f"{a}N" for a in "ACGU"]
    index = {pair: i for i, pair in enumerate(pairs)}

    def dinucleotides(sequence: str) -> list[int]:
        padded = sequence.upper().replace("T", "U") + "N"
        return [index[padded[i : i + 2]] for i in range(len(sequence))]

    released = pl.read_parquet(FIXTURE_DIR / "predictions.parquet")
    reference = pl.read_csv(ConfigFitness.REFERENCE_FILE)
    for name, wild_type in reference.select("DMS_ID", "RAW_CONSTRUCT_SEQ").iter_rows():
        assay = pl.read_csv(ConfigFitness.ASSAY_DIR / f"{name}.csv").drop_nulls(
            "mutant"
        )
        wt = dinucleotides(wild_type)
        expected = {
            "RNA-2Di": [
                scale
                * sum(matrix[a, b] - matrix[a, a] for a, b in zip(wt, dinucleotides(s)))
                for s in assay["sequence"]
            ],
            "mutation_count": -assay["mutant"].str.count_matches(",").cast(int) - 1,
        }
        for model, values in expected.items():
            folder, column = resolve_source(SCORE_COLS, model)
            path = ConfigFitness.PREDICTION_DIR / folder / f"{name}.csv"
            scored = pl.read_csv(path).drop_nulls("mutant")[column]
            np.testing.assert_allclose(scored, values, rtol=0, atol=1e-9)
            np.testing.assert_array_equal(
                scored,
                released.filter(
                    (pl.col("model") == model) & (pl.col("DMS_ID") == name)
                )["score"],
            )


def test_vienna_scoring(fitness_data) -> None:
    """Reproduce all fixture ViennaRNA scores without MSAs and verify edge cases."""
    if MODEL != "vienna":
        pytest.skip("Run through the ViennaRNA environment")
    import RNA

    from rnagym.fitness.baselines.ViennaRNA import compute_fitness as scorer

    assert not ConfigFitness.MSA_DIR.exists()
    folder, column = resolve_source(SCORE_COLS, "ViennaRNA")
    shutil.rmtree(ConfigFitness.PREDICTION_DIR / folder)

    scorer.main(["--cpu", "2"])

    released = pl.read_parquet(FIXTURE_DIR / "predictions.parquet")
    reference = pl.read_csv(ConfigFitness.REFERENCE_FILE)
    for name in reference["DMS_ID"]:
        assay = pl.read_csv(ConfigFitness.ASSAY_DIR / f"{name}.csv")
        result = pl.read_csv(ConfigFitness.PREDICTION_DIR / folder / f"{name}.csv")
        assert_frame_equal(result.select(assay.columns), assay)
        np.testing.assert_array_equal(
            result.drop_nulls("mutant")[column],
            released.filter(
                (pl.col("model") == "ViennaRNA") & (pl.col("DMS_ID") == name)
            )["score"],
        )

    # Wild-type row in Andreasson scores positive zero
    andreasson = pl.read_csv(
        ConfigFitness.PREDICTION_DIR / folder / "Andreasson_2020_ribozyme.csv"
    )
    wt_score = float(andreasson.filter(pl.col("mutant").is_null())[column][0])
    assert wt_score == 0.0 and math.copysign(1.0, wt_score) > 0.0

    # Compare Domingo scores against native RNA.pr_energy on the sampled ensemble
    domingo = "Domingo_2018_tRNA"
    domingo_wt = (
        reference.filter(pl.col("DMS_ID") == domingo)["RAW_CONSTRUCT_SEQ"][0]
        .upper()
        .replace("T", "U")
    )
    domingo_assay = pl.read_csv(ConfigFitness.ASSAY_DIR / f"{domingo}.csv")
    RNA.init_rand(1)
    wt_fc = RNA.fold_compound(domingo_wt, RNA.md(uniq_ML=1))
    wt_fc.pf()
    samples = wt_fc.pbacktrack(scorer.N_SAMPLES)
    wt_pr = wt_fc.pr_energy(
        sum(wt_fc.eval_structure(s) for s in samples) / len(samples)
    )
    expected = []
    for seq in domingo_assay["sequence"]:
        rna_seq = seq.upper().replace("T", "U")
        fc = RNA.fold_compound(rna_seq)
        fc.pf()
        mean_e = sum(
            fc.eval_structure(scorer._open_mismatches(rna_seq, s, scorer._pairs(s)))
            for s in samples
        ) / len(samples)
        expected.append(min(0.0, float(np.log(fc.pr_energy(mean_e) / wt_pr))))
    scored_domingo = pl.read_csv(
        ConfigFitness.PREDICTION_DIR / folder / f"{domingo}.csv"
    )
    np.testing.assert_allclose(scored_domingo[column], expected, rtol=0, atol=1e-5)

    # Partition-function overflow rescales cleanly instead of clipping sentinel to 0.0
    gc_wt = "GC" * 200
    gc_mut = gc_wt[:100] + "A" + gc_wt[101:]
    gc_scores = scorer.score_rna(gc_wt, [gc_wt, gc_mut], cpu=1)
    assert gc_scores[0] == 0.0 and np.isfinite(gc_scores[1]) and gc_scores[1] < 0.0


def test_rna_ernie_scoring(fitness_data, monkeypatch) -> None:
    """Validate RNA-ERNIE Paddle-to-PyTorch loader and four-fill masked-marginal parity."""
    if MODEL != "rna-ernie":
        pytest.skip("Run through the RNA-ERNIE environment")
    import pickle

    import torch

    from rnagym.fitness.baselines.RNAERNIE import compute_fitness as scorer

    # Restricted unpickler refuses arbitrary globals
    bad_pickle = fitness_data / "bad.pdparams"
    bad_pickle.write_bytes(b"\x80\x04cbuiltins\neval\n.")
    with pytest.raises(pickle.UnpicklingError, match="Disallowed pickle global"):
        scorer.load_pdparams(bad_pickle)

    ckpt = ConfigFitness.CHECKPOINT_DIR / "rna-ernie/checkpoint_final"

    # Real checkpoint: score Pitt (single mutants) and Tome GFP (multi-mutants)
    reference = pl.read_csv(ConfigFitness.REFERENCE_FILE).with_row_index("row_id")
    pitt_row = int(
        reference.filter(pl.col("DMS_ID") == "Pitt_2010_ribozyme")["row_id"][0]
    )
    gfp_row = int(
        reference.filter(pl.col("DMS_ID") == "Tome_2014_GFP_aptamer")["row_id"][0]
    )
    output = fitness_data / "rna_ernie_scored"
    monkeypatch.setattr(
        sys,
        "argv",
        shlex.split(
            f"rna_ernie --rows {pitt_row},{gfp_row} --output {output} --checkpoint {ckpt}"
        ),
    )
    scorer.main(scorer.RNAErnieAdapter())

    pitt = pl.read_csv(output / "Pitt_2010_ribozyme.csv")
    for strat in ("mask_fill", "mut_fill", "match_fill"):
        np.testing.assert_allclose(
            pitt["rna_ernie_score_wt_fill"],
            pitt[f"rna_ernie_score_{strat}"],
            rtol=0,
            atol=1e-6,
        )

    # Independent one-context-at-a-time verification on Tome GFP multi-mutants
    # and padding invariance vs right-padding to 512 tokens
    vocab = scorer.load_vocab()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = scorer.load_ernie_as_bert(ckpt).to(device).eval()

    gfp_wt = (
        reference.filter(pl.col("DMS_ID") == "Tome_2014_GFP_aptamer")[
            "RAW_CONSTRUCT_SEQ"
        ][0]
        .upper()
        .replace("U", "T")
    )
    gfp = pl.read_csv(output / "Tome_2014_GFP_aptamer.csv")

    def log_probs_for(seq: list[int]) -> np.ndarray:
        ids = torch.tensor(
            [[vocab["[CLS]"], *seq, vocab["[SEP]"]]], dtype=torch.long, device=device
        )
        mask = torch.ones_like(ids)
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=mask).logits[0]
            return torch.log_softmax(logits.float(), dim=-1).cpu().numpy()

    # Check padding invariance against 512-token right-padded input
    wt_tokens = [vocab[b] for b in gfp_wt]
    unpad_ids = torch.tensor(
        [[vocab["[CLS]"], *wt_tokens, vocab["[SEP]"]]], dtype=torch.long, device=device
    )
    pad_len = 512 - unpad_ids.shape[1]
    pad_ids = torch.cat(
        [
            unpad_ids,
            torch.full((1, pad_len), vocab["[PAD]"], dtype=torch.long, device=device),
        ],
        dim=1,
    )
    pad_mask = torch.cat(
        [
            torch.ones_like(unpad_ids),
            torch.zeros((1, pad_len), dtype=torch.long, device=device),
        ],
        dim=1,
    )
    with torch.inference_mode():
        unpad_logits = model(
            input_ids=unpad_ids, attention_mask=torch.ones_like(unpad_ids)
        ).logits[0]
        pad_logits = model(input_ids=pad_ids, attention_mask=pad_mask).logits[
            0, : unpad_ids.shape[1]
        ]
    np.testing.assert_allclose(
        unpad_logits.cpu().numpy(), pad_logits.cpu().numpy(), atol=1e-4, rtol=0
    )

    # Verify all four fill strategies on the first 5 Tome GFP variants
    for row in gfp.head(5).iter_rows(named=True):
        muts = []
        for token in row["mutant"].upper().replace("U", "T").split(","):
            muts.append((int(token[1:-1]) - 1, token[0], token[-1]))
        mt_tokens = list(wt_tokens)
        for pos, _, mt_b in muts:
            mt_tokens[pos] = vocab[mt_b]

        wt_s = mask_s = mut_s = match_s = 0.0
        joint = list(wt_tokens)
        for pos, _, _ in muts:
            joint[pos] = vocab["[MASK]"]
        lp_joint = log_probs_for(joint)

        for pos, wt_b, mt_b in muts:
            w_ctx = list(wt_tokens)
            w_ctx[pos] = vocab["[MASK]"]
            lp_w = log_probs_for(w_ctx)[pos + 1]

            m_ctx = list(mt_tokens)
            m_ctx[pos] = vocab["[MASK]"]
            lp_m = log_probs_for(m_ctx)[pos + 1]

            wi, mi = vocab[wt_b], vocab[mt_b]
            wt_s += float(lp_w[mi] - lp_w[wi])
            mask_s += float(lp_joint[pos + 1, mi] - lp_joint[pos + 1, wi])
            mut_s += float(lp_m[mi] - lp_m[wi])
            match_s += float(lp_m[mi] - lp_w[wi])

        np.testing.assert_allclose(
            [
                row["rna_ernie_score_wt_fill"],
                row["rna_ernie_score_mask_fill"],
                row["rna_ernie_score_mut_fill"],
                row["rna_ernie_score_match_fill"],
            ],
            [wt_s, mask_s, mut_s, match_s],
            atol=1e-4,
            rtol=0,
        )
