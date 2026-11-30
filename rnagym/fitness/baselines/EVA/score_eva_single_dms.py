#!/usr/bin/env python3
"""Score RNAGym assays with EVA's causal log likelihood.

EVA is a decoder-only mixture-of-experts RNA language model. This follows the
authors' zero-shot fitness protocol for their 1.4B benchmark (``reproduce_milena``
in the EVA repository): no RNA type or lineage conditioning, the prompt
``<bos>5{sequence}3<eos>``, BF16, one sequence per forward pass, and the summed
log likelihood of the sequence tokens, leaving out the ``5``, ``3`` and ``<eos>``
targets. Every assay holds one sequence length, so the sum ranks variants exactly
as the per-token mean would.

In BF16 a sequence's score depends on the other sequences in its batch: the
matrix products and the grouping of tokens by expert change with the batch, by up
to 1 nat on a 425 nt construct. Scoring each sequence alone makes its score depend
on its own sequence only, and matches the authors' runner exactly on the same GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

from rnagym.config import ConfigFitness
from rnagym.fitness.data import read_assay, read_reference, write_csv_atomically
from rnagym.fitness.tasks.model_registry import checkpoint_revision

REPOSITORY = "GENTEL-Lab/EVA"
# Registry name and Hub folder of each released checkpoint
CHECKPOINTS = {
    "eva_21m": "EVA_21M",
    "eva_145m": "EVA_145M",
    "eva_437m": "EVA_437M",
    "eva_1.4b_glm": "EVA_1.4B_GLM",
    "eva_1.4b_clm": "EVA_1.4B_CLM",
}
BASES = "ACGU"
VOCAB_SIZE = 114


def main() -> None:
    """Run the EVA scoring command."""
    run(parse_args())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Score assays with EVA")
    parser.add_argument(
        "--rows", default="all", help="Reference rows: all (default), 12 or 0-8,12"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model", dest="model_name", choices=tuple(CHECKPOINTS), default="eva_1.4b_clm"
    )
    parser.add_argument(
        "--checkpoint", dest="local_path", type=Path, help="Local checkpoint folder"
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def checkpoint_folder(model_name: str) -> Path:
    """Fetch one checkpoint folder from the pinned Hub revision."""
    from huggingface_hub import snapshot_download

    folder = CHECKPOINTS[model_name]
    root = snapshot_download(
        REPOSITORY,
        revision=checkpoint_revision(REPOSITORY),
        allow_patterns=[f"{folder}/*"],
    )
    return Path(root) / folder


def load_model(folder: Path, device: str) -> tuple[Any, Any]:
    """Build EVA as the authors' historical runner does and load it strictly."""
    from eva.causal_lm import EvaForCausalLM
    from eva.config import EvaConfig
    from eva.lineage_tokenizer import LineageRNATokenizer

    tokenizer = LineageRNATokenizer.from_pretrained(str(folder))
    config = EvaConfig(
        tokenizer=tokenizer, **json.loads((folder / "config.json").read_text())
    )
    # One process holds every expert
    config.moe_world_size = 1
    config.bf16 = True
    weights = torch.load(
        folder / "model_weights.pt", map_location="cpu", weights_only=True
    )
    if "model" in weights and isinstance(weights["model"], dict):
        weights = weights["model"]
    elif "state_dict" in weights:
        weights = weights["state_dict"]
    vocab_size = weights["model.embed_tokens.weight"].shape[0]
    if vocab_size != VOCAB_SIZE or tokenizer.vocab_size != VOCAB_SIZE:
        raise ValueError(
            f"Expected {VOCAB_SIZE} tokens, found {vocab_size} embeddings "
            f"and {tokenizer.vocab_size} in the tokenizer"
        )
    config.vocab_size = vocab_size
    model = EvaForCausalLM(config).bfloat16()
    model.load_state_dict(weights, strict=True)
    del weights
    return model.to(device).eval(), tokenizer


class Encoder:
    """Token ids of ``<bos>5{sequence}3<eos>`` for ACGU sequences."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        ids = {
            token: tokenizer.token_to_id(token)
            for token in ("<bos>", "5", "3", "<eos>")
        }
        ids.update((base, tokenizer.token_to_id(base)) for base in BASES)
        if None in ids.values() or len(set(ids.values())) != len(ids):
            raise ValueError(f"EVA tokenizer lacks distinct prompt tokens: {ids}")
        self.prefix = [ids["<bos>"], ids["5"]]
        self.suffix = [ids["3"], ids["<eos>"]]
        # The 5, 3 and <eos> targets are left out of the likelihood
        self.excluded = torch.tensor([ids["5"], ids["3"], ids["<eos>"]])
        self.lookup = np.full(256, -1, dtype=np.int64)
        for base in BASES:
            self.lookup[ord(base)] = ids[base]

    def prompt(self, sequence: str) -> str:
        """Return the authors' unconditioned prompt."""
        return f"<bos>5{sequence}3<eos>"

    def encode(self, sequences: Sequence[str]) -> np.ndarray:
        """Encode equal-length ACGU sequences into one token matrix."""
        codes = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)
        body = self.lookup[codes].reshape(len(sequences), -1)
        if (body < 0).any():
            raise ValueError("Sequences must contain only A, C, G and U")
        rows = len(sequences)
        return np.hstack(
            [
                np.tile(self.prefix, (rows, 1)),
                body,
                np.tile(self.suffix, (rows, 1)),
            ]
        )

    def check(self, sequence: str) -> None:
        """Require the vectorised ids to match the authors' tokenizer."""
        expected = self.tokenizer.encode(self.prompt(sequence))
        actual = self.encode([sequence])[0].tolist()
        if actual != expected:
            raise ValueError(f"Token ids differ from the EVA tokenizer for {sequence}")


@torch.inference_mode()
def score_batch(
    model: Any, input_ids: torch.Tensor, excluded: torch.Tensor
) -> torch.Tensor:
    """Sum next-token log probabilities over the sequence targets."""
    rows, length = input_ids.shape
    position_ids = torch.arange(length, device=input_ids.device).expand(rows, length)
    sequence_ids = torch.zeros_like(input_ids)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(
            input_ids=input_ids,
            position_ids=position_ids,
            sequence_ids=sequence_ids,
            use_cache=False,
        ).logits
    if not torch.isfinite(logits).all():
        raise FloatingPointError("EVA returned nonfinite logits")
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    targets = input_ids[:, 1:]
    target_log_probs = log_probs[:, :-1].gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    keep = ~torch.isin(targets, excluded.to(targets.device))
    return (target_log_probs.double() * keep).sum(dim=-1)


def score_sequences(
    model: Any, encoder: Encoder, sequences: Sequence[str], device: str
) -> np.ndarray:
    """Score equal-length sequences one per forward pass."""
    tokens = torch.from_numpy(encoder.encode(sequences)).to(device)
    scores = [score_batch(model, row[None], encoder.excluded) for row in tokens]
    return torch.cat(scores).cpu().numpy()


def run(args: argparse.Namespace) -> None:
    """Load EVA once and score all requested assays."""
    dms_ids = read_reference(ConfigFitness.REFERENCE_FILE, args.rows)[
        "DMS_ID"
    ].to_list()
    args.output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("EVA's MegaBlocks experts require CUDA")

    folder = args.local_path or checkpoint_folder(args.model_name)
    print(f"Loading {args.model_name} from {folder}")
    model, tokenizer = load_model(folder, args.device)
    encoder = Encoder(tokenizer)

    failures = []
    for dms_id in dms_ids:
        try:
            score_assay(model, encoder, args, dms_id)
        except Exception as error:
            if len(dms_ids) == 1:
                raise
            print(f"{dms_id} failed: {error}", file=sys.stderr)
            failures.append(dms_id)
    if failures:
        raise RuntimeError(f"Failed assays: {', '.join(failures)}")


def score_assay(
    model: Any, encoder: Encoder, args: argparse.Namespace, dms_id: str
) -> float:
    """Score one assay, write its prediction table, and return Spearman rho."""
    data = read_assay(ConfigFitness.ASSAY_DIR / f"{dms_id}.csv")
    raw_sequences = data["sequence"]
    if raw_sequences.is_null().any():
        raise ValueError(f"{dms_id} has missing sequences")
    sequences = [value.strip().upper().replace("T", "U") for value in raw_sequences]
    lengths = {len(sequence) for sequence in sequences}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError(
            f"{dms_id} needs one nonzero sequence length: {sorted(lengths)}"
        )
    encoder.check(sequences[0])
    print(f"{dms_id}: scoring {len(sequences)} sequences of length {lengths.pop()}")

    scores = score_sequences(model, encoder, sequences, args.device)
    if scores.shape != (len(sequences),) or not np.isfinite(scores).all():
        raise FloatingPointError(f"{dms_id} returned missing or nonfinite scores")

    assay_scores = data["DMS_score"].cast(pl.Float64, strict=False).to_numpy()
    if not np.isfinite(assay_scores).all():
        raise ValueError(f"{dms_id} contains missing or nonfinite DMS scores")

    score_column = f"{args.model_name}_score"
    data = data.with_columns(pl.Series(score_column, scores))
    if len(data) < 2:
        correlation = pvalue = float("nan")
    else:
        result = spearmanr(assay_scores, scores)
        correlation, pvalue = result.statistic, result.pvalue

    output_file = args.output / f"{dms_id}.csv"
    write_csv_atomically(data, output_file)
    print(f"{dms_id}: Spearman={correlation:.3f} p={pvalue:.2e} -> {output_file}")
    return correlation


if __name__ == "__main__":
    main()
