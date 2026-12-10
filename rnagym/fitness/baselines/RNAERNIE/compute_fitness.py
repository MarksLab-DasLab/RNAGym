#!/usr/bin/env python3
"""Score RNA-ERNIE with the shared masked-marginal engine.

RNA-ERNIE is a 12-layer ReLU BERT masked language model trained in PaddleNLP
with single-nucleotide tokens and a tied masked-LM head. This adapter loads the
official pinned Paddle checkpoint (``model_config.json`` and
``model_state.pdparams``) directly into PyTorch ``BertForMaskedLM`` in float32
for GPU-accelerated four-fill masked-marginal scoring.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from typing_extensions import override

from rnagym.config import ConfigFitness
from rnagym.fitness.baselines.masked_lm import MaskedLMAdapter, main

ALLOWED_PICKLE_GLOBALS = frozenset(
    {
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
    }
)
IGNORED_PDPARAMS_KEYS = frozenset(
    {
        "StructuredToParameterName@@",
        "ernie.pooler.dense.weight",
        "ernie.pooler.dense.bias",
    }
)
EXPECTED_MAX_POSITION_EMBEDDINGS = 513
DEFAULT_VOCAB_PATH = Path(__file__).with_name("src") / "vocab_1MER.txt"


class _NumpyUnpickler(pickle.Unpickler):
    """Restrict unpickling of ``model_state.pdparams`` to NumPy array primitives."""

    @override
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in ALLOWED_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(
                f"Disallowed pickle global in RNA-ERNIE checkpoint: {module}.{name}"
            )
        return super().find_class(module, name)


def load_pdparams(path: Path) -> dict[str, Any]:
    """Load a Paddle ``.pdparams`` archive without executing arbitrary globals."""
    if not path.is_file():
        raise FileNotFoundError(f"RNA-ERNIE weights file is missing: {path}")
    with path.open("rb") as handle:
        data = _NumpyUnpickler(handle).load()
    if not isinstance(data, dict):
        raise ValueError(f"Expected a dict in {path}, got {type(data).__name__}")
    return data


def load_vocab(vocab_path: Path = DEFAULT_VOCAB_PATH) -> dict[str, int]:
    """Read the single-nucleotide RNA-ERNIE vocabulary."""
    tokens = vocab_path.read_text().splitlines()
    if len(tokens) != len(set(tokens)):
        raise ValueError(f"Duplicate tokens in vocabulary: {vocab_path}")
    vocab = {token: index for index, token in enumerate(tokens)}
    required = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "A", "C", "G", "T"}
    missing = sorted(required - vocab.keys())
    if missing:
        raise ValueError(f"Vocabulary is missing tokens: {missing}")
    return vocab


def load_ernie_as_bert(checkpoint_dir: Path) -> Any:
    """Load RNA-ERNIE's Paddle checkpoint into an equivalent PyTorch BertForMaskedLM."""
    from transformers import BertConfig, BertForMaskedLM

    config_path = checkpoint_dir / "model_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"RNA-ERNIE config file is missing: {config_path}")
    raw_config = json.loads(config_path.read_text())
    if raw_config.get("init_class") != "ErnieForMaskedLM":
        raise ValueError(
            f"Unexpected RNA-ERNIE model class: {raw_config.get('init_class')!r}"
        )
    init_args = raw_config.get("init_args")
    if (
        not isinstance(init_args, list)
        or not init_args
        or not isinstance(init_args[0], dict)
    ):
        raise ValueError(f"Invalid init_args in {config_path}")
    ernie_cfg = init_args[0]
    if ernie_cfg.get("init_class") != "ErnieModel":
        raise ValueError(
            f"Unexpected RNA-ERNIE backbone class: {ernie_cfg.get('init_class')!r}"
        )
    if ernie_cfg.get("use_task_id", False):
        raise ValueError("RNA-ERNIE checkpoints with use_task_id=True are unsupported")

    hidden_size = int(ernie_cfg["hidden_size"])
    config = BertConfig(
        vocab_size=int(ernie_cfg["vocab_size"]),
        hidden_size=hidden_size,
        num_hidden_layers=int(ernie_cfg["num_hidden_layers"]),
        num_attention_heads=int(ernie_cfg["num_attention_heads"]),
        intermediate_size=int(ernie_cfg.get("intermediate_size", 4 * hidden_size)),
        hidden_act=str(ernie_cfg["hidden_act"]),
        hidden_dropout_prob=float(ernie_cfg["hidden_dropout_prob"]),
        attention_probs_dropout_prob=float(ernie_cfg["attention_probs_dropout_prob"]),
        max_position_embeddings=int(ernie_cfg["max_position_embeddings"]),
        type_vocab_size=int(ernie_cfg["type_vocab_size"]),
        initializer_range=float(ernie_cfg["initializer_range"]),
        layer_norm_eps=float(ernie_cfg.get("layer_norm_eps", 1e-12)),
        pad_token_id=int(ernie_cfg["pad_token_id"]),
    )

    raw = load_pdparams(checkpoint_dir / "model_state.pdparams")
    used_keys: set[str] = set()

    def take(key: str, *, transpose: bool = False) -> torch.Tensor:
        if key not in raw:
            raise ValueError(f"RNA-ERNIE checkpoint is missing parameter: {key}")
        used_keys.add(key)
        value = raw[key]
        if not isinstance(value, np.ndarray):
            raise ValueError(f"Expected ndarray for {key}, got {type(value).__name__}")
        if value.dtype != np.float32:
            raise ValueError(f"Expected float32 for {key}, got {value.dtype}")
        if not np.isfinite(value).all():
            raise FloatingPointError(f"Non-finite values in parameter {key}")
        array = value.T if transpose else value
        return torch.from_numpy(np.ascontiguousarray(array))

    state_dict: dict[str, torch.Tensor] = {
        "bert.embeddings.word_embeddings.weight": take(
            "ernie.embeddings.word_embeddings.weight"
        ),
        "bert.embeddings.position_embeddings.weight": take(
            "ernie.embeddings.position_embeddings.weight"
        ),
        "bert.embeddings.token_type_embeddings.weight": take(
            "ernie.embeddings.token_type_embeddings.weight"
        ),
        "bert.embeddings.LayerNorm.weight": take("ernie.embeddings.layer_norm.weight"),
        "bert.embeddings.LayerNorm.bias": take("ernie.embeddings.layer_norm.bias"),
    }

    for layer in range(config.num_hidden_layers):
        src = f"ernie.encoder.layers.{layer}"
        dst = f"bert.encoder.layer.{layer}"
        for paddle_name, bert_name in (
            ("q_proj", "query"),
            ("k_proj", "key"),
            ("v_proj", "value"),
        ):
            state_dict[f"{dst}.attention.self.{bert_name}.weight"] = take(
                f"{src}.self_attn.{paddle_name}.weight", transpose=True
            )
            state_dict[f"{dst}.attention.self.{bert_name}.bias"] = take(
                f"{src}.self_attn.{paddle_name}.bias"
            )
        state_dict[f"{dst}.attention.output.dense.weight"] = take(
            f"{src}.self_attn.out_proj.weight", transpose=True
        )
        state_dict[f"{dst}.attention.output.dense.bias"] = take(
            f"{src}.self_attn.out_proj.bias"
        )
        state_dict[f"{dst}.attention.output.LayerNorm.weight"] = take(
            f"{src}.norm1.weight"
        )
        state_dict[f"{dst}.attention.output.LayerNorm.bias"] = take(f"{src}.norm1.bias")
        state_dict[f"{dst}.intermediate.dense.weight"] = take(
            f"{src}.linear1.weight", transpose=True
        )
        state_dict[f"{dst}.intermediate.dense.bias"] = take(f"{src}.linear1.bias")
        state_dict[f"{dst}.output.dense.weight"] = take(
            f"{src}.linear2.weight", transpose=True
        )
        state_dict[f"{dst}.output.dense.bias"] = take(f"{src}.linear2.bias")
        state_dict[f"{dst}.output.LayerNorm.weight"] = take(f"{src}.norm2.weight")
        state_dict[f"{dst}.output.LayerNorm.bias"] = take(f"{src}.norm2.bias")

    decoder_weight = take("cls.predictions.decoder_weight")
    if not torch.equal(
        decoder_weight, state_dict["bert.embeddings.word_embeddings.weight"]
    ):
        raise ValueError("RNA-ERNIE decoder weight is not tied to word embeddings")
    decoder_bias = take("cls.predictions.decoder_bias")
    state_dict["cls.predictions.transform.dense.weight"] = take(
        "cls.predictions.transform.weight", transpose=True
    )
    state_dict["cls.predictions.transform.dense.bias"] = take(
        "cls.predictions.transform.bias"
    )
    state_dict["cls.predictions.transform.LayerNorm.weight"] = take(
        "cls.predictions.layer_norm.weight"
    )
    state_dict["cls.predictions.transform.LayerNorm.bias"] = take(
        "cls.predictions.layer_norm.bias"
    )
    state_dict["cls.predictions.decoder.weight"] = decoder_weight
    state_dict["cls.predictions.bias"] = decoder_bias
    state_dict["cls.predictions.decoder.bias"] = decoder_bias

    unexpected = sorted(set(raw.keys()) - used_keys - IGNORED_PDPARAMS_KEYS)
    if unexpected:
        raise ValueError(f"Unexpected parameters in RNA-ERNIE checkpoint: {unexpected}")

    model = BertForMaskedLM(config)
    model.load_state_dict(state_dict, strict=True)
    model.tie_weights()
    if (
        model.get_output_embeddings().weight.data_ptr()
        != model.get_input_embeddings().weight.data_ptr()
    ):
        raise ValueError("RNA-ERNIE decoder weight failed to tie to word embeddings")
    if (
        model.cls.predictions.decoder.bias.data_ptr()
        != model.cls.predictions.bias.data_ptr()
    ):
        raise ValueError("RNA-ERNIE decoder bias failed to tie to prediction bias")
    return model


class RNAErnieAdapter(MaskedLMAdapter):
    """RNA-ERNIE single-nucleotide tokenizer and masked-LM forward pass."""

    name = "RNA-ERNIE"
    bases = "ACGT"
    score_column = "rna_ernie_score"
    # Pretraining sequence length including [CLS] and [SEP] (510 nt budget);
    # model_config.json allocates 513 position embeddings.
    max_tokens = 512
    n_special_tokens = 2

    @staticmethod
    @override
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--checkpoint",
            dest="checkpoint_path",
            type=Path,
            default=ConfigFitness.CHECKPOINT_DIR / "rna-ernie/checkpoint_final",
            help="RNA-ERNIE checkpoint directory containing model_config.json and model_state.pdparams",
        )

    @override
    def load(self, args: argparse.Namespace) -> None:
        vocab = load_vocab(DEFAULT_VOCAB_PATH)
        model = load_ernie_as_bert(Path(args.checkpoint_path))
        if model.config.vocab_size != len(vocab):
            raise ValueError(
                f"{self.name} checkpoint vocab size {model.config.vocab_size} "
                f"disagrees with vocabulary length {len(vocab)}"
            )
        if model.config.max_position_embeddings != EXPECTED_MAX_POSITION_EMBEDDINGS:
            raise ValueError(
                f"{self.name} has {model.config.max_position_embeddings} positions, "
                f"expected {EXPECTED_MAX_POSITION_EMBEDDINGS}"
            )
        if model.config.pad_token_id != vocab["[PAD]"]:
            raise ValueError(
                f"{self.name} pad_token_id {model.config.pad_token_id} "
                f"disagrees with [PAD] index {vocab['[PAD]']}"
            )

        self.model = model.to(args.device).eval()
        self.device = args.device
        self.base_ids = {base: vocab[base] for base in self.bases}
        self.mask_id = vocab["[MASK]"]
        self.pad_id = vocab["[PAD]"]
        self.unk_id = vocab["[UNK]"]
        self.prefix_ids = [vocab["[CLS]"]]
        self.suffix_ids = [vocab["[SEP]"]]

    @override
    def logits_at(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        rows: torch.Tensor,
        cols: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits[rows, cols]


if __name__ == "__main__":
    main(RNAErnieAdapter())
