"""Checkpoints scored on the clinical benchmark, with their context caps, and
the PhyloP conservation tracks evaluated next to them.

``cap`` is the context in nucleotides: each model's own position limit after
special tokens, or the benchmark ceiling of 10,101 (the pre-mRNA window) for
models without one. Local weights are read where the fitness benchmark's
``fetch-weight.sh`` writes them; Hub checkpoints use the pinned revisions of
``model_registry``.
"""

from __future__ import annotations

from pathlib import Path

from rnagym.config import ConfigClinical

CEILING = 10_101

_CHECKPOINTS = ConfigClinical.CHECKPOINT_DIR
_BASELINES = "rnagym.fitness.baselines"
_AIDO = (f"{_BASELINES}.AIDO_RNA.score_aido_rna_single_dms", "AIDORNAAdapter")
_NTV3 = (f"{_BASELINES}.Nucleotide_Transformer.compute_fitness", "NTv3Adapter")

# key: (module, adapter class, load arguments, cap, max batch tokens or None). Load
# arguments keep the types the adapters expect: RNAGenesis joins paths to its
# directory
MASKED: dict[str, tuple[str, str, dict[str, str | Path], int, int | None]] = {
    "rna_fm": (
        f"{_BASELINES}.RNA_FM.score_rna_fm_single_dms",
        "RNAFMAdapter",
        {
            "checkpoint_path": str(
                _CHECKPOINTS / "rna-fm/hub/checkpoints/RNA-FM_pretrained.pth"
            )
        },
        1_022,
        None,
    ),
    "rinalmo": (
        f"{_BASELINES}.RiNALMo.score_rinalmo_single_dms",
        "RiNALMoAdapter",
        {"checkpoint_path": str(_CHECKPOINTS / "rinalmo/rinalmo_giga_pretrained.pt")},
        1_022,
        None,
    ),
    "rnagenesis": (
        f"{_BASELINES}.RNAGenesis.score_rnagenesis_single_dms",
        "RNAGenesisAdapter",
        {"model_name": _CHECKPOINTS / "rnagenesis"},
        2_048,  # config seq_length; the adapter adds no special tokens
        None,
    ),
    "aido_rna_1m": (
        *_AIDO,
        {"model_name": "genbio-ai/AIDO.RNA-1M-MARS"},
        1_022,
        221_184,
    ),
    "aido_rna_25m": (
        *_AIDO,
        {"model_name": "genbio-ai/AIDO.RNA-25M-MARS"},
        1_022,
        221_184,
    ),
    "aido_rna_300m": (
        *_AIDO,
        {"model_name": "genbio-ai/AIDO.RNA-300M-MARS"},
        1_022,
        147_456,
    ),
    "aido_rna_650m": (
        *_AIDO,
        {"model_name": "genbio-ai/AIDO.RNA-650M"},
        1_022,
        98_304,
    ),
    "aido_rna": (*_AIDO, {"model_name": "genbio-ai/AIDO.RNA-1.6B"}, 1_022, 49_152),
    "ntv3_8m": (*_NTV3, {"model_name": "InstaDeepAI/NTv3_8M_pre"}, CEILING, None),
    "ntv3_100m": (*_NTV3, {"model_name": "InstaDeepAI/NTv3_100M_pre"}, CEILING, None),
    "ntv3_650m": (*_NTV3, {"model_name": "InstaDeepAI/NTv3_650M_pre"}, CEILING, None),
    "orthrus": (
        f"{_BASELINES}.Orthrus.score_orthrus_single_dms",
        "OrthrusAdapter",
        {"model_name": "antichronology/orthrus-mlm-6-track"},
        CEILING,
        None,
    ),
}

# key: (cap, tokens per batch). Evo 2 scores are per-token means, small numbers,
# and FP8 results depend on batch shape: windows batched together moved scores
# by up to 0.009 against the same window scored alone. So every window is scored
# alone (a budget of 1 token gives one window per batch).
EVO2: dict[str, tuple[int, int]] = {
    "evo2_1b_base": (8_192, 1),
    "evo2_7b": (CEILING, 1),
    "evo2_20b": (CEILING, 1),
    "evo2_40b": (CEILING, 1),
}

# Every scored checkpoint, in the order of the published evaluation
MODELS = (*MASKED, *EVO2)

_UCSC = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38"
# PhyloP tracks of UCSC's hg38 browser, the four the Evo 2 paper compared against.
# key: (URL, md5, chromosomes the track lacks). UCSC's 241-way md5sum.txt lists the
# file as hg38.cactus241way.phyloP.bw. Its 470-way md5sum.txt predates the track's
# regeneration in 2023, so that md5 is of the current file, the same in two
# independent downloads.
PHYLOP: dict[str, tuple[str, str, frozenset[str]]] = {
    "phylop100way": (
        f"{_UCSC}/phyloP100way/hg38.phyloP100way.bw",
        "43858006bdf98145b6fd239490bd0478",
        frozenset(),
    ),
    "phylop241way": (
        f"{_UCSC}/cactus241way/cactus241way.phyloP.bw",
        "fffa7057e9afa1e177090108775d6418",
        frozenset({"chrM"}),
    ),
    "phylop447way": (
        f"{_UCSC}/phyloP447way/hg38.phyloP447way.bw",
        "b2d78ac39dab04dd5e89460eb1cfa63b",
        frozenset(),
    ),
    "phylop470way": (
        f"{_UCSC}/phyloP470way/hg38.phyloP470way.bw",
        "fd253ce6e2788d701ebe95bec2022594",
        frozenset(),
    ),
}

# Everything evaluated and ranked: the models, then the PhyloP tracks
PREDICTORS = (*MODELS, *PHYLOP)


def predictors_for(name: str) -> list[str]:
    """Return the predictors of one staged file: a track without chrM skips mito files."""
    return [
        p
        for p in PREDICTORS
        if not (name.startswith("mt_") and "chrM" in PHYLOP.get(p, ("", "", ()))[2])
    ]


VIENNA_CAP = 201

# Simple substitution-only baselines without pretraining, scored on SNVs
BASELINES = ("ViennaRNA", "RNA-2Di")
