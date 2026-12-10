#!/usr/bin/env bash
set -euo pipefail
umask 002

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repository=$(cd -- "$script_dir/../../../.." && pwd)
checkpoint_root=${RNAGYM_CHECKPOINT_DIR:-/n/lw_groups/marks/ckpt}
data_dir=${RNAGYM_DATA_DIR:-"$repository/data"}/fitness

rows=${1:-${SLURM_ARRAY_TASK_ID:-all}}

cd "$repository"
python -m rnagym.fitness.baselines.RNAERNIE.compute_fitness \
	--rows "$rows" \
	--output "$data_dir/model_predictions/rna_ernie_4fill" \
	--checkpoint "$checkpoint_root/rna-ernie/checkpoint_final"
