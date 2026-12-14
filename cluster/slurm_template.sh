#!/bin/bash
# Slurm job-array template: one GPU per shard, all shards of one config run in parallel.
#
#   sbatch --array=0-7 cluster/slurm_template.sh configs/learned/mlp_small.yaml
#   sbatch --array=0-7 --time=04:00:00 cluster/slurm_template.sh configs/learned/mlp_large.yaml
#   sbatch -p gpu_h200,gpu_b200 cluster/slurm_template.sh configs/learned/krr_large.yaml --sizes 100000
#   sbatch -p day --gpus=0 cluster/slurm_template.sh configs/analytic/ggx_large.yaml     # CPU only
#
# Extra arguments after the config are passed to experiments/run.py.
# Every shard writes results/runs_<host>_<method>_s<shard>.csv, so shards never collide;
# a re-submitted array skips runs that are already in results/ and MLP resumes from checkpoints.
#
# Environment: if cluster/env.sh exists it is sourced (sets BRDF_PY, BRDF_DATA_ROOT, ...).
# Several partitions may be listed (-p a,b,c): Slurm starts the job on whichever frees up first.
#SBATCH --job-name=brdf
#SBATCH --partition=gpu,gpu_h200,gpu_b200,gpu_rtx6000,gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
CONFIG=${1:?usage: sbatch [--array=0-K] cluster/slurm_template.sh <config.yaml> [run.py args]}
shift
NSHARDS=$(( ${SLURM_ARRAY_TASK_MAX:-0} + 1 ))

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
[ -f cluster/env.sh ] && source cluster/env.sh
PY=${BRDF_PY:-python}

echo "host $(hostname)  gpus ${CUDA_VISIBLE_DEVICES:-none}  shard ${SLURM_ARRAY_TASK_ID:-0}/$NSHARDS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
$PY experiments/run.py --config "$CONFIG" --shard "${SLURM_ARRAY_TASK_ID:-0}" --num-shards "$NSHARDS" "$@"
