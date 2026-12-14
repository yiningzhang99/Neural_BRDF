#!/bin/bash
# Slurm job-array template: one GPU per shard, all shards of one config run in parallel.
#
#   sbatch --array=0-7 cluster/slurm_template.sh configs/learned/mlp_small.yaml
#   sbatch --array=0-7 cluster/slurm_template.sh configs/learned/mlp_large.yaml
#   sbatch --array=0-0 cluster/slurm_template.sh configs/learned/krr_large.yaml
#
# Every shard writes results/runs_<host>_<method>_s<shard>.csv, so shards never collide;
# a re-submitted array skips runs that are already in results/ and MLP resumes from checkpoints.
# !! Check partition / account names for your cluster (`sinfo`, `sacctmgr show assoc user=$USER`).
#SBATCH --job-name=brdf
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
CONFIG=${1:?usage: sbatch --array=0-K cluster/slurm_template.sh <config.yaml>}
NSHARDS=$(( ${SLURM_ARRAY_TASK_MAX:-0} + 1 ))

module load miniconda 2>/dev/null || true   # Yale clusters: `module load miniconda`
source activate brdf 2>/dev/null || conda activate brdf

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
# Optional: keep big data / checkpoints on scratch
# export BRDF_DATA_ROOT=$HOME/scratch/brdf/data
# export BRDF_CKPT_DIR=$HOME/scratch/brdf/checkpoints

python experiments/run.py --config "$CONFIG" --shard "${SLURM_ARRAY_TASK_ID:-0}" --num-shards "$NSHARDS"
