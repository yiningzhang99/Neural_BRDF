# Copy to cluster/env.sh (git-ignored) on the cluster and adjust.
# Example for Yale Bouchet: env, data and checkpoints on scratch (project space is near its file quota).
BASE=$HOME/scratch_cpsc4880/$USER/brdf_work
export BRDF_PY=$BASE/env/bin/python
export BRDF_DATA_ROOT=$BASE/data
export BRDF_CKPT_DIR=$BASE/checkpoints
# results stay inside the repo (results/runs_*.csv) so they can be copied / committed back
