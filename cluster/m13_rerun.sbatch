#!/usr/bin/env bash
#SBATCH --job-name=elicitor-m13-rerun
#SBATCH --gpus=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.log
# M13 fallback (SPEC Q27): run again only the two K = 5 arms that Q27 explains, when the raw
# records of m5_full are lost; the user decides whether to submit it. The same servers as the
# full run; a job that hits the limit is resubmitted with the same command and resumes. Then the
# post-hoc analysis, which reads the run's own reply cache and makes no model call. Submit from
# the repo root:
#   cluster/submit.sh cluster/m13_rerun.sbatch
set -eo pipefail
export CONFIG="${1:-experiments/m13_rerun.toml}"
export REQUIRE_GPU=1
source cluster/job_setup.sh
source cluster/serve_models.sh
trap stop_models EXIT
name=$(basename "$CONFIG" .toml)
sha256sum data/travel/*.jsonl "$CONFIG"

start=$(date +%s)
elicitor run "$CONFIG" --workers 32 --out "results/$name"
echo "rerun: $(( $(date +%s) - start )) s"
elicitor health "results/$name"
elicitor analyze "results/$name" --no-figures
elicitor explain-mc "results/$name"
