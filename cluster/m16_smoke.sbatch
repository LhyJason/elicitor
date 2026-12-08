#!/usr/bin/env bash
#SBATCH --job-name=elicitor-m16-smoke
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.log
# M16 smoke job (SPEC Q36-Q38): on the laptop domain's 12 dev personas, the backstories (only if
# not written yet), rho per question type with `elicitor calibrate`, then the smoke run with
# health. Two A40 serve the agent, Qwen4-35B-A3B (SPEC Q37), from a copy on the node's own disk;
# two serve the simulator, llama3.3 70B, from the shared model folder. Submit from the repo root:
#   cluster/submit.sh cluster/m16_smoke.sbatch [experiment file]
# On two GPUs, one per model, when four are hard to get (the rate then projects a 4-GPU run at
# twice the speed):
#   cluster/submit.sh --gpus=2 --cpus-per-task=8 --mem=96G cluster/m16_smoke.sbatch
# Both may wait in the queue at once: the first to start cancels the other (cluster/job_setup.sh).
# Site settings (cluster/local.env), as for cluster/m12_qwen4.sbatch: QWEN4_MODELS, a folder that
# holds the pulled qwen4:35b-a3b; QWEN4_OLLAMA_DIR, optional, a folder with an `ollama` of version
# 0.40.21 or later, used for the two agent servers when the module's is older. The simulator's
# servers keep the module's `ollama`: 0.40.21 cannot read the shared read-only model folder (it
# tries to create manifests-v2 there, and every request failed with HTTP 500 in attempt 1).
set -eo pipefail
export CONFIG="${1:-experiments/m16_smoke.toml}"
min_version="0.40.21"
source cluster/job_setup.sh
export AGENT_OLLAMA="${QWEN4_OLLAMA_DIR:+$QWEN4_OLLAMA_DIR/}ollama"
name=$(basename "$CONFIG" .toml)

# ---------------------------------------------------------------- preflight
stop() { echo "PREFLIGHT: $*" >&2; exit 1; }
version=$("$AGENT_OLLAMA" --version 2>&1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | tail -1)
echo "agent: ollama $version at $(command -v "$AGENT_OLLAMA"); user: $(ollama --version 2>&1 | tail -1)"
if [[ -z "$version" || "$(printf '%s\n' "$min_version" "$version" | sort -V | head -1)" != "$min_version" ]]; then
    stop "ollama ${version:-unknown} is older than $min_version, the first that runs Qwen4; set QWEN4_OLLAMA_DIR in cluster/local.env"
fi
[[ -n "${QWEN4_MODELS:-}" && -d "$QWEN4_MODELS" ]] \
    || stop "QWEN4_MODELS (${QWEN4_MODELS:-unset}) is not a folder; set it in cluster/local.env"
elicitor make-data data/laptop --check
# Qwen4 reads a 13 GB per-layer embedding table lazily through mmap; from the shared scratch file
# system that ran at about 2 tokens per second (SPEC M12, Qwen4 attempt 2), so it is served from
# the node's own disk. Both agent servers read the same copy.
local_disk="${TMPDIR:-/tmp}"
need=$(du -sk "$QWEN4_MODELS" | cut -f1)
free=$(df -Pk "$local_disk" | awk 'NR == 2 {print $4}')
(( free > need + 4 * 1024 * 1024 )) \
    || stop "$local_disk has $(( free / 1048576 )) GB free; the model needs $(( need / 1048576 )) GB and 4 GB to spare"
export AGENT_MODELS_DIR="$local_disk/ollama-qwen4-${SLURM_JOB_ID:-local}"
trap 'rm -rf "$AGENT_MODELS_DIR"' EXIT
start=$(date +%s)
cp -r "$QWEN4_MODELS" "$AGENT_MODELS_DIR"
echo "agent model copied to $AGENT_MODELS_DIR in $(( $(date +%s) - start )) s"

# Half the job's GPUs serve each model: 2 + 2 as written, 1 + 1 when submitted with --gpus=2.
# Qwen4 ran with 4 parallel slots in M12 (1.47 requests per second on one A40).
gpus=$(tr ',' '\n' <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}" | grep -c .)
(( gpus >= 2 && gpus % 2 == 0 )) || stop "the job has $gpus GPUs; it needs an even number"
export AGENT_GPUS=$(( gpus / 2 )) USER_GPUS=$(( gpus / 2 )) AGENT_PARALLEL=4 USER_PARALLEL=4
export SERVER_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / gpus ))
echo "$gpus GPUs: $AGENT_GPUS for the agent, $USER_GPUS for the simulator"
source cluster/serve_models.sh
trap 'stop_models; rm -rf "$AGENT_MODELS_DIR"' EXIT
mkdir -p "results/$name"
curl -sf "${ELICITOR_SERVERS_AGENT%%,*}/api/tags" > "results/$name/agent_tags.json"
curl -sf "${ELICITOR_SERVERS_USER%%,*}/api/tags" > "results/$name/user_tags.json"

# ---------------------------------------------------------------- backstories
if [[ ! -f data/laptop/backstories.jsonl ]]; then
    start=$(date +%s)
    elicitor make-backstories "$CONFIG" --workers 16 || echo "some backstories stay flagged"
    echo "backstories: $(( $(date +%s) - start )) s"
fi
sha256sum "$CONFIG" data/laptop/* src/elicitor/prompts/*

# ---------------------------------------------------------------- calibration and smoke run
start=$(date +%s)
elicitor calibrate "$CONFIG" --workers 32 --out "results/${name}_calibration"
echo "calibration: $(( $(date +%s) - start )) s"

start=$(date +%s)
elicitor run "$CONFIG" --workers 32 --out "results/$name"
echo "smoke run: $(( $(date +%s) - start )) s"
elicitor health "results/$name" || true
for url in ${ELICITOR_SERVERS_AGENT//,/ } ${ELICITOR_SERVERS_USER//,/ }; do
    OLLAMA_HOST="${url#http://}" ollama ps 2>&1 || true
done
