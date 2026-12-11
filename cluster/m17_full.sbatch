#!/usr/bin/env bash
#SBATCH --job-name=elicitor-m17-full
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.log
# M17 full run (SPEC Q38, M17): the frozen grid of experiments/m17_full.toml on the laptop
# domain's 48 eval personas, 55 cells, 7,440 episodes, projected at about 6.2 h. Two A40 serve the
# agent, Qwen4-35B-A3B (SPEC Q37), from a copy on the node's own disk with its own `ollama`
# (0.40.21 or later); two serve the simulator, llama3.3 70B, from the shared model folder with the
# module's `ollama`. Every server uses CUDA only, Vulkan off (cluster/serve_models.sh). Submit
# from the repo root:
#   cluster/submit.sh cluster/m17_full.sbatch
# Resumable: a job that stops (time limit, node failure) is resubmitted with the same command; the
# finished cells are skipped and the replies of unfinished ones come from the LLM cache in
# results/m17_full/. Site settings (cluster/local.env) as for cluster/m16_smoke.sbatch:
# QWEN4_MODELS, a folder that holds the pulled qwen4:35b-a3b; QWEN4_OLLAMA_DIR, a folder with an
# `ollama` of version 0.40.21 or later when the module's is older.
# Afterwards bring back logs/elicitor-m17-full-<job>.log and results/m17_full.tar.gz (the run
# folder without the LLM cache, which stays on the cluster).
set -eo pipefail
export CONFIG="${1:-experiments/m17_full.toml}"
export REQUIRE_GPU=1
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
# The frozen data: the personas and catalog must be what make-data writes, and the backstories
# those of the smoke job (M16); this job never writes them.
elicitor make-data data/laptop --check
[[ -f data/laptop/backstories.jsonl ]] || stop "data/laptop/backstories.jsonl is missing"
[[ -z "$(git status --porcelain -- src data experiments)" ]] \
    || stop "the checkout has local changes under src, data or experiments"
python - "$CONFIG" <<'PY'
import sys
from elicitor import __version__
from elicitor.experiments import store
from elicitor.experiments.config import load_config
assert __version__ == "0.2.0", __version__
config = load_config(sys.argv[1])
print(f"elicitor {__version__}, run fingerprint {store.fingerprint(config, None)}")
PY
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

# Two GPUs per model, four parallel slots per server, as projected in SPEC Q38.
gpus=$(tr ',' '\n' <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}" | grep -c .)
(( gpus == 4 )) || stop "the job has $gpus GPUs; the full run is planned on 4"
export AGENT_GPUS=2 USER_GPUS=2 AGENT_PARALLEL=4 USER_PARALLEL=4
export SERVER_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / gpus ))
source cluster/serve_models.sh
trap 'stop_models; rm -rf "$AGENT_MODELS_DIR"' EXIT
mkdir -p "results/$name"
curl -sf "${ELICITOR_SERVERS_AGENT%%,*}/api/tags" > "results/$name/agent_tags.json"
curl -sf "${ELICITOR_SERVERS_USER%%,*}/api/tags" > "results/$name/user_tags.json"
sha256sum "$CONFIG" data/laptop/* src/elicitor/prompts/*

# ---------------------------------------------------------------- the run
start=$(date +%s)
elicitor run "$CONFIG" --workers 32 --out "results/$name"
echo "full run: $(( $(date +%s) - start )) s"
for url in ${ELICITOR_SERVERS_AGENT//,/ } ${ELICITOR_SERVERS_USER//,/ }; do
    OLLAMA_HOST="${url#http://}" ollama ps 2>&1 || true
done
elicitor health "results/$name"
# The tables are published on the laptop from the copy brought back (SPEC M17); this only checks
# that the analysis accepts the run.
elicitor analyze "results/$name" --no-figures
tar -czf "results/$name.tar.gz" --exclude=llm_cache.sqlite -C results "$name"
ls -l "results/$name.tar.gz"
